from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import litellm
import pytest

from app.services.cache import EstimationCache
from app.services.llm_wrapper import LLMWrapper, _estimate_cost


def _fake_completion(model: str, content: str = "the answer", input_tokens: int = 100, output_tokens: int = 50):
    """Build a SimpleNamespace shaped like a litellm.ModelResponse."""
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


@pytest.fixture
def wrapper() -> LLMWrapper:
    cache = EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60)
    return LLMWrapper(
        openai_api_key="fake-openai",
        anthropic_api_key="fake-anthropic",
        primary_model="gpt-4o-mini",
        fallback_model="claude-haiku-4-5-20251001",
        timeout=30,
        num_retries=2,
        cache=cache,
    )


def test_estimate_cost_uses_pricing_table() -> None:
    cost = _estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000)
    # 1M input * 0.15 + 1M output * 0.60 = 0.75 USD
    assert cost == pytest.approx(0.75)


def test_complete_returns_normalised_dict_and_caches(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="gpt-4o-mini", content="hello world")
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        result = wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override=None,
            max_tokens=4000,
            thinking_budget=None,
        )
    assert mocked.call_count == 1
    assert result["estimation"] == "hello world"
    assert result["model"] == "gpt-4o-mini"
    assert result["provider"] == "openai"
    assert result["finish_reason"] == "stop"
    assert result["usage"]["input_tokens"] == 100
    assert result["usage"]["output_tokens"] == 50
    assert result["cache_hit"] is False
    assert result["cost_usd"] > 0

    # Second call with the same inputs should hit the cache without invoking the router.
    with patch.object(wrapper.router, "completion") as mocked_again:
        cached = wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override=None,
            max_tokens=4000,
            thinking_budget=None,
        )
    assert mocked_again.call_count == 0
    assert cached["cache_hit"] is True
    assert cached["estimation"] == "hello world"


def test_complete_with_model_override_bypasses_router(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="gpt-4o", content="overridden")
    with patch("app.services.llm_wrapper.litellm.completion", return_value=fake) as direct, \
        patch.object(wrapper.router, "completion") as router_call:
        result = wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override="gpt-4o",
            max_tokens=4000,
            thinking_budget=None,
        )
    assert direct.call_count == 1
    assert router_call.call_count == 0
    assert direct.call_args.kwargs["model"] == "gpt-4o"
    assert result["model"] == "gpt-4o"


def test_thinking_budget_passed_for_anthropic_fallback(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="claude-haiku-4-5-20251001", content="ok")
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override=None,
            max_tokens=4000,
            thinking_budget=2048,
        )
    # primary is OpenAI (gpt-4o-mini), so thinking budget is *ignored* in kwargs.
    assert "thinking" not in mocked.call_args.kwargs


def test_thinking_budget_pads_max_tokens_when_anthropic_override(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="claude-haiku-4-5-20251001", content="ok")
    with patch("app.services.llm_wrapper.litellm.completion", return_value=fake) as direct:
        wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override="claude-haiku-4-5-20251001",
            max_tokens=1000,
            thinking_budget=4096,
        )
    kwargs = direct.call_args.kwargs
    assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert kwargs["max_tokens"] == 4096 + 1024


def test_complete_stream_yields_chunks_and_caches(wrapper: LLMWrapper) -> None:
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
    ]
    with patch.object(wrapper.router, "completion", return_value=iter(chunks)):
        emitted = list(
            wrapper.complete_stream(
                system_prompt="sys",
                user_message="usr",
                model_override=None,
                max_tokens=4000,
            )
        )
    assert "".join(emitted) == "Hello world"

    # Now the same request hits the cache and replays the full text as one chunk.
    with patch.object(wrapper.router, "completion") as router_call:
        replayed = list(
            wrapper.complete_stream(
                system_prompt="sys",
                user_message="usr",
                model_override=None,
                max_tokens=4000,
            )
        )
    assert router_call.call_count == 0
    assert "".join(replayed) == "Hello world"


# ---------------------------------------------------------------------------
# Router behaviour — these run the real Router and fake only the provider call
# ---------------------------------------------------------------------------

GPT = "gpt-4o-mini"
CLAUDE = "claude-haiku-4-5-20251001"
_real_completion = litellm.completion


def _make_wrapper(
    primary: str = GPT,
    fallback: str = CLAUDE,
    openai_key: str | None = "fake-openai",
    anthropic_key: str | None = "fake-anthropic",
) -> LLMWrapper:
    return LLMWrapper(
        openai_api_key=openai_key,
        anthropic_api_key=anthropic_key,
        primary_model=primary,
        fallback_model=fallback,
        timeout=5,
        num_retries=0,
        cache=EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60),
    )


class _FakeProvider:
    """Replaces ``litellm.completion``; records (model, api_key) and can fail per model."""

    def __init__(self, failing: str | None = None) -> None:
        self.failing = failing
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, **kwargs):
        model = kwargs["model"]
        self.calls.append((model, kwargs.get("api_key")))
        if model == self.failing:
            raise litellm.InternalServerError("down", llm_provider="test", model=model)
        return _real_completion(
            model=model,
            custom_llm_provider=kwargs.get("custom_llm_provider"),
            messages=kwargs["messages"],
            stream=kwargs.get("stream", False),
            stream_options=kwargs.get("stream_options"),
            mock_response="ok",
        )


def _complete_many(wrapper: LLMWrapper, n: int = 20) -> None:
    for i in range(n):  # distinct messages, so the cache never answers
        wrapper.complete(system_prompt="sys", user_message=f"usr {i}")


@pytest.mark.parametrize(
    ("primary", "fallback", "expected"),
    [(GPT, CLAUDE, (GPT, "fake-openai")), (CLAUDE, GPT, (CLAUDE, "fake-anthropic"))],
)
def test_healthy_primary_gets_all_traffic_with_its_own_key(primary, fallback, expected) -> None:
    provider = _FakeProvider()
    with patch("litellm.completion", side_effect=provider):
        _complete_many(_make_wrapper(primary, fallback))
    assert set(provider.calls) == {expected}


def test_falls_back_when_primary_fails() -> None:
    provider = _FakeProvider(failing=GPT)
    with patch("litellm.completion", side_effect=provider):
        result = _make_wrapper().complete(system_prompt="sys", user_message="usr")
    assert provider.calls[0] == (GPT, "fake-openai")
    assert provider.calls[-1] == (CLAUDE, "fake-anthropic")
    assert result["provider"] == "anthropic"
    assert result["estimation"] == "ok"


def test_stream_falls_back_when_primary_fails() -> None:
    provider = _FakeProvider(failing=GPT)
    with patch("litellm.completion", side_effect=provider):
        chunks = list(_make_wrapper().complete_stream(system_prompt="sys", user_message="usr"))
    assert "".join(chunks) == "ok"
    assert provider.calls[-1] == (CLAUDE, "fake-anthropic")


@pytest.mark.parametrize(
    ("openai_key", "anthropic_key", "expected"),
    [("fake-openai", None, (GPT, "fake-openai")), (None, "fake-anthropic", (CLAUDE, "fake-anthropic"))],
)
def test_single_api_key_uses_only_that_provider(openai_key, anthropic_key, expected) -> None:
    provider = _FakeProvider()
    with patch("litellm.completion", side_effect=provider):
        _complete_many(_make_wrapper(openai_key=openai_key, anthropic_key=anthropic_key))
    assert set(provider.calls) == {expected}


def test_no_key_for_any_configured_model_raises() -> None:
    with pytest.raises(ValueError, match="No API key available"):
        _make_wrapper(primary=GPT, fallback="gpt-4o", openai_key=None)


def test_stream_returns_real_usage_and_caches_it() -> None:
    wrapper = _make_wrapper()

    def consume() -> dict:
        stream = wrapper.complete_stream(system_prompt="sys", user_message="usr")
        while True:
            try:
                next(stream)
            except StopIteration as stop:
                return stop.value

    provider = _FakeProvider(failing=GPT)
    with patch("litellm.completion", side_effect=provider):
        live = consume()
        cached = consume()
    assert live["model"] == CLAUDE  # the model that answered, not the configured primary
    assert live["provider"] == "anthropic"
    assert live["usage"]["input_tokens"] > 0
    assert live["usage"]["output_tokens"] > 0
    assert live["cache_hit"] is False
    assert cached["cache_hit"] is True
    assert cached["usage"] == live["usage"]


def test_fallback_answer_is_cached_for_both_endpoints() -> None:
    wrapper = _make_wrapper()
    provider = _FakeProvider(failing=GPT)
    with patch("litellm.completion", side_effect=provider):
        first = wrapper.complete(system_prompt="sys", user_message="usr")
        calls = len(provider.calls)
        second = wrapper.complete(system_prompt="sys", user_message="usr")
        streamed = list(wrapper.complete_stream(system_prompt="sys", user_message="usr"))
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert streamed == [first["estimation"]]
    assert len(provider.calls) == calls  # no further provider calls


@pytest.mark.parametrize(("content", "finish_reason"), [("", "stop"), ("half an ans", "length")])
def test_incomplete_answers_are_not_cached(wrapper: LLMWrapper, content, finish_reason) -> None:
    fake = _fake_completion(model=GPT, content=content)
    fake.choices[0].finish_reason = finish_reason
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        wrapper.complete(system_prompt="sys", user_message="usr")
        again = wrapper.complete(system_prompt="sys", user_message="usr")
    assert mocked.call_count == 2
    assert again["cache_hit"] is False


def test_models_missing_from_litellm_list_are_accepted() -> None:
    provider = _FakeProvider()
    wrapper = _make_wrapper(primary="claude-not-in-litellm-list", fallback=GPT)
    with patch("litellm.completion", side_effect=provider):
        wrapper.complete(system_prompt="sys", user_message="usr")
    assert provider.calls == [("claude-not-in-litellm-list", "fake-anthropic")]
