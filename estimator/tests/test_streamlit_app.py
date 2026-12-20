"""UI tests: run the real Streamlit script with a simulated LLM provider."""

from pathlib import Path
from types import SimpleNamespace

import fakeredis
import litellm
import pytest
from streamlit.testing.v1 import AppTest

from app import dependencies
from app.services.cache import EstimationCache
from app.services.llm_service import build_system_prompt
from app.services.llm_wrapper import LLMWrapper

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
TRANSCRIPTION = "We need a small CRM with auth, contacts and roles. MVP six weeks."
_real_completion = litellm.completion


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Serve the UI with a real wrapper; return the calls that reach the provider."""
    wrapper = LLMWrapper(
        openai_api_key="fake",
        anthropic_api_key=None,
        primary_model="gpt-4o-mini",
        fallback_model="gpt-4o-mini",
        timeout=5,
        num_retries=0,
        cache=EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60),
    )
    recorded: list[dict] = []

    def fake(**kwargs):
        recorded.append(kwargs)
        if "FAIL" in kwargs["messages"][1]["content"]:
            raise litellm.InternalServerError("secret detail", llm_provider="x", model="x")
        return _real_completion(
            model=kwargs["model"],
            messages=kwargs["messages"],
            stream=kwargs["stream"],
            stream_options=kwargs["stream_options"],
            mock_response="A simulated estimation",
        )

    monkeypatch.setattr(litellm, "completion", fake)
    monkeypatch.setattr(dependencies, "get_llm_wrapper", lambda: wrapper)
    monkeypatch.setattr("app.config.get_settings", lambda: SimpleNamespace(CACHE_TTL=60))
    return recorded


def _send(at: AppTest, text: str) -> str:
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    last = at.chat_message[-1]
    return last.error[0].value if last.error else last.markdown[0].value


def test_streams_from_the_wrapper_and_then_answers_from_cache(calls: list[dict]) -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert _send(at, TRANSCRIPTION) == "A simulated estimation"
    assert calls[0]["stream"] is True
    assert calls[0]["messages"][0]["content"] == build_system_prompt()
    assert at.session_state.last_metrics["usage"]["output_tokens"] > 0

    assert _send(at, TRANSCRIPTION) == "A simulated estimation"
    assert len(calls) == 1
    assert at.session_state.last_metrics["cache_hit"] is True
    assert len(at.chat_message) == 4


def test_short_text_never_reaches_the_llm(calls: list[dict]) -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert "too short" in _send(at, "hola")
    assert calls == []


def test_provider_failure_is_shown_without_details(calls: list[dict]) -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    shown = _send(at, TRANSCRIPTION + " FAIL")
    assert "The estimation failed" in shown
    assert "secret detail" not in shown
