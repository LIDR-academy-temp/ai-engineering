"""LiteLLM-backed wrapper that adds provider fallback, exact-match cache, cost tracking,
and structured logging to every LLM call in the estimator.

Design notes
------------
- The wrapper exposes two primitives: ``complete()`` (blocking, full response) and
  ``complete_stream()`` (yields chunks). Higher-level orchestration (preprocessing,
  validation, prompt building) stays in ``llm_service.py``.
- The Router holds one deployment per group ("estimator" and "estimator-fallback").
  They must NOT share a ``model_name``: LiteLLM load-balances between deployments
  of the same group, which would send about half the traffic to the fallback.
- API keys are matched to each model's provider, so either provider can be primary.
  Models whose provider has no key are left out of the Router.
- When the caller overrides the model per-request (Session 2 live demos), we
  bypass the Router and call ``litellm.completion`` directly with explicit
  credentials — that path has no fallback by design.
- The cache key includes the full system prompt and the generation knobs, so any
  Session 2 toggle (preprocessing, num_examples, ACTIVE_OUTPUT_PROMPT) implicitly
  invalidates the cache without manual flushing.
- Every call logs one ``llm_call`` event, whether it was answered by the primary
  model, the fallback, the cache or a per-request override, and whether it
  succeeded, failed or was cancelled: model, tokens, cost, latency and outcome.
  A call that reaches a provider logs ``llm_call_started`` first, with the same
  ``call_id``. ``app/observability.py`` forwards these events to Langfuse/Logfire.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Generator
from typing import Any

import litellm
import structlog
from litellm import Router

from app.observability import LLM_CALL, LLM_CALL_STARTED
from app.services.cache import EstimationCache

log = structlog.get_logger()

PRIMARY_GROUP = "estimator"
FALLBACK_GROUP = "estimator-fallback"


# Cost per 1M tokens (USD). Update as pricing changes.
MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},  # prompts up to 100K tokens
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
}


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    base = _normalise_model_name(model)
    costs = MODEL_COSTS.get(base) or MODEL_COSTS.get(model) or {"input": 0.0, "output": 0.0}
    return round((tokens_in * costs["input"] + tokens_out * costs["output"]) / 1_000_000, 6)


def _normalise_model_name(model: str) -> str:
    """Strip provider prefixes like ``anthropic/`` that LiteLLM may emit."""
    return model.split("/", 1)[1] if "/" in model else model


def _provider_from_model(model: str) -> str:
    name = _normalise_model_name(model).lower()
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith("gpt") or name.startswith("o1") or name.startswith("o3"):
        return "openai"
    return "unknown"


def _provider_params(model: str) -> dict[str, str]:
    """Tell LiteLLM the provider explicitly.

    It otherwise infers it from a model list that it downloads at import time, so a
    recent model would be rejected whenever that download fails.
    """
    provider = _provider_from_model(model)
    if "/" in model or provider == "unknown":
        return {}
    return {"custom_llm_provider": provider}


class LLMWrapper:
    """Unified LLM client with cache, fallback, and cost tracking."""

    def __init__(
        self,
        *,
        openai_api_key: str | None,
        anthropic_api_key: str | None,
        primary_model: str,
        fallback_model: str,
        timeout: int,
        num_retries: int,
        cache: EstimationCache,
        capture_content: bool = False,
    ):
        self.openai_api_key = openai_api_key
        self.anthropic_api_key = anthropic_api_key
        self.timeout = timeout
        self.num_retries = num_retries
        self.cache = cache
        # Adds the transcription and the answer to the events, for the exporters only.
        self.capture_content = capture_content

        usable = [m for m in (primary_model, fallback_model) if self._has_credentials(m)]
        if not usable:
            raise ValueError(
                f"No API key available for PRIMARY_MODEL={primary_model!r} "
                f"or FALLBACK_MODEL={fallback_model!r}"
            )
        # With a single usable model, it becomes the primary and there is no fallback.
        self.primary_model = usable[0]
        self.fallback_model = usable[1] if len(usable) > 1 else None
        if self.fallback_model is None:
            log.warning("llm_fallback_disabled", model=self.primary_model)

        self.router = self._build_router()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None = None,
        max_tokens: int = 4000,
        thinking_budget: int | None = None,
    ) -> dict[str, Any]:
        """Single LLM call with cache + (optional) fallback. Returns the legacy dict shape
        plus ``cache_hit`` and ``cost_usd`` fields.
        """
        call = self._new_call("blocking", model_override, max_tokens, user_message)
        cache_key = self._cache_key(
            system_prompt, user_message, model_override, max_tokens, thinking_budget
        )
        t0 = time.perf_counter()
        cached = self.cache.get(cache_key)
        if cached:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._log_cache_hit(call, cached, latency_ms)
            return {**cached, "cache_hit": True}

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            model_override=model_override,
        )

        self._log_started(call, has_thinking=thinking_budget is not None)
        t0 = time.perf_counter()
        try:
            response = self._dispatch(model_override=model_override, **kwargs)
        except Exception as exc:
            self._log_failed(call, exc, int((time.perf_counter() - t0) * 1000))
            raise

        latency_ms = int((time.perf_counter() - t0) * 1000)
        result = self._normalise_response(response, latency_ms=latency_ms)
        stored = self._store(cache_key, result)
        self._log_completed(call, result, self._route(model_override, response), stored)
        return {**result, "cache_hit": False}

    def complete_stream(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None = None,
        max_tokens: int = 4000,
    ) -> Generator[str, None, dict[str, Any]]:
        """Yield text chunks as they arrive from the model.

        The generator's *return value* (``StopIteration.value``) is the same dict
        shape that ``complete()`` returns, with the usage reported by the provider.

        Cache hits replay the cached estimation as a single chunk so the client UX
        stays consistent. Cache misses stream live and the full result is cached
        once the stream finishes.
        """
        call = self._new_call("stream", model_override, max_tokens, user_message)
        cache_key = self._cache_key(system_prompt, user_message, model_override, max_tokens, None)
        t0 = time.perf_counter()
        cached = self.cache.get(cache_key)
        if cached:
            yield cached.get("estimation", "")
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._log_cache_hit(call, cached, latency_ms)
            return {**cached, "latency_ms": latency_ms, "cache_hit": True}

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            thinking_budget=None,
            model_override=model_override,
            stream=True,
        )

        self._log_started(call, has_thinking=False)
        t0 = time.perf_counter()  # time only the call, as complete() does
        full_text: list[str] = []
        # Overwritten by what the chunks report: after a fallback the model differs.
        model = model_override or self.primary_model
        finish_reason = "stop"
        usage: Any = None
        response: Any = None
        try:
            response = self._dispatch(model_override=model_override, **kwargs)
            for chunk in response:
                model = getattr(chunk, "model", None) or model
                usage = getattr(chunk, "usage", None) or usage
                finish_reason = _extract_finish_reason(chunk) or finish_reason
                delta = _extract_delta(chunk)
                if delta:
                    full_text.append(delta)
                    yield delta
        except GeneratorExit:
            # The consumer stopped reading (client disconnected, Streamlit rerun).
            self._log_cancelled(call, int((time.perf_counter() - t0) * 1000), "".join(full_text))
            raise
        except Exception as exc:
            self._log_failed(call, exc, int((time.perf_counter() - t0) * 1000))
            raise

        latency_ms = int((time.perf_counter() - t0) * 1000)
        result = _build_result(
            text="".join(full_text),
            model=model,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )
        stored = self._store(cache_key, result)
        self._log_completed(call, result, self._route(model_override, response), stored)
        return {**result, "cache_hit": False}

    # ------------------------------------------------------------------
    # Call events (one ``llm_call`` per call, see app/observability.py)
    # ------------------------------------------------------------------

    def _new_call(
        self, mode: str, model_override: str | None, max_tokens: int, user_message: str
    ) -> dict[str, Any]:
        call: dict[str, Any] = {
            "call_id": uuid.uuid4().hex[:16],
            "mode": mode,
            "requested_model": model_override or self.primary_model,
            "max_tokens": max_tokens,
        }
        if self.capture_content:
            call["_input"] = user_message
        return call

    def _log_started(self, call: dict[str, Any], *, has_thinking: bool) -> None:
        log.info(LLM_CALL_STARTED, **call, has_thinking=has_thinking)

    def _log_cache_hit(self, call: dict[str, Any], cached: dict[str, Any], latency_ms: int) -> None:
        log.info(
            LLM_CALL,
            **call,
            **self._content(cached.get("estimation", "")),
            outcome="cache_hit",
            route="cache",
            model=cached.get("model"),
            provider=cached.get("provider"),
            fallback_used=False,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            saved_cost_usd=cached.get("cost_usd", 0.0),
            latency_ms=latency_ms,
            finish_reason=cached.get("finish_reason"),
        )

    def _log_completed(
        self, call: dict[str, Any], result: dict[str, Any], route: str, stored: bool
    ) -> None:
        log.info(
            LLM_CALL,
            **call,
            **self._content(result["estimation"]),
            outcome="success",
            route=route,
            model=result["model"],
            provider=result["provider"],
            fallback_used=route == "fallback",
            input_tokens=result["usage"]["input_tokens"],
            output_tokens=result["usage"]["output_tokens"],
            total_tokens=result["usage"]["total_tokens"],
            cost_usd=result["cost_usd"],
            latency_ms=result["latency_ms"],
            finish_reason=result["finish_reason"],
            cache_stored=stored,
        )

    def _log_failed(self, call: dict[str, Any], exc: Exception, latency_ms: int) -> None:
        log.error(
            LLM_CALL,
            **call,
            outcome="error",
            route="override" if call["requested_model"] != self.primary_model else "router",
            fallback_used=None,  # unknown: the Router raises the last error it got
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            latency_ms=latency_ms,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )

    def _log_cancelled(self, call: dict[str, Any], latency_ms: int, partial_text: str) -> None:
        log.warning(
            LLM_CALL,
            **call,
            **self._content(partial_text),
            outcome="cancelled",
            route="override" if call["requested_model"] != self.primary_model else "router",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            latency_ms=latency_ms,
            output_chars=len(partial_text),
        )

    def _content(self, text: str) -> dict[str, str]:
        return {"_output": text} if self.capture_content else {}

    def _route(self, model_override: str | None, response: Any) -> str:
        """Which deployment answered: the Router records it in the hidden params."""
        if model_override:
            return "override"
        hidden = getattr(response, "_hidden_params", None) or {}
        deployed = hidden.get("litellm_model_name") if isinstance(hidden, dict) else None
        if self.fallback_model and deployed == self.fallback_model:
            return "fallback"
        return "primary"

    def _cache_key(
        self,
        system_prompt: str,
        user_message: str,
        model_override: str | None,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> str:
        return EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=model_override or self.primary_model,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _store(self, cache_key: str, result: dict[str, Any]) -> bool:
        """Cache complete answers only, so a bad one is not replayed until the TTL ends."""
        if result["finish_reason"] == "stop" and result["estimation"].strip():
            return self.cache.set(cache_key, result)
        return False

    def _api_key_for(self, model: str) -> str | None:
        if _provider_from_model(model) == "anthropic":
            return self.anthropic_api_key
        return self.openai_api_key

    def _has_credentials(self, model: str) -> bool:
        return bool(self._api_key_for(model))

    def _build_router(self) -> Router:
        groups = {PRIMARY_GROUP: self.primary_model}
        if self.fallback_model:
            groups[FALLBACK_GROUP] = self.fallback_model
        return Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {
                        "model": model,
                        "api_key": self._api_key_for(model),
                        **_provider_params(model),
                        "timeout": self.timeout,
                    },
                }
                for group, model in groups.items()
            ],
            fallbacks=[{PRIMARY_GROUP: [FALLBACK_GROUP]}] if self.fallback_model else [],
            num_retries=self.num_retries,
        )

    def _build_call_kwargs(
        self,
        *,
        messages: list[dict],
        max_tokens: int,
        thinking_budget: int | None,
        model_override: str | None,
        stream: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if stream:
            kwargs["stream"] = True
            # Ask for token usage in the last chunk; LiteLLM handles it for every provider.
            kwargs["stream_options"] = {"include_usage": True}

        if thinking_budget is not None:
            target_model = model_override or self.primary_model
            if _provider_from_model(target_model) == "anthropic":
                kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
                kwargs["max_tokens"] = max(max_tokens, thinking_budget + 1024)
            else:
                log.warning(
                    "thinking_budget_ignored_for_provider",
                    provider=_provider_from_model(target_model),
                    model=target_model,
                )
        return kwargs

    def _dispatch(self, *, model_override: str | None, **kwargs: Any) -> Any:
        """Call the Router (with fallback) or LiteLLM directly when the caller
        wants a specific model."""
        if model_override:
            return litellm.completion(
                model=model_override,
                api_key=self._api_key_for(model_override),
                timeout=self.timeout,
                num_retries=self.num_retries,
                **_provider_params(model_override),
                **kwargs,
            )
        return self.router.completion(model=PRIMARY_GROUP, **kwargs)

    @staticmethod
    def _normalise_response(response: Any, *, latency_ms: int) -> dict[str, Any]:
        choice = response.choices[0]
        return _build_result(
            text=choice.message.content or "",
            model=response.model,
            finish_reason=choice.finish_reason or "stop",
            usage=response.usage,
            latency_ms=latency_ms,
        )


def _build_result(
    *, text: str, model: str, finish_reason: str, usage: Any, latency_ms: int
) -> dict[str, Any]:
    """Build the provider-agnostic result shared by blocking and streaming calls."""
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or (input_tokens + output_tokens)
    model = _normalise_model_name(model)
    return {
        "estimation": text,
        "model": model,
        "provider": _provider_from_model(model),
        "finish_reason": finish_reason.lower(),
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        },
        "latency_ms": latency_ms,
        "cost_usd": _estimate_cost(model, input_tokens, output_tokens),
    }


def _extract_delta(chunk: Any) -> str:
    """Pull the text delta out of a LiteLLM streaming chunk."""
    try:
        delta = chunk.choices[0].delta
    except (AttributeError, IndexError):
        return ""
    content = getattr(delta, "content", None)
    return content or ""


def _extract_finish_reason(chunk: Any) -> str | None:
    """Pull the finish reason out of a streaming chunk (only the last ones carry it)."""
    try:
        return getattr(chunk.choices[0], "finish_reason", None)
    except (AttributeError, IndexError):
        return None
