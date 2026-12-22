"""Structured logging: one llm_call event per call, request context and exporters."""

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import pytest
import structlog
from fastapi.testclient import TestClient
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from structlog.testing import LogCapture, capture_logs

from app.config import Settings
from app.dependencies import get_llm_wrapper
from app.main import app
from app.observability import (
    LangfuseExporter,
    clean_request_id,
    configure_logging,
    request_context,
)
from app.services.cache import EstimationCache
from app.services.llm_wrapper import LLMWrapper

TRANSCRIPTION = "Cliente quiere una app de reservas con pagos y panel de administracion."


def _response(model: str = "gpt-4o-mini", content: str = "estimacion", deployed: str | None = None):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        _hidden_params={"litellm_model_name": deployed or model},
    )


def _chunk(text: str | None, finish: str | None = None, usage=None):
    return SimpleNamespace(
        model="gpt-4o-mini",
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)],
        usage=usage,
    )


def _wrapper(capture_content: bool = False) -> LLMWrapper:
    return LLMWrapper(
        openai_api_key="fake-openai",
        anthropic_api_key="fake-anthropic",
        primary_model="gpt-4o-mini",
        fallback_model="claude-haiku-5-5",
        timeout=30,
        num_retries=0,
        cache=EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60),
        capture_content=capture_content,
    )


@pytest.fixture
def context_logs():
    """Like capture_logs, but merging the bound context as the real config does."""
    capture = LogCapture()
    structlog.configure(processors=[structlog.contextvars.merge_contextvars, capture])
    yield capture.entries
    structlog.reset_defaults()


def _calls(logs: list[dict]) -> list[dict]:
    return [e for e in logs if e["event"] == "llm_call"]


def _complete(wrapper: LLMWrapper) -> dict:
    return wrapper.complete(system_prompt="sys", user_message=TRANSCRIPTION)


def test_primary_call_logs_one_event_with_model_tokens_cost_latency_and_outcome() -> None:
    wrapper = _wrapper()
    with capture_logs() as logs, patch.object(wrapper.router, "completion", return_value=_response()):
        _complete(wrapper)

    started = [e for e in logs if e["event"] == "llm_call_started"]
    [call] = _calls(logs)
    assert started[0]["call_id"] == call["call_id"]
    assert call["outcome"] == "success"
    assert call["route"] == "primary"
    assert call["fallback_used"] is False
    assert call["model"] == "gpt-4o-mini"
    assert (call["input_tokens"], call["output_tokens"]) == (100, 50)
    assert call["cost_usd"] > 0
    assert call["latency_ms"] >= 0
    assert call["cache_stored"] is True
    assert "_input" not in call and "_output" not in call  # content capture is off


def test_cache_hit_logs_zero_cost_and_the_cost_it_saved() -> None:
    wrapper = _wrapper()
    with patch.object(wrapper.router, "completion", return_value=_response()):
        first = _complete(wrapper)
    with capture_logs() as logs, patch.object(wrapper.router, "completion") as mocked:
        _complete(wrapper)

    assert mocked.call_count == 0
    assert not [e for e in logs if e["event"] == "llm_call_started"]
    [call] = _calls(logs)
    assert call["outcome"] == "cache_hit"
    assert call["route"] == "cache"
    assert call["cost_usd"] == 0.0
    assert call["saved_cost_usd"] == first["cost_usd"]


def test_fallback_is_reported_from_the_deployment_that_answered() -> None:
    wrapper = _wrapper()
    fallback = _response(model="claude-haiku-5-5", deployed="claude-haiku-5-5")
    with capture_logs() as logs, patch.object(wrapper.router, "completion", return_value=fallback):
        _complete(wrapper)

    [call] = _calls(logs)
    assert call["route"] == "fallback"
    assert call["fallback_used"] is True
    assert call["provider"] == "anthropic"


def test_failed_call_logs_an_error_event() -> None:
    wrapper = _wrapper()
    with capture_logs() as logs, patch.object(
        wrapper.router, "completion", side_effect=RuntimeError("provider down")
    ):
        with pytest.raises(RuntimeError):
            _complete(wrapper)

    [call] = _calls(logs)
    assert call["log_level"] == "error"
    assert call["outcome"] == "error"
    assert call["error_type"] == "RuntimeError"
    assert call["cost_usd"] == 0.0


def test_stream_logs_usage_and_a_cancelled_stream_is_logged_too() -> None:
    wrapper = _wrapper()
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3, total_tokens=13)
    chunks = [_chunk("a"), _chunk("b"), _chunk(None, "stop", usage)]

    with capture_logs() as logs, patch.object(wrapper.router, "completion", return_value=iter(chunks)):
        list(wrapper.complete_stream(system_prompt="sys", user_message=TRANSCRIPTION))
    [call] = _calls(logs)
    assert (call["mode"], call["outcome"], call["output_tokens"]) == ("stream", "success", 3)

    with capture_logs() as logs, patch.object(wrapper.router, "completion", return_value=iter(chunks)):
        stream = wrapper.complete_stream(system_prompt="sys", user_message="otra transcripcion")
        next(stream)
        stream.close()  # the client went away
    [call] = _calls(logs)
    assert call["outcome"] == "cancelled"
    assert call["output_chars"] == 1


def test_request_context_is_bound_to_the_wrapper_events(context_logs) -> None:
    wrapper = _wrapper()
    logs = context_logs
    with patch.object(wrapper.router, "completion", return_value=_response()):
        with request_context(request_id="abc-123", client="streamlit", session_id="s1"):
            _complete(wrapper)
        _complete(wrapper)  # outside the block: cache hit, no context

    inside, outside = _calls(logs)
    assert (inside["request_id"], inside["client"], inside["session_id"]) == ("abc-123", "streamlit", "s1")
    assert "request_id" not in outside


def test_sse_request_id_reaches_the_events_logged_in_the_worker_thread(context_logs) -> None:
    wrapper = _wrapper()
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12)
    chunks = [_chunk("hola"), _chunk(None, "stop", usage)]
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    try:
        with patch.object(wrapper.router, "completion", return_value=iter(chunks)):
            response = TestClient(app).post(
                "/api/v1/estimate/stream",
                json={"transcription": TRANSCRIPTION},
                headers={"X-Request-ID": "req-42"},
            )
            response.read()
    finally:
        app.dependency_overrides.clear()

    logs = context_logs
    assert response.headers["x-request-id"] == "req-42"
    [call] = _calls(logs)
    assert (call["request_id"], call["client"], call["http_path"]) == (
        "req-42",
        "api",
        "/api/v1/estimate/stream",
    )
    [request] = [e for e in logs if e["event"] == "http_request"]
    assert request["status_code"] == 200


def test_unsafe_request_ids_are_replaced() -> None:
    assert clean_request_id("ok-1.2_3") == "ok-1.2_3"
    replaced = clean_request_id("bad id\nwith newline")
    assert len(replaced) == 32 and replaced != "bad id\nwith newline"


def test_json_output_is_one_object_per_line_without_private_fields(capsys) -> None:
    settings = Settings(
        OPENAI_API_KEY="x", APP_ENV="production", LOG_LEVEL="INFO", OBSERVABILITY_BACKENDS=""
    )
    try:
        configure_logging(settings, force=True)
        with request_context(request_id="r1"):
            structlog.get_logger().info("llm_call", model="m", _output="secret answer")
            structlog.get_logger().debug("hidden_below_level")
        lines = capsys.readouterr().out.strip().splitlines()
    finally:
        structlog.reset_defaults()

    [event] = [json.loads(line) for line in lines]
    assert event["event"] == "llm_call"
    assert event["request_id"] == "r1"
    assert event["service"] == "estimator"
    assert event["environment"] == "production"
    assert event["level"] == "info"
    assert "timestamp" in event
    assert "_output" not in event and "secret answer" not in lines[0]


def test_langfuse_exporter_records_a_generation_with_the_real_latency() -> None:
    spans = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        host="http://localhost:3000",
        tracer_provider=TracerProvider(),
        span_exporter=spans,
    )
    exporter = LangfuseExporter(client)
    common = {"call_id": "c1", "mode": "stream", "requested_model": "gpt-4o-mini"}
    request_id = "0123456789abcdef0123456789abcdef"

    exporter(None, "info", {"event": "llm_call_started", "request_id": request_id, **common})
    time.sleep(0.2)
    exporter(
        None,
        "info",
        {
            "event": "llm_call",
            "request_id": request_id,
            **common,
            "outcome": "success",
            "route": "primary",
            "model": "gpt-4o-mini",
            "input_tokens": 100,
            "output_tokens": 50,
            "cost_usd": 0.00045,
            "latency_ms": 200,
        },
    )
    client.flush()

    [span] = spans.get_finished_spans()
    attrs = span.attributes
    assert attrs["langfuse.observation.type"] == "generation"
    assert attrs["langfuse.observation.model.name"] == "gpt-4o-mini"
    assert json.loads(attrs["langfuse.observation.usage_details"]) == {"input": 100, "output": 50}
    assert json.loads(attrs["langfuse.observation.cost_details"]) == {"total": 0.00045}
    assert format(span.context.trace_id, "032x") == request_id  # grouped by request
    assert (span.end_time - span.start_time) / 1e6 >= 190  # started at llm_call_started
    client.shutdown()


def test_langfuse_exporter_never_breaks_logging() -> None:
    broken = SimpleNamespace(start_observation=lambda **_: 1 / 0, create_trace_id=lambda **_: "x")
    exporter = LangfuseExporter(broken)
    event = {"event": "llm_call", "call_id": "c1", "request_id": "r"}
    assert exporter(None, "info", dict(event)) == event
