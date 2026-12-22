"""Structured logging and the bridge to external observability tools.

structlog is the single source of truth: every component logs events, and the
processor chain decides where they go.

- **Output**: human-readable console in development, one JSON object per line in
  staging and production (``LOG_FORMAT`` overrides it). JSON lines on stdout can be
  shipped as they are by Docker, an OpenTelemetry collector or any log agent.
- **Per-request context**: ``RequestContextMiddleware`` (FastAPI) and
  ``request_context()`` (Streamlit) bind ``request_id``, ``client`` and friends with
  ``structlog.contextvars``, so every event of a request carries them, including the
  wrapper's ``llm_call`` events.
- **Exporters** (``OBSERVABILITY_BACKENDS``), both optional:

  - ``langfuse``: turns each ``llm_call_started`` / ``llm_call`` pair into a Langfuse
    generation (model, tokens, cost, latency, outcome), grouped by ``request_id``.
    Works with Langfuse Cloud and with a self-hosted instance (``LANGFUSE_HOST``).
  - ``logfire``: sends every structlog event to Logfire through its structlog
    processor. Without a token it can still export to any OTLP endpoint
    (``OTEL_EXPORTER_OTLP_ENDPOINT``), such as a self-hosted collector.

Exporters never break logging: a failing backend is reported once and skipped.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from app.config import Settings

LLM_CALL_STARTED = "llm_call_started"
LLM_CALL = "llm_call"
REQUEST_ID_HEADER = "x-request-id"

Processor = Callable[[Any, str, dict[str, Any]], dict[str, Any]]

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_configure_lock = threading.Lock()
_configured = False
_shutdown_hooks: list[Callable[[], None]] = []

log = structlog.get_logger()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def configure_logging(settings: Settings | None = None, *, force: bool = False) -> None:
    """Configure structlog and the enabled exporters. Safe to call more than once:
    FastAPI calls it at import time and Streamlit on every rerun."""
    global _configured
    with _configure_lock:
        if _configured and not force:
            return
        if settings is None:
            from app.config import get_settings

            settings = get_settings()

        shutdown_observability()
        private_processors, public_processors = _build_exporters(settings)

        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                _add_service(settings),
                *private_processors,  # may read fields that start with "_"
                drop_private_fields,  # nothing below sees prompts or answers
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                *public_processors,
                _renderer(settings),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(
                logging.getLevelName(settings.LOG_LEVEL)
            ),
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
            # Loggers are created at import time; caching would freeze the first config.
            cache_logger_on_first_use=False,
        )
        _configured = True


def shutdown_observability() -> None:
    """Flush and close the exporters (called on shutdown and before reconfiguring)."""
    while _shutdown_hooks:
        hook = _shutdown_hooks.pop()
        try:
            hook()
        except Exception:  # noqa: BLE001 — shutting down must not raise
            pass


def json_output(settings: Settings) -> bool:
    if settings.LOG_FORMAT == "json":
        return True
    if settings.LOG_FORMAT == "console":
        return False
    return settings.APP_ENV != "development"


def _renderer(settings: Settings) -> Processor:
    if json_output(settings):
        return structlog.processors.JSONRenderer()
    return structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())


def _add_service(settings: Settings) -> Processor:
    service = settings.OBSERVABILITY_SERVICE_NAME
    environment = settings.APP_ENV

    def add_service(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        event_dict.setdefault("service", service)
        event_dict.setdefault("environment", environment)
        return event_dict

    return add_service


def drop_private_fields(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove fields meant only for exporters (``_input``, ``_output``)."""
    for key in [k for k in event_dict if k.startswith("_")]:
        del event_dict[key]
    return event_dict


def enabled_backends(settings: Settings) -> set[str]:
    return {b.strip().lower() for b in settings.OBSERVABILITY_BACKENDS.split(",") if b.strip()}


def _build_exporters(settings: Settings) -> tuple[list[Processor], list[Processor]]:
    """Return (processors that see private fields, processors that do not)."""
    private: list[Processor] = []
    public: list[Processor] = []
    backends = enabled_backends(settings)
    unknown = backends - {"langfuse", "logfire"}
    if unknown:
        _bootstrap_warning("observability_backend_unknown", backends=sorted(unknown))

    if "langfuse" in backends:
        exporter = LangfuseExporter.from_settings(settings)
        if exporter is not None:
            private.append(exporter)
            _shutdown_hooks.append(exporter.shutdown)

    if "logfire" in backends:
        processor = _logfire_processor(settings)
        if processor is not None:
            public.append(processor)

    return private, public


def _bootstrap_warning(event: str, **fields: Any) -> None:
    """Warn before structlog is configured, in the format it will use."""
    line = structlog.processors.JSONRenderer()(
        None, "warning", {"event": event, "level": "warning", **fields}
    )
    print(line, file=sys.stderr)


# ---------------------------------------------------------------------------
# Per-request context
# ---------------------------------------------------------------------------


def new_request_id() -> str:
    """32 hex characters: also a valid OpenTelemetry / Langfuse trace id."""
    return uuid.uuid4().hex


def clean_request_id(value: str | None) -> str:
    """Accept a caller's id only if it is short and safe to log; otherwise make one."""
    if value and _REQUEST_ID_RE.match(value):
        return value
    return new_request_id()


@contextmanager
def request_context(**fields: Any) -> Iterator[None]:
    """Bind fields to every event logged inside the block, then restore the previous ones."""
    with structlog.contextvars.bound_contextvars(**fields):
        yield


class RequestContextMiddleware:
    """Pure ASGI middleware: binds ``request_id`` for the whole request, including the
    body of a streaming (SSE) response, and returns it in ``X-Request-ID``."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        incoming = headers.get(REQUEST_ID_HEADER.encode(), b"").decode("latin-1")
        request_id = clean_request_id(incoming)
        status_code = 500

        async def send_with_id(message: dict) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [
                    *message["headers"],
                    (REQUEST_ID_HEADER.encode(), request_id.encode()),
                ]
            await send(message)

        path = scope.get("path", "")
        t0 = time.perf_counter()
        with request_context(
            request_id=request_id,
            client="api",
            http_method=scope.get("method"),
            http_path=path,
        ):
            try:
                await self.app(scope, receive, send_with_id)
            finally:
                level = "debug" if path == "/health" else "info"
                getattr(log, level)(
                    "http_request",
                    status_code=status_code,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )


# ---------------------------------------------------------------------------
# Langfuse
# ---------------------------------------------------------------------------


class LangfuseExporter:
    """structlog processor that records each LLM call as a Langfuse generation.

    ``llm_call_started`` opens the generation (so its duration is the real latency)
    and ``llm_call`` closes it with the model, tokens, cost and outcome. A call with
    no start event, such as a cache hit, is recorded in one step.
    """

    def __init__(self, client: Any) -> None:
        self.client = client
        self._open: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._failed = False

    @classmethod
    def from_settings(cls, settings: Settings) -> LangfuseExporter | None:
        if not (settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY):
            _bootstrap_warning(
                "langfuse_disabled", reason="LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not set"
            )
            return None
        try:
            from langfuse import Langfuse
            from opentelemetry.sdk.trace import TracerProvider
        except ImportError:
            _bootstrap_warning("langfuse_disabled", reason="package not installed")
            return None
        client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
            environment=settings.APP_ENV,
            # Own provider: Logfire's spans must not end up in Langfuse, nor the reverse.
            tracer_provider=TracerProvider(),
        )
        return cls(client)

    def __call__(self, _logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        event = event_dict.get("event")
        if event not in (LLM_CALL_STARTED, LLM_CALL):
            return event_dict
        try:
            if event == LLM_CALL_STARTED:
                self._start(event_dict)
            else:
                self._finish(event_dict)
        except Exception as exc:  # noqa: BLE001 — observability must never break a request
            if not self._failed:
                self._failed = True
                _bootstrap_warning(
                    "langfuse_export_failed", error_type=type(exc).__name__, error=str(exc)[:200]
                )
        return event_dict

    def shutdown(self) -> None:
        with self._lock:
            pending = list(self._open.values())
            self._open.clear()
        for generation in pending:
            generation.end()
        self.client.shutdown()

    def _trace_id(self, event_dict: dict[str, Any]) -> str:
        request_id = event_dict.get("request_id") or event_dict.get("call_id") or new_request_id()
        if re.fullmatch(r"[0-9a-f]{32}", request_id):
            return request_id
        return self.client.create_trace_id(seed=request_id)

    def _new_generation(self, event_dict: dict[str, Any]) -> Any:
        return self.client.start_observation(
            trace_context={"trace_id": self._trace_id(event_dict)},
            name=f"llm.{event_dict.get('mode', 'call')}",
            as_type="generation",
            model=event_dict.get("requested_model"),
            input=event_dict.get("_input"),
            model_parameters={"max_tokens": event_dict.get("max_tokens")},
        )

    def _start(self, event_dict: dict[str, Any]) -> None:
        generation = self._new_generation(event_dict)
        with self._lock:
            self._open[event_dict["call_id"]] = generation

    def _finish(self, event_dict: dict[str, Any]) -> None:
        with self._lock:
            generation = self._open.pop(event_dict.get("call_id", ""), None)
        if generation is None:
            generation = self._new_generation(event_dict)

        outcome = event_dict.get("outcome")
        level = {"error": "ERROR", "cancelled": "WARNING"}.get(outcome, "DEFAULT")
        metadata_keys = (
            "request_id", "client", "session_id", "call_id", "mode", "route", "outcome",
            "fallback_used", "finish_reason", "latency_ms", "cache_stored", "saved_cost_usd",
            "provider", "error_type",
        )
        generation.update(
            model=event_dict.get("model") or event_dict.get("requested_model"),
            output=event_dict.get("_output"),
            usage_details={
                "input": event_dict.get("input_tokens", 0),
                "output": event_dict.get("output_tokens", 0),
            },
            cost_details={"total": event_dict.get("cost_usd", 0.0)},
            level=level,
            status_message=event_dict.get("error"),
            metadata={k: event_dict[k] for k in metadata_keys if k in event_dict},
        )
        generation.end()


# ---------------------------------------------------------------------------
# Logfire
# ---------------------------------------------------------------------------


def _logfire_processor(settings: Settings) -> Processor | None:
    try:
        import logfire
    except ImportError:
        _bootstrap_warning("logfire_disabled", reason="package not installed")
        return None

    # pydantic-settings reads .env without exporting it; the OTLP exporter reads os.environ.
    for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_HEADERS"):
        value = getattr(settings, name)
        if value:
            os.environ.setdefault(name, value)

    if not settings.LOGFIRE_TOKEN and not settings.OTEL_EXPORTER_OTLP_ENDPOINT:
        _bootstrap_warning(
            "logfire_disabled", reason="set LOGFIRE_TOKEN or OTEL_EXPORTER_OTLP_ENDPOINT"
        )
        return None

    logfire.configure(
        send_to_logfire="if-token-present",
        token=settings.LOGFIRE_TOKEN,
        service_name=settings.OBSERVABILITY_SERVICE_NAME,
        environment=settings.APP_ENV,
        console=False,  # structlog already prints to the console
        inspect_arguments=False,
    )
    _shutdown_hooks.append(lambda: logfire.force_flush())
    return logfire.StructlogProcessor()


__all__ = [
    "LLM_CALL",
    "LLM_CALL_STARTED",
    "REQUEST_ID_HEADER",
    "LangfuseExporter",
    "RequestContextMiddleware",
    "clean_request_id",
    "configure_logging",
    "drop_private_fields",
    "new_request_id",
    "request_context",
    "shutdown_observability",
]
