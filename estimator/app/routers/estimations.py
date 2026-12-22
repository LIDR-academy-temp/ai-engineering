import asyncio
import json
from collections.abc import AsyncIterator

import structlog
from fastapi import APIRouter, Depends, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.context.examples import select_examples
from app.dependencies import get_llm_wrapper
from app.schemas.estimation import (
    ContextExample,
    ContextResponse,
    EstimationRequest,
    EstimationResponse,
    StreamEstimationRequest,
)
from app.services.evaluation import evaluate_estimation_structure
from app.services.llm_service import (
    DEFAULT_NUM_EXAMPLES,
    GenerationOptions,
    LLMServiceError,
    build_system_prompt,
    generate_estimation,
)
from app.services.llm_wrapper import LLMWrapper

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])


@router.get("/context", response_model=ContextResponse)
async def get_context() -> ContextResponse:
    """Return the system prompt and CAG examples that POST /estimate/stream uses."""
    return ContextResponse(
        system_prompt=build_system_prompt(),
        examples=[
            ContextExample(
                title=ex.title,
                meeting_summary=ex.meeting_summary,
                estimation=ex.estimation_markdown,
            )
            for ex in select_examples(DEFAULT_NUM_EXAMPLES)
        ],
    )


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: EstimationRequest) -> EstimationResponse:
    """Receive a meeting transcription and return a software project estimation."""
    opts = GenerationOptions(
        preprocessing=request.preprocessing,
        example_format=request.example_format,
        num_examples=request.num_examples,
        use_examples=request.use_examples,
        model=request.model,
        max_tokens=request.max_tokens,
        thinking_budget=request.thinking_budget,
    )

    try:
        result = generate_estimation(request.transcription, opts)
    except LLMServiceError as exc:
        log.error("estimation_endpoint_error", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

    validation = (
        evaluate_estimation_structure(result["estimation"], result["finish_reason"])
        if request.evaluate
        else None
    )

    return EstimationResponse(**result, validation=validation)


@router.post("/estimate/stream")
async def create_estimation_stream(
    request: StreamEstimationRequest,
    wrapper: LLMWrapper = Depends(get_llm_wrapper),
) -> EventSourceResponse:
    """Stream a software estimation token by token via Server-Sent Events.

    Public entry point for external clients; the Streamlit UI calls the wrapper directly.

    The streaming path is intentionally simpler than POST /estimate: it skips
    two-phase preprocessing and structural validation, since both fight the UX
    benefit of streaming (intermediate phase 1 tokens would leak; validation
    only makes sense over the complete text).

    Events: ``token`` (text), then ``metrics`` (JSON: model, provider, usage,
    latency_ms, cache_hit) and ``done``; or ``error`` if the call fails.
    """
    system_prompt = build_system_prompt()

    async def event_generator() -> AsyncIterator[dict]:
        chunks = wrapper.complete_stream(
            system_prompt=system_prompt,
            user_message=request.transcription,
            model_override=request.model,
            max_tokens=request.max_tokens,
        )

        result: dict | None = None

        def _next_chunk() -> str | None:
            nonlocal result
            try:
                return next(chunks)
            except StopIteration as stop:
                result = stop.value
                return None
            except Exception as exc:  # noqa: BLE001 — surface as SSE error event
                log.error("estimate_stream_failed", error=str(exc), error_type=type(exc).__name__)
                raise

        try:
            while True:
                # to_thread copies the context, so the wrapper's events keep the request_id.
                chunk = await asyncio.to_thread(_next_chunk)
                if chunk is None:
                    break
                if chunk:
                    yield {"event": "token", "data": chunk}
            if result:
                metrics = {
                    key: result[key]
                    for key in ("model", "provider", "usage", "latency_ms", "cache_hit")
                }
                yield {"event": "metrics", "data": json.dumps(metrics)}
            yield {"event": "done", "data": "[DONE]"}
        except Exception:  # noqa: BLE001
            # Details stay in the server log: provider errors may expose internals.
            yield {"event": "error", "data": "The estimation could not be completed."}

    return EventSourceResponse(event_generator())
