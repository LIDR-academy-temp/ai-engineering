"""Streamlit chat UI for the estimator.

Streamlit calls the LLM wrapper directly, in its own process: the wrapper checks the
Redis cache and, on a miss, calls the LLM with ``stream=True``. The chunks are rendered
live with ``st.write_stream``. FastAPI is not needed to use this UI; other clients
consume the same wrapper through ``POST /api/v1/estimate/stream`` (SSE).

The sidebar shows what the model is working with: the active system prompt, the CAG
examples and the metrics of the last call.

Every message runs inside a logging context (``request_id``, ``session_id``,
``client="streamlit"``), so the wrapper's ``llm_call`` event can be traced back to it in
the terminal, in the JSON logs and in Langfuse/Logfire.
"""

from __future__ import annotations

from collections.abc import Iterator

import streamlit as st

from app.config import get_settings
from app.context.examples import select_examples
from app.dependencies import get_llm_wrapper
from app.observability import configure_logging, new_request_id, request_context
from app.schemas.estimation import MIN_TRANSCRIPTION_LENGTH
from app.services.llm_service import DEFAULT_NUM_EXAMPLES, build_system_prompt

st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption("Paste a meeting transcription. The answer streams token by token from the LLM.")

try:
    settings = get_settings()
    configure_logging(settings)  # once per process; later reruns skip it
    wrapper = get_llm_wrapper()
except ValueError as exc:  # missing API key or invalid settings
    st.error("The estimator is not configured. Check the API keys and models in `.env`.")
    st.code(str(exc), language="text")
    st.stop()

system_prompt = build_system_prompt()


def stream_estimation(transcription: str) -> Iterator[str]:
    """Yield the wrapper's chunks and keep the call metrics for the sidebar."""
    st.session_state.last_metrics = yield from wrapper.complete_stream(
        system_prompt=system_prompt,
        user_message=transcription,
    )


def answer(transcription: str) -> str:
    """Render the assistant's answer and return the text to keep in the history."""
    if len(transcription) < MIN_TRANSCRIPTION_LENGTH:
        message = (
            "The transcription is too short: "
            f"paste at least {MIN_TRANSCRIPTION_LENGTH} characters."
        )
        st.error(message)
        return message
    request_id = new_request_id()
    st.session_state.last_request_id = request_id
    try:
        with request_context(
            request_id=request_id,
            session_id=st.session_state.session_id,
            client="streamlit",
        ):
            return st.write_stream(stream_estimation(transcription))
    except Exception as exc:  # noqa: BLE001 — the wrapper already logs the details
        message = f"The estimation failed ({type(exc).__name__}). See the terminal for details."
        st.error(message)
        return message


if "session_id" not in st.session_state:
    st.session_state.session_id = new_request_id()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Paste your meeting transcription here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.last_metrics = None
    with st.chat_message("assistant"):
        response = answer(prompt)
    st.session_state.messages.append({"role": "assistant", "content": response})


with st.sidebar:
    st.header("Last call")
    if metrics := st.session_state.last_metrics:
        st.markdown(f"**Model:** `{metrics['model']}`")
        col_in, col_out = st.columns(2)
        col_in.metric("Input tokens", f"{metrics['usage']['input_tokens']:,}")
        col_out.metric("Output tokens", f"{metrics['usage']['output_tokens']:,}")
        st.metric("Response time", f"{metrics['latency_ms'] / 1000:.2f} s")
        if metrics["cache_hit"]:
            st.caption("Served from cache: token counts are those of the original call.")
        st.caption(f"Request ID: `{st.session_state.get('last_request_id', '-')}`")
    else:
        st.caption("Send a transcription to see its metrics.")

    st.header("CAG context")
    with st.expander("System prompt (read-only)"):
        st.code(system_prompt, language="markdown", wrap_lines=True)
    examples = select_examples(DEFAULT_NUM_EXAMPLES)
    st.caption(f"{len(examples)} reference estimations in the prompt")
    for example in examples:
        with st.expander(example.title):
            st.markdown(f"**Meeting summary:** {example.meeting_summary}")
            st.markdown(example.estimation_markdown)

    st.header("Service")
    st.markdown(f"**Primary model:** `{wrapper.primary_model}`")
    st.markdown(f"**Fallback model:** `{wrapper.fallback_model or 'none'}`")
    st.markdown(f"**Cache TTL:** `{settings.CACHE_TTL}s`")
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.last_metrics = None
        st.rerun()
