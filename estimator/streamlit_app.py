"""Streamlit chat UI for the estimator.

Streamlit acts as an HTTP client of the FastAPI service: it POSTs to
``/api/v1/estimate/stream`` and renders the SSE chunks live with
``st.write_stream``. The endpoint URL is read from ``ESTIMATOR_API_BASE_URL``
(loaded from the same ``.env`` as the API), so the same UI works against a
local uvicorn or against docker-compose.

The sidebar shows what the model is working with: the active system prompt and
the CAG examples (``GET /api/v1/context``) plus the metrics of the last call
(``metrics`` SSE event).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
STREAM_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/estimate/stream"
CONTEXT_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/context"

st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption(
    "Paste a meeting transcription. The answer streams token by token from the "
    "FastAPI service over Server-Sent Events."
)


def stream_estimation(transcription: str) -> Iterator[str]:
    """POST to the SSE endpoint and yield text chunks as they arrive.

    Per the SSE spec, a single message with internal newlines is serialised as
    multiple ``data:`` lines, and the client must join them with ``\\n`` to
    reconstruct the original payload. A blank line terminates the message.

    The ``metrics`` event is not text: it is stored in the session for the sidebar.
    """
    payload = {"transcription": transcription}
    with httpx.stream(
        "POST",
        STREAM_ENDPOINT,
        json=payload,
        timeout=httpx.Timeout(120.0, connect=10.0),
        headers={"Accept": "text/event-stream"},
    ) as response:
        response.raise_for_status()
        current_event = "token"
        data_lines: list[str] = []
        for raw_line in response.iter_lines():
            if raw_line == "":
                if data_lines:
                    payload_text = "\n".join(data_lines)
                    data_lines = []
                    if current_event == "token":
                        yield payload_text
                    elif current_event == "metrics":
                        st.session_state.last_metrics = json.loads(payload_text)
                    elif current_event == "error":
                        yield f"\n\n[error] {payload_text}"
                    elif current_event == "done":
                        return
                current_event = "token"
                continue
            if raw_line.startswith("event:"):
                current_event = raw_line[6:].strip()
            elif raw_line.startswith("data:"):
                # The SSE spec defines exactly one space after `data:` as
                # framing, not payload — preserve any further whitespace.
                data_lines.append(
                    raw_line[6:] if raw_line.startswith("data: ") else raw_line[5:]
                )


@st.cache_data(ttl=60, show_spinner=False)
def fetch_context() -> dict:
    """Return the system prompt and CAG examples the API is using."""
    response = httpx.get(CONTEXT_ENDPOINT, timeout=10.0)
    response.raise_for_status()
    return response.json()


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

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        st.session_state.last_metrics = None
        try:
            for chunk in stream_estimation(prompt):
                full_response += chunk
                placeholder.markdown(full_response + "▍")
            placeholder.markdown(full_response)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 422:
                full_response = "The transcription is too short: paste at least 50 characters."
            else:
                full_response = f"The estimator returned an error: {exc}"
            placeholder.error(full_response)
        except httpx.HTTPError as exc:
            full_response = f"Could not reach the estimator at `{STREAM_ENDPOINT}`: {exc}"
            placeholder.error(full_response)
        response = full_response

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
    else:
        st.caption("Send a transcription to see its metrics.")

    st.header("CAG context")
    try:
        context = fetch_context()
    except httpx.HTTPError as exc:
        st.warning(f"Could not load the context from the API: {exc}")
    else:
        with st.expander("System prompt (read-only)"):
            st.code(context["system_prompt"], language="markdown", wrap_lines=True)
        st.caption(f"{len(context['examples'])} reference estimations in the prompt")
        for example in context["examples"]:
            with st.expander(example["title"]):
                st.markdown(f"**Meeting summary:** {example['meeting_summary']}")
                st.markdown(example["estimation"])

    st.header("Service")
    st.code(STREAM_ENDPOINT, language="text")
    primary = os.getenv("PRIMARY_MODEL", "gpt-4o-mini")
    fallback = os.getenv("FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    st.markdown(f"**Primary model:** `{primary}`")
    st.markdown(f"**Fallback model:** `{fallback}`")
    st.markdown(f"**Cache TTL:** `{os.getenv('CACHE_TTL', '86400')}s`")
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.last_metrics = None
        st.rerun()
