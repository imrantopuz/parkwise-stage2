"""Streamlit chat UI for ParkWise Central.

    streamlit run ui/app.py
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from client import ApiError, ChatClient  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000")
EXAMPLES = [
    "How much is parking for 2 hours and 10 minutes?",
    "How many free spaces are there right now?",
    "Where can I park a camper van?",
    "Is a charger free tomorrow from 10:00 to 11:00?",
    "I'd like to book a day pass",
    "Book a charger for tomorrow at 14:00",
]

st.set_page_config(page_title="ParkWise Assistant", page_icon="🅿️", layout="centered")


@st.cache_resource
def get_client(url: str) -> ChatClient:
    return ChatClient(url)


def new_session() -> None:
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.history = []
    st.session_state.waiting_refs = []  # bookings waiting for the administrator


def add_notifications(notes: list[str]) -> None:
    """Administrator decisions (Stage 2) are shown as assistant messages with a bell."""
    for note in notes:
        st.session_state.history.append({"role": "assistant", "content": f"🔔 {note}"})
        st.session_state.waiting_refs = [r for r in st.session_state.waiting_refs if r not in note]


if "session_id" not in st.session_state:
    new_session()

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", API_URL)
    provider = st.radio("LLM", ["ollama", "gemini", "openai"], format_func=lambda p: {
        "ollama": "Local open-source model (Ollama, CPU)", "gemini": "Google Gemini", "openai": "OpenAI"}[p])
    show_debug = st.toggle("Show sources and timings", value=True)
    st.button("New conversation", on_click=new_session, use_container_width=True)
    client = get_client(api_url)
    try:
        h = client.health()
        msg = f"API {h['status']} · {h.get('knowledge_chunks', '?')} knowledge chunks"
        if h["status"] == "ok":
            st.success(msg)
        else:
            st.warning(msg + (f"\n\n{h['knowledge_error']}" if h.get("knowledge_error") else ""))
    except ApiError as exc:
        st.error(str(exc))
    st.caption(f"Session: `{st.session_state.session_id[:8]}`")

st.title("🅿️ ParkWise Assistant")
st.caption("Ask about prices, availability, EV charging and rules, or book a day pass or a charging slot. "
           "Bookings are approved by an administrator; you get the payment link here. "
           "Never share card details in the chat.")


def render_debug(meta: dict) -> None:
    if not show_debug or not meta:
        return
    with st.expander(f"intent: {meta.get('intent')} · {meta.get('provider')} ({meta.get('model')}) · "
                     f"{meta.get('timings_ms', {}).get('total', 0):.0f} ms"):
        if meta.get("blocked"):
            st.warning(f"Blocked by guardrail: {meta.get('block_reason')}")
        if meta.get("sources"):
            st.write("Sources:", ", ".join(f"`{s}`" for s in meta["sources"]))
        if meta.get("llm_error"):
            st.error(f"LLM error: {meta['llm_error']}")
        st.json(meta.get("timings_ms", {}))


for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        render_debug(turn.get("meta"))


@st.fragment(run_every=5)
def wait_for_admin() -> None:
    """While a booking waits for the administrator, check every 5 s whether the decision has arrived."""
    try:
        notes = client.notifications(st.session_state.session_id)
    except ApiError:
        return
    if notes:
        add_notifications(notes)
        st.rerun()
    st.caption(f"⏳ Waiting for the administrator: {', '.join(st.session_state.waiting_refs)}")


if st.session_state.get("waiting_refs"):
    wait_for_admin()

if not st.session_state.history:
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

prompt = st.chat_input("Type your message") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                meta = client.chat(st.session_state.session_id, prompt, provider)
                answer = meta["answer"]
            except ApiError as exc:
                meta, answer = {}, f"⚠️ {exc}"
        for note in meta.get("notifications") or []:
            st.markdown(f"🔔 {note}")
        st.markdown(answer)
        render_debug(meta)
    add_notifications(meta.get("notifications") or [])
    st.session_state.history.append({"role": "assistant", "content": answer, "meta": meta})
    if (meta.get("approval") or {}).get("reference"):
        st.session_state.waiting_refs.append(meta["approval"]["reference"])
        st.rerun()
