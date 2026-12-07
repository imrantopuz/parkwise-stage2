"""Administrator page (Stage 2): approve or refuse reservations, or ask the admin assistant.

Opened from the sidebar of the chat UI. Needs the admin token (the same one as /admin/ingest)."""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parents[1]))
from client import ApiError, ChatClient  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000")
MAILPIT_URL = os.getenv("MAILPIT_URL", "http://localhost:8025")

st.set_page_config(page_title="ParkWise Administrator", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_client(url: str) -> ChatClient:
    return ChatClient(url, timeout=120)


client = get_client(API_URL)
st.session_state.setdefault("admin_session", uuid.uuid4().hex)
st.session_state.setdefault("admin_history", [])

with st.sidebar:
    token = st.text_input("Admin token", type="password", key="admin_token")
    st.link_button("Open the admin mailbox (Mailpit)", MAILPIT_URL, use_container_width=True)

st.title("🛡️ ParkWise Administrator")
st.caption("Bookings made in the chat wait here (and in your e-mail) for your decision. "
           "The customer is told in the chat as soon as you decide.")
if not token:
    st.info("Enter the admin token in the sidebar.")
    st.stop()


def decide(reference: str, action: str, reason: str | None) -> None:
    try:
        st.session_state.flash = client.decide(token, reference, action, reason)["message"]
    except ApiError as exc:
        st.session_state.flash = f"⚠️ {exc}"


requests_tab, assistant_tab = st.tabs(["Requests", "Admin assistant"])

with requests_tab:
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    try:
        everything = client.approvals(token)
    except ApiError as exc:
        st.error(str(exc))
        st.stop()
    pending = [r for r in everything if r["status"] == "pending"]
    st.subheader(f"Waiting for approval ({len(pending)})")
    if not pending:
        st.write("Nothing is waiting. 🎉")
    for r in pending:
        ref, res = r["reference"], r["reservation"]
        with st.container(border=True):
            st.markdown(f"**{ref}** · {r['description']} · **{res['price_usd']:g} USD**")
            st.caption(f"Customer: {res['name']} {res['surname']} · plate {res['car_plate']} · "
                       f"requested {r['created_at']} UTC · e-mail: {r['email_status'] or 'queued'}")
            st.info(f"Assistant's note: {r['assessment'] or 'being prepared...'}")
            reason = st.text_input("Reason for the customer (required to refuse)", key=f"reason-{ref}")
            ok_col, no_col, _ = st.columns([1, 1, 4])
            if ok_col.button("Approve", key=f"approve-{ref}", type="primary", use_container_width=True):
                decide(ref, "approve", reason)
                st.rerun()
            if no_col.button("Refuse", key=f"refuse-{ref}", use_container_width=True):
                if not reason.strip():
                    st.warning("Please write a reason for the customer.")
                else:
                    decide(ref, "refuse", reason)
                    st.rerun()
    st.button("Refresh", key="refresh")

    decided = [r for r in everything if r["status"] != "pending"][:20]
    if decided:
        st.subheader("Recent decisions")
        st.dataframe([{"reference": r["reference"], "request": r["description"], "status": r["status"],
                       "by": r["decided_by"], "reason": r["reason"] or "", "at (UTC)": r["decided_at"]}
                      for r in decided], hide_index=True, use_container_width=True)

with assistant_tab:
    st.caption("Write e.g. `list`, `approve DP-000123`, `refuse CH-000045 because the chargers are closed`, "
               "or in your own words; free text is confirmed with you before anything changes.")
    for role, text in st.session_state.admin_history:
        with st.chat_message(role):
            st.markdown(text)
    if prompt := st.chat_input("Message to the admin assistant", key="admin_input"):
        st.session_state.admin_history.append(("user", prompt))
        try:
            answer = client.admin_chat(token, st.session_state.admin_session, prompt)
        except ApiError as exc:
            answer = f"⚠️ {exc}"
        st.session_state.admin_history.append(("assistant", answer))
        st.rerun()
