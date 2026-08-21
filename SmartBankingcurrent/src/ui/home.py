import time
import uuid

import requests
import streamlit as st

st.set_page_config(
    page_title="FinAssist AI Hub",
    page_icon="💠",
    layout="centered",
    initial_sidebar_state="expanded",
)

QUERY_API_URL = "http://localhost:8000/api/v1/query/"
UPLOAD_API_URL = "http://localhost:8000/api/v1/upload/"
HEALTH_URL = "http://localhost:8000/health"
REQUEST_TIMEOUT = 90
UPLOAD_TIMEOUT = 180
MAX_SESSIONS = 5
MAX_HISTORY_TO_API = 10

st.markdown(
    """
<style>
.stApp { background: #fff7ed; color: #2d1b36; }
.main .block-container { max-width: 920px; padding-top: 1.5rem; padding-bottom: 5rem; }
.main-header { background: linear-gradient(135deg,#5b21b6 0%,#7c3aed 50%,#db2777 100%); color:white; padding:22px 28px; border-radius:0 0 18px 18px; margin:-1.5rem -1rem 28px -1rem; box-shadow:0 8px 28px rgba(15,61,104,.18); }
.main-header h1 { margin:0; color:white; font-size:28px; font-weight:700; }
.main-header p { margin-top:8px; color:#fce7f3; font-size:14px; }
section[data-testid="stSidebar"] { background:#f8fbff; border-right:1px solid #e5edf5; }
div[data-testid="stChatMessage"] { font-size:15px; line-height:1.6; }
div[data-testid="stChatInput"] > div { background:white !important; border:1px solid #d6e1ec !important; border-radius:16px !important; }
.stButton > button { border-radius:10px; font-weight:600; }
</style>
""",
    unsafe_allow_html=True,
)


def new_session(title="New banking chat"):
    return {
        "id": uuid.uuid4().hex[:8],
        "title": title,
        "created_at": time.time(),
        "messages": [],
    }


if "sessions" not in st.session_state:
    first = new_session("Banking chat 1")
    st.session_state.sessions = {first["id"]: first}
    st.session_state.active_session_id = first["id"]


def active_session():
    return st.session_state.sessions[st.session_state.active_session_id]


def create_session():
    if len(st.session_state.sessions) >= MAX_SESSIONS:
        inactive = [
            s for sid, s in st.session_state.sessions.items()
            if sid != st.session_state.active_session_id
        ]
        if inactive:
            oldest = min(inactive, key=lambda s: s["created_at"])
            del st.session_state.sessions[oldest["id"]]
        else:
            st.warning("You can keep up to 5 sessions. Reset this session before creating another one.")
            return

    number = len(st.session_state.sessions) + 1
    session = new_session(f"Banking chat {number}")
    st.session_state.sessions[session["id"]] = session
    st.session_state.active_session_id = session["id"]


st.markdown(
    """
<div class="main-header">
<h1>💠 FinAssist Intelligence Center</h1>
<p>Banking policies, products, customer records and transaction intelligence.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 💬 Sessions")

    if st.button("➕ New session", use_container_width=True):
        create_session()
        st.rerun()

    st.caption(f"Up to {MAX_SESSIONS} conversations are kept in this browser session.")

    for sid, session in sorted(
        st.session_state.sessions.items(),
        key=lambda item: item[1]["created_at"],
        reverse=True,
    ):
        label = session["title"]
        if sid == st.session_state.active_session_id:
            label = f"● {label}"
        if st.button(label, key=f"session_{sid}", use_container_width=True):
            st.session_state.active_session_id = sid
            st.rerun()

    if st.button("🧹 Clear current session", use_container_width=True):
        active_session()["messages"] = []
        active_session()["title"] = "New banking chat"
        st.rerun()

    st.divider()
    st.markdown("### 📚 Knowledge Library")
    uploaded_file = st.file_uploader("Upload banking PDF", type=["pdf"])

    if uploaded_file and st.button("⬆️ Add Document", use_container_width=True):
        files = {
            "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")
        }
        with st.spinner("Processing banking document..."):
            try:
                response = requests.post(UPLOAD_API_URL, files=files, timeout=UPLOAD_TIMEOUT)
                if response.status_code in (200, 201):
                    st.success("Document uploaded and indexed.")
                else:
                    st.error(f"Upload failed: {response.text[:500]}")
            except requests.exceptions.RequestException as exc:
                st.error(f"Backend communication error: {exc}")

    st.divider()
    st.caption("Backend status")
    try:
        health = requests.get(HEALTH_URL, timeout=3)
        if health.ok:
            st.success("🟢 API Online")
        else:
            st.warning("🟡 API Running with Issues")
    except requests.exceptions.RequestException:
        st.error("🔴 API Offline")

session = active_session()

# Render conversation chronologically: older messages first, newest at bottom.
for message in session["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("citations"):
            with st.expander("📚 Sources", expanded=False):
                for citation in message["citations"]:
                    source = citation.get("source", "Unknown document")
                    page = citation.get("page", "N/A")
                    section = citation.get("section", "N/A")
                    score = citation.get("score")
                    score_text = f" • score {score:.3f}" if isinstance(score, (int, float)) else ""
                    st.markdown(f"**{source}** — page {page} — {section}{score_text}")

query = st.chat_input("Ask a banking question...")

if query and query.strip():
    query = query.strip()
    if not session["messages"]:
        session["title"] = query[:45] + ("..." if len(query) > 45 else "")

    # Send prior turns so follow-up questions retain conversation context.
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in session["messages"][-MAX_HISTORY_TO_API:]
    ]

    session["messages"].append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    QUERY_API_URL,
                    json={
                        "query": query,
                        "session_id": session["id"],
                        "chat_history": history,
                    },
                    timeout=REQUEST_TIMEOUT,
                )

                if response.status_code != 200:
                    st.error(f"AI service error ({response.status_code}): {response.text[:500]}")
                else:
                    data = response.json()
                    answer = data.get("answer", "")
                    citations = data.get("citations", []) or []

                    if not answer:
                        st.warning("No answer was returned by the assistant.")
                    else:
                        st.write(answer)
                        session["messages"].append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "citations": citations,
                                "route": data.get("route"),
                            }
                        )

                        if citations:
                            with st.expander("📚 Sources", expanded=False):
                                for citation in citations:
                                    source = citation.get("source", "Unknown document")
                                    page = citation.get("page", "N/A")
                                    section = citation.get("section", "N/A")
                                    score = citation.get("score")
                                    score_text = f" • score {score:.3f}" if isinstance(score, (int, float)) else ""
                                    st.markdown(
                                        f"**{source}** — page {page} — {section}{score_text}"
                                    )

            except requests.exceptions.Timeout:
                st.error("Request timed out. Please try again.")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI. Start the backend first.")
            except requests.exceptions.RequestException as exc:
                st.error(f"Backend communication error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")
