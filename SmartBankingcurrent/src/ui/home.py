import requests
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FinAssist AI Hub",
    page_icon="💠",
    layout="centered",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

QUERY_API_URL = "http://localhost:8000/api/v1/query/"

UPLOAD_API_URL = "http://localhost:8000/api/v1/admin/upload"

REQUEST_TIMEOUT = 60
UPLOAD_TIMEOUT = 120


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
<style>

html,
body,
[class*="css"],
.stApp {
    font-family:
        Inter,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        Roboto,
        Helvetica,
        Arial,
        sans-serif;
}


.stApp {
    background: #fff7ed;
    color: #2d1b36;
}


.main .block-container {
    max-width: 920px;
    padding-top: 1.5rem;
    padding-bottom: 5rem;
}


.stAppDeployButton {
    display:none;
}


/* HEADER */

.main-header {

    background: linear-gradient(
        135deg,
        #5b21b6 0%,
        #7c3aed 50%,
        #db2777 100%
    );

    color:white;

    padding:22px 28px;

    border-radius:0 0 18px 18px;

    margin:-1.5rem -1rem 28px -1rem;

    box-shadow:
    0 8px 28px rgba(15,61,104,0.18);

}


.main-header h1 {

    margin:0;

    color:white;

    font-size:28px;

    font-weight:700;

}


.main-header p {

    margin-top:8px;

    color:#fce7f3;

    font-size:14px;

}



/* SIDEBAR */

section[data-testid="stSidebar"] {

    background:#f8fbff;

    border-right:1px solid #e5edf5;

}


.sidebar-title {

    color:#4c1d95;

    font-size:20px;

    font-weight:700;

}


.sidebar-subtitle {

    color:#7c6f86;

    font-size:13px;

    margin-bottom:20px;

}



/* UPLOAD CARD */

.upload-card {

    background:white;

    padding:18px;

    border-radius:14px;

    border:1px solid #eadcf8;

    box-shadow:
    0 4px 16px rgba(31,73,104,0.06);

}



/* CHAT */

div[data-testid="stChatMessage"] {

    font-size:15px;

    line-height:1.6;

}


div[data-testid="stChatInput"] > div {

    background:white !important;

    border:

    1px solid #d6e1ec !important;

    border-radius:16px !important;

}


div[data-testid="stChatInput"] textarea {

    background:white !important;

    color:#2d1b36 !important;

    font-size:15px !important;

}



/* BUTTON */

.stButton > button {

    border-radius:10px;

    font-weight:600;

}



/* ALERT */

div[data-testid="stAlert"] {

    border-radius:12px;

}


</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
<div class="main-header">

<h1>💠 FinAssist Intelligence Center</h1>

<p>
Ask banking questions and get answers from your AI-powered knowledge assistant.
</p>

</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
<div class="sidebar-title">
FinAssist Workspace
</div>

<div class="sidebar-subtitle">

Chat with AI and upload banking documents.

</div>
""",
        unsafe_allow_html=True,
    )

    # -------------------------------
    # RESET CHAT
    # -------------------------------

    if st.button(
        "🧹 Reset Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    # -------------------------------
    # DOCUMENT UPLOAD
    # -------------------------------

    st.markdown(
        """
<div class="upload-card">

<b>📚 Knowledge Library</b>

<p style="font-size:13px;color:#718096;">
Upload PDF documents to improve AI responses.
</p>

</div>
""",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
    )

    if uploaded_file:

        st.caption(f"{uploaded_file.name} " f"({uploaded_file.size/1024:.1f} KB)")

        if st.button(
            "⬆️ Add Document",
            use_container_width=True,
        ):

            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf",
                )
            }

            with st.spinner("Processing document..."):

                try:

                    response = requests.post(
                        UPLOAD_API_URL,
                        files=files,
                        timeout=UPLOAD_TIMEOUT,
                    )

                    if response.status_code in (200, 201):

                        st.success("✅ Document uploaded successfully")

                    else:

                        st.error("Upload failed")

                except requests.exceptions.ConnectionError:

                    st.error("Backend service is not running")

                except Exception:

                    st.error("Unable to upload document")
# --------------------------------------------------
# MAIN CHAT AREA
# --------------------------------------------------


# Display previous conversation

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

query = st.chat_input("Ask your banking question...")


if query and query.strip():

    query = query.strip()

    # Show user message immediately

    with st.chat_message("user"):

        st.write(query)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query,
        }
    )

    # --------------------------------------------------
    # CALL FASTAPI BACKEND
    # --------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner("Searching knowledge base..."):

            try:

                # Matches FastAPI:
                #
                # @router.post("/")
                # def query_endpoint(
                #     request: QueryRequest
                # ):
                #
                # request.query

                payload = {"query": query}

                response = requests.post(
                    QUERY_API_URL,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

                # ----------------------------
                # HTTP ERROR HANDLING
                # ----------------------------

                if response.status_code != 200:

                    if 400 <= response.status_code < 500:

                        st.error("Invalid request. " "Please check your question.")

                    elif response.status_code >= 500:

                        st.error("AI service is temporarily unavailable.")

                    else:

                        st.error("Unable to process request.")

                else:

                    # ----------------------------
                    # RESPONSE PARSING
                    # ----------------------------

                    try:

                        data = response.json()

                    except ValueError:

                        st.error("Backend returned invalid response.")

                        data = None

                    if data is not None:

                        # ---------------------------------
                        # Supports:
                        #
                        # {
                        #    "answer":"..."
                        # }
                        #
                        # OR
                        #
                        # {
                        #    "response":{
                        #       "answer":"..."
                        #    }
                        # }
                        #
                        # ---------------------------------

                        if isinstance(data, dict):

                            if "response" in data:

                                result = data["response"]

                            else:

                                result = data

                        else:

                            result = data

                        # ----------------------------
                        # Extract Answer
                        # ----------------------------

                        if isinstance(result, dict):

                            answer = result.get("answer")

                        else:

                            answer = str(result)

                        if not answer:

                            st.warning("No answer found.")

                        else:

                            st.write(answer)

                            # Save assistant message

                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": answer,
                                }
                            )

                            # ----------------------------
                            # CITATIONS
                            # ----------------------------

                            if isinstance(result, dict):

                                citations = result.get("citations", [])

                                if citations:

                                    st.caption("📚 Sources")

                                    for item in citations:

                                        if isinstance(item, dict):

                                            page = item.get("page", "N/A")

                                            source = item.get("question", "Document")

                                            st.caption(f"Page {page} — {source}")

            except requests.exceptions.Timeout:

                st.error("Request timed out. Please try again.")

            except requests.exceptions.ConnectionError:

                st.error("Cannot connect to backend. " "Please start FastAPI server.")

            except requests.exceptions.RequestException:

                st.error("Backend communication error.")

            except Exception:

                st.error("Unexpected error occurred.")
# --------------------------------------------------
# OPTIONAL BACKEND HEALTH CHECK
# --------------------------------------------------

with st.sidebar:

    st.divider()

    st.caption("Backend Status")

    try:

        health = requests.get(
            "http://localhost:8000/",
            timeout=3,
        )

        if health.status_code < 500:

            st.success("🟢 API Online")

        else:

            st.warning("🟡 API Running with Issues")

    except requests.exceptions.RequestException:

        st.error("🔴 API Offline")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
<br>

<div style="
text-align:center;
color:#94a3b8;
font-size:12px;
padding-top:20px;
">

FinAssist AI Hub • Powered by Banking Knowledge Intelligence

</div>

""",
    unsafe_allow_html=True,
)
