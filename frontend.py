"""Streamlit frontend for the Role-Based Enterprise Knowledge & Policy Copilot."""

from __future__ import annotations

import html
import os
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
UPLOAD_ENDPOINT = f"{API_BASE_URL}/upload"
CHAT_ENDPOINT = f"{API_BASE_URL}/chat"

QUICK_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "📋 Annual Leave & WFH Policy",
        "What is the annual leave and work from home policy?",
    ),
    (
        "💼 Intern Stipend & Compensation",
        "What is the intern stipend and senior manager salary structure?",
    ),
    (
        "🔧 ERR-504 Gateway Resolution",
        "How do I troubleshoot ERR-504-GATEWAY?",
    ),
    (
        "🔐 Check Data Privacy & Email Policy",
        "Can I share confidential data externally? Contact me at alex@company.com",
    ),
)

st.set_page_config(
    page_title="VaultIQ | Enterprise RBAC Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* ===== Dark SaaS Foundation ===== */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #0B0F19 !important;
        background-color: #0B0F19 !important;
        color: #F1F5F9 !important;
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    [data-testid="stAppViewContainer"] > .main {
        background: radial-gradient(circle at 12% 0%, #111b33 0%, #0B0F19 42%, #070A12 100%) !important;
    }
    [data-testid="stHeader"] {
        background-color: #0B0F19 !important;
        border-bottom: 1px solid rgba(30, 41, 59, 0.7);
    }
    [data-testid="stToolbar"] * {
        color: #CBD5E1 !important;
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.2rem;
        max-width: 1140px;
    }

    /* ===== Crisp General Text & Inline Code ===== */
    [data-testid="stMarkdownContainer"] {
        background: transparent !important;
        color: #F8FAFC;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] ol,
    [data-testid="stMarkdownContainer"] ul,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] p,
    [data-testid="stRadio"] span {
        color: #F8FAFC;
    }
    [data-testid="stAlert"],
    .stAlert,
    [data-testid="stAlertContainer"],
    [data-testid="stNotification"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }
    [data-testid="stAlert"] *,
    .stAlert *,
    [data-testid="stAlertContainer"] * {
        background-color: transparent !important;
        color: #F8FAFC !important;
    }
    [data-testid="stMarkdownContainer"] code {
        background-color: #111827 !important;
        color: #38BDF8 !important;
        border: 1px solid #1E293B !important;
        border-radius: 6px !important;
        padding: 0.12rem 0.4rem !important;
        font-size: 0.85em !important;
    }

    /* ===== Sidebar Dark Glass & Uploader ===== */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background: #0F172A !important;
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #F1F5F9 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #1E293B !important;
    }
    [data-testid="stFileUploader"],
    [data-testid="stFileUploader"] > div {
        background-color: transparent !important;
    }
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {
        background-color: #111827 !important;
        border: 1px dashed #3B82F6 !important;
        border-radius: 12px !important;
        color: #F8FAFC !important;
    }
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] div {
        background-color: transparent !important;
        color: #F8FAFC !important;
    }
    [data-testid="stFileUploaderDropzone"] small {
        color: #94A3B8 !important;
    }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"],
    [data-testid="stFileUploaderDropzone"] [data-testid="baseButton-secondary"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #334155 !important;
        border-color: #3B82F6 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploader"] ul,
    [data-testid="stFileUploader"] ul li,
    [data-testid="stUploadedFile"] {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
        color: #F8FAFC !important;
    }
    [data-testid="stFileUploaderFile"] *,
    [data-testid="stUploadedFile"] * {
        background-color: transparent !important;
        color: #F8FAFC !important;
    }
    [data-testid="stFileUploaderFile"] small,
    [data-testid="stFileUploaderFileData"] small {
        color: #94A3B8 !important;
    }
    [data-testid="stFileUploaderFileName"] {
        color: #F8FAFC !important;
    }
    [data-testid="stFileUploaderDeleteBtn"],
    [data-testid="stFileUploaderDeleteBtn"] button {
        background-color: transparent !important;
        color: #94A3B8 !important;
        border: none !important;
    }
    [data-testid="stFileUploaderDeleteBtn"]:hover,
    [data-testid="stFileUploaderDeleteBtn"] button:hover {
        color: #F87171 !important;
    }
    [data-testid="stSidebar"] .stCaptionContainer,
    [data-testid="stSidebar"] .stCaptionContainer p {
        color: #94A3B8 !important;
    }
    .indexed-file-pill {
        background: #111827;
        border: 1px solid #1E293B;
        color: #38BDF8;
        padding: 6px 10px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 6px;
        word-break: break-word;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    /* ===== Hero Header & Status Bar ===== */
    .hero-card {
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.88) 0%, rgba(30, 41, 59, 0.62) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, #60A5FA 0%, #A78BFA 50%, #34D399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-subtitle {
        font-size: 0.86rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }
    .status-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 0.9rem;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
    }

    /* ===== Reusable Badges ===== */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.34rem 0.78rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.2;
        white-space: nowrap;
        letter-spacing: 0.01em;
    }
    .badge-role-intern {
        background: rgba(249, 115, 22, 0.16);
        color: #FDBA74;
        border: 1px solid rgba(251, 146, 60, 0.45);
    }
    .badge-role-manager {
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(52, 211, 153, 0.42);
    }
    .badge-engine {
        background: rgba(99, 102, 241, 0.16);
        color: #C7D2FE;
        border: 1px solid rgba(129, 140, 248, 0.40);
    }
    .badge-security {
        background: rgba(16, 185, 129, 0.14);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.38);
    }
    .sidebar-role-badge {
        width: 100%;
        justify-content: center;
        padding: 0.5rem 0.8rem;
        border-radius: 10px;
        font-size: 0.82rem;
        margin: 0.35rem 0 0.65rem 0;
        box-sizing: border-box;
    }

    /* ===== Distinct Chat Bubbles & Alignment ===== */
    .msg-marker-user,
    .msg-marker-bot {
        display: none;
    }
    [data-testid="stChatMessage"] {
        background: transparent !important;
        background-color: transparent !important;
        color: #F8FAFC !important;
        padding: 0.35rem 0.1rem !important;
        gap: 0.7rem !important;
    }
    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
        background-color: #111827 !important;
        color: #F8FAFC !important;
    }
    /* User message: right-aligned accent-tinted card */
    [data-testid="stChatMessage"]:has(.msg-marker-user) {
        flex-direction: row-reverse !important;
        justify-content: flex-start !important;
    }
    [data-testid="stChatMessage"]:has(.msg-marker-user) [data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, #1E293B 0%, #172554 100%) !important;
        border: 1px solid rgba(59, 130, 246, 0.55) !important;
        border-radius: 16px 4px 16px 16px !important;
        padding: 0.85rem 1.1rem !important;
        max-width: 78% !important;
        margin-left: auto !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.45);
    }
    /* Assistant message: left-aligned sleek dark glass card */
    [data-testid="stChatMessage"]:has(.msg-marker-bot) [data-testid="stChatMessageContent"] {
        background: rgba(17, 24, 39, 0.86) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(99, 102, 241, 0.38) !important;
        border-left: 3px solid #34D399 !important;
        border-radius: 4px 16px 16px 16px !important;
        padding: 0.95rem 1.2rem !important;
        max-width: 88% !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
    }
    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        background: #1E293B !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    }
    .msg-sender-user {
        font-size: 0.74rem;
        font-weight: 700;
        color: #93C5FD;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.32rem;
        text-align: right;
    }
    .msg-sender-bot {
        font-size: 0.74rem;
        font-weight: 700;
        color: #6EE7B7;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.4rem;
    }
    .user-bubble-text {
        color: #F1F5F9;
        font-size: 0.95rem;
        line-height: 1.5;
        text-align: right;
        white-space: pre-wrap;
    }

    /* ===== Confidence Badges ===== */
    .confidence-high {
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(52, 211, 153, 0.45);
    }
    .confidence-medium {
        background: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
        border: 1px solid rgba(251, 191, 36, 0.42);
    }
    .confidence-low {
        background: rgba(148, 163, 184, 0.14);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.32);
    }

    /* ===== Structured Alert Cards ===== */
    .alert-card {
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin: 0.25rem 0 0.4rem 0;
    }
    .rbac-denied-card,
    .security-alert-card {
        background: #2A0E14 !important;
        background-color: #2A0E14 !important;
        border: 1px solid #EF4444 !important;
        border-left: 5px solid #EF4444 !important;
        color: #FEE2E2 !important;
        box-shadow: 0 8px 24px rgba(127, 29, 29, 0.35);
    }
    .rbac-denied-card *,
    .security-alert-card * {
        color: #FEE2E2 !important;
        background: transparent !important;
    }
    .pii-warning-banner {
        background: #271E08 !important;
        border: 1px solid #F59E0B !important;
        border-left: 4px solid #F59E0B !important;
        color: #FEF3C7 !important;
        border-radius: 10px;
        padding: 0.55rem 0.85rem;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.7rem;
    }
    .alert-title {
        font-size: 0.96rem;
        font-weight: 800;
        letter-spacing: 0.01em;
        margin-bottom: 0.3rem;
        color: #FFFFFF !important;
    }
    .alert-body {
        font-size: 0.91rem;
        line-height: 1.5;
        color: #FEE2E2 !important;
    }

    /* ===== Metadata Row & Citation Pills ===== */
    .meta-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.48rem;
        margin-top: 0.8rem;
        padding-top: 0.68rem;
        border-top: 1px solid rgba(148, 163, 184, 0.18);
    }
    .meta-label {
        font-size: 0.73rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 0.1rem;
    }
    .citation-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        background: rgba(59, 130, 246, 0.16);
        color: #93C5FD;
        border: 1px solid rgba(96, 165, 250, 0.42);
        border-radius: 999px;
        padding: 0.24rem 0.72rem;
        font-size: 0.77rem;
        font-weight: 600;
    }

    /* ===== Empty State & Quick-Click Test Chips ===== */
    .empty-hint {
        background: rgba(17, 24, 39, 0.6);
        border: 1px dashed rgba(99, 102, 241, 0.38);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        color: #CBD5E1;
        font-size: 0.92rem;
        margin: 0.6rem 0 1rem 0;
    }
    .chips-label {
        font-size: 0.76rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 0.85rem 0 0.4rem 0;
    }

    /* ===== Buttons & Chat Input Polish ===== */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        background: rgba(30, 41, 59, 0.75) !important;
        color: #E2E8F0 !important;
        transition: all 0.16s ease !important;
        font-size: 0.82rem !important;
        min-height: 2.65rem;
    }
    .stButton > button:hover {
        border-color: rgba(96, 165, 250, 0.75) !important;
        background: rgba(30, 58, 138, 0.45) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2563EB 0%, #4F46E5 100%) !important;
        border: 1px solid rgba(129, 140, 248, 0.55) !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #3B82F6 0%, #6366F1 100%) !important;
        box-shadow: 0 6px 18px rgba(79, 70, 229, 0.38);
    }
    /* ===== Bottom Chat Input (Zero White Strip) ===== */
    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"],
    .stChatFloatingInputContainer,
    [data-testid="stChatInput"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] > div {
        background: #0B0F19 !important;
        background-color: #0B0F19 !important;
    }
    [data-testid="stBottom"] {
        border-top: 1px solid #1E293B !important;
    }
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] > div > div {
        background-color: #111827 !important;
        border: none !important;
        border-radius: 12px !important;
    }
    [data-testid="stChatInputTextArea"],
    [data-testid="stChatInput"] textarea {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        caret-color: #60A5FA !important;
    }
    [data-testid="stChatInputTextArea"]::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #94A3B8 !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInputTextArea"]:focus,
    [data-testid="stChatInput"] textarea:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.35) !important;
    }
    [data-testid="stChatInputSubmitButton"],
    [data-testid="stChatInput"] button {
        background-color: transparent !important;
        color: #93C5FD !important;
        border: none !important;
    }
    [data-testid="stChatInputSubmitButton"]:hover,
    [data-testid="stChatInput"] button:hover {
        color: #FFFFFF !important;
    }
    
    /* Hide Streamlit Deploy button, 3-dots menu, and footer while keeping sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    [data-testid="stExpandSidebarButton"] {color: #F8FAFC !important; visibility: visible !important;}
   
</style>
"""


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None


def _extract_error_detail(response: requests.Response) -> str:
    """Safely extract a readable error message from a FastAPI error response."""
    try:
        body = response.json()
        if isinstance(body, dict) and "detail" in body:
            return str(body["detail"])
    except ValueError:
        pass
    return response.text.strip() or f"HTTP {response.status_code}"


def _render_header(user_role: str) -> None:
    """Render the dark glass hero header and 3 clean enterprise status pills."""
    if user_role == "Intern":
        role_badge = '<span class="badge badge-role-intern">🔒 Intern (Restricted)</span>'
    else:
        role_badge = '<span class="badge badge-role-manager">🔓 Manager (Full Access)</span>'

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-top">
                <div>
                    <div class="hero-title">🛡️ VaultIQ</div>
                    <div class="hero-subtitle">
                        Enterprise Policy &amp; Access-Control Copilot • Protected by DocShield Guardrails
                    </div>
                </div>
            </div>
            <div class="status-bar">
                {role_badge}
                <span class="badge badge-engine">📄 Verified Policy Citations</span>
                <span class="badge badge-security">🛡️ Enterprise Data Protection</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> str:
    """Render RBAC selector and document ingestion panel; return active role."""
    with st.sidebar:
        st.markdown("### 🔐 Access Control (RBAC)")
        user_role = st.radio(
            "Active User Role",
            options=["Intern", "Manager"],
            index=0,
            horizontal=True,
            help="Controls access to confidential salary, stipend, HR disciplinary, and legal content.",
        )

        if user_role == "Intern":
            st.markdown(
                '<div class="badge badge-role-intern sidebar-role-badge">'
                "🔒 Restricted Access (Intern)"
                "</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Allowed: general policies & IT runbooks. Blocked: salaries, stipends, "
                "bonuses, HR disciplinary actions, and legal penalties."
            )
        else:
            st.markdown(
                '<div class="badge badge-role-manager sidebar-role-badge">'
                "🔓 Full Enterprise Access (Manager)"
                "</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Authorized to query all indexed enterprise knowledge, including confidential "
                "compensation, HR, and legal records."
            )

        st.divider()

        st.markdown("### 📂 Knowledge Base Upload")
        uploaded_files = st.file_uploader(
            "Upload Enterprise Policy PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            help="PDFs are chunked, embedded in Qdrant, and indexed in BM25.",
        )

        if st.button("Index Enterprise Docs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file first.")
            else:
                multipart_files = [
                    ("files", (uploaded.name, uploaded.getvalue(), "application/pdf"))
                    for uploaded in uploaded_files
                ]
                with st.spinner("Processing and indexing PDF documents..."):
                    try:
                        resp = requests.post(
                            UPLOAD_ENDPOINT,
                            files=multipart_files,
                            timeout=180,
                        )
                    except requests.exceptions.ConnectionError:
                        st.error(
                            f"Cannot reach FastAPI backend at `{API_BASE_URL}`. "
                            "Start it with `uvicorn app.main:app --reload`."
                        )
                    except requests.exceptions.Timeout:
                        st.error("Upload timed out while indexing documents. Please try again.")
                    except requests.exceptions.RequestException as exc:
                        st.error(f"Upload request failed: {exc}")
                    else:
                        if resp.status_code == 200:
                            data = resp.json()
                            files_processed = data.get("files_processed", len(uploaded_files))
                            chunks_indexed = data.get("chunks_indexed", 0)
                            for uploaded in uploaded_files:
                                if uploaded.name not in st.session_state.indexed_files:
                                    st.session_state.indexed_files.append(uploaded.name)
                            st.toast(
                                f"Indexed {files_processed} file(s) ({chunks_indexed} chunks).",
                                icon="✅",
                            )
                            st.success(
                                f"Successfully indexed **{files_processed}** file(s) "
                                f"into **{chunks_indexed}** searchable chunks."
                            )
                        else:
                            st.error(f"Indexing failed: {_extract_error_detail(resp)}")

        if st.session_state.indexed_files:
            st.markdown("#### Indexed This Session")
            pills_html = "".join(
                f'<div class="indexed-file-pill">📄 {html.escape(filename)}</div>'
                for filename in st.session_state.indexed_files
            )
            st.markdown(pills_html, unsafe_allow_html=True)

        st.divider()
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_query = None
            st.rerun()

    return user_role


def _render_assistant_payload(payload: dict[str, Any]) -> None:
    """Render a CopilotResponse payload inside the active assistant glass card."""
    access_granted = bool(payload.get("access_granted", True))
    answer = str(payload.get("answer", ""))
    confidence = str(payload.get("confidence", "Low"))
    pii_detected = bool(payload.get("pii_detected", False))
    citations = payload.get("citations") or []

    if pii_detected:
        st.markdown(
            '<div class="pii-warning-banner">'
            "⚠️ PII Redacted — Sensitive information was automatically masked before processing"
            "</div>",
            unsafe_allow_html=True,
        )

    if not access_granted:
        safe_answer = html.escape(answer)
        st.markdown(
            f"""
            <div class="alert-card rbac-denied-card">
                <div class="alert-title">🔒 RBAC ACCESS DENIED</div>
                <div class="alert-body">{safe_answer}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(answer)

    conf_key = confidence.lower() if confidence.lower() in {"high", "medium", "low"} else "low"
    safe_conf = html.escape(confidence)

    citation_pills = ""
    for cite in citations:
        if isinstance(cite, dict):
            source_file = html.escape(str(cite.get("source_file", "unknown")))
            page_number = html.escape(str(cite.get("page_number", 1)))
            citation_pills += (
                f'<span class="citation-pill">[📄 {source_file} | Page {page_number}]</span>'
            )

    sources_html = (
        f'<span class="meta-label">Sources</span>{citation_pills}'
        if citation_pills
        else '<span class="meta-label">Sources: None</span>'
    )

    st.markdown(
        f"""
        <div class="meta-row">
            <span class="badge confidence-{conf_key}">Confidence: {safe_conf}</span>
            {sources_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_body(message: dict[str, Any]) -> None:
    """Render marker, sender label, and body content for an assistant message."""
    st.markdown(
        '<div class="msg-marker-bot"></div>'
        '<div class="msg-sender-bot">Enterprise AI Copilot</div>',
        unsafe_allow_html=True,
    )

    msg_type = message.get("type", "response")
    if msg_type == "security_alert":
        safe_detail = html.escape(str(message.get("detail", "Prompt Injection Attempt Detected")))
        st.markdown(
            f"""
            <div class="alert-card security-alert-card">
                <div class="alert-title">🛡️ SECURITY ALERT: Blocked by AI Guardrails</div>
                <div class="alert-body">{safe_detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif msg_type == "error":
        st.error(str(message.get("detail", "An unexpected error occurred.")))
    else:
        _render_assistant_payload(message["payload"])


def _render_message(message: dict[str, Any]) -> None:
    """Render a single chat history message with distinct avatar and card styling."""
    if message["role"] == "user":
        sender_role = html.escape(str(message.get("user_role", "Intern")))
        safe_content = html.escape(str(message.get("content", "")))
        with st.chat_message("user", avatar="🧑‍💼"):
            st.markdown(
                f"""
                <div class="msg-marker-user"></div>
                <div class="msg-sender-user">You ({sender_role})</div>
                <div class="user-bubble-text">{safe_content}</div>
                """,
                unsafe_allow_html=True,
            )
    else:
        with st.chat_message("assistant", avatar="🤖"):
            _render_assistant_body(message)


def _render_quick_chips() -> None:
    """Render 4 one-click suggested question buttons above the chat input."""
    st.markdown('<div class="chips-label">Suggested Questions</div>', unsafe_allow_html=True)
    cols = st.columns(4, gap="small")
    for idx, (col, (label, sample_query)) in enumerate(zip(cols, QUICK_PROMPTS)):
        with col:
            if st.button(label, key=f"chip_{idx}", use_container_width=True):
                st.session_state.pending_query = sample_query
                st.rerun()


def _call_chat_backend(prompt: str, user_role: str) -> dict[str, Any]:
    """Send a chat query to FastAPI and return a structured assistant message dict."""
    try:
        resp = requests.post(
            CHAT_ENDPOINT,
            json={"query": prompt, "user_role": user_role},
            timeout=90,
        )
    except requests.exceptions.ConnectionError:
        return {
            "role": "assistant",
            "type": "error",
            "detail": (
                f"Cannot reach FastAPI backend at {API_BASE_URL}. "
                "Start it with: uvicorn app.main:app --reload"
            ),
        }
    except requests.exceptions.Timeout:
        return {
            "role": "assistant",
            "type": "error",
            "detail": "The request timed out while waiting for the Copilot response.",
        }
    except requests.exceptions.RequestException as exc:
        return {
            "role": "assistant",
            "type": "error",
            "detail": f"Request failed: {exc}",
        }

    if resp.status_code == 200:
        return {
            "role": "assistant",
            "type": "response",
            "payload": resp.json(),
        }
    if resp.status_code == 400:
        return {
            "role": "assistant",
            "type": "security_alert",
            "detail": _extract_error_detail(resp),
        }
    return {
        "role": "assistant",
        "type": "error",
        "detail": f"Server error ({resp.status_code}): {_extract_error_detail(resp)}",
    }


def main() -> None:
    """Run the Streamlit application."""
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    user_role = _render_sidebar()
    _render_header(user_role)

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="empty-hint">
                <strong>Welcome to the Enterprise Knowledge &amp; Policy Copilot.</strong><br/>
                Upload &amp; index your PDFs in the sidebar, select your RBAC role
                (<code>Intern</code> or <code>Manager</code>), and try one of the suggested
                questions below or type your own question.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        _render_message(message)

    # Execute a queued quick-test chip prompt inline so it appears above the chips.
    queued_prompt = st.session_state.pending_query
    if queued_prompt:
        st.session_state.pending_query = None
        _process_prompt(queued_prompt, user_role)

    _render_quick_chips()
    typed_prompt = st.chat_input(
        "Ask a question about company policies, HR rules, or IT runbooks..."
    )
    if typed_prompt:
        _process_prompt(typed_prompt, user_role)
        st.rerun()


def _process_prompt(active_prompt: str, user_role: str) -> None:
    """Append user prompt, call the backend, render assistant reply, and save it."""
    user_message = {
        "role": "user",
        "user_role": user_role,
        "content": active_prompt,
    }
    st.session_state.messages.append(user_message)
    _render_message(user_message)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Running guardrails, hybrid search, and generating grounded answer..."):
            assistant_message = _call_chat_backend(active_prompt, user_role)
        _render_assistant_body(assistant_message)

    st.session_state.messages.append(assistant_message)


if __name__ == "__main__":
    main()
