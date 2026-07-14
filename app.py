"""Streamlit application entrypoint for the BVRITH College FAQ Chatbot.

Premium SaaS-dark dashboard. Uses native Streamlit components.
CSS is injected exactly once. No raw HTML rendered in the UI.
"""

import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.chatbot import answer_question
from src.config import config
from src.retriever import get_chunk_count
from src.logger import logger
from src.observability import (
    SessionMetrics, get_alert_history, read_logs,
    compute_health, get_active_prompt_version,
)
from src.governance.governance_engine import (
    GovernanceEvaluator, get_governance_history, get_governance_summary,
)
from src.governance.dataset_builder import build_red_team_dataset, get_red_team_summary
from src.governance.report_generator import generate_governance_report

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="BVRITH College FAQ Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Premium dark theme CSS — injected ONCE
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
    /* ===== BACKGROUNDS ===== */
    .stApp, .main > div, #root > div:first-child { background: #0F172A !important; }
    .stApp header { background: #0F172A !important; }
    section[data-testid="stSidebar"] { background: #0F172A !important; }
    section[data-testid="stSidebar"] .stMarkdown p { color: #94A3B8; }

    /* ===== CARDS (consistent design language) ===== */
    ._card, ._img-card, ._welcome, ._hero-card {
        background: #1E293B;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        transition: all 0.25s ease;
    }
    ._card:hover, ._img-card:hover {
        border-color: rgba(79,125,255,0.35);
        box-shadow: 0 6px 24px rgba(0,0,0,0.3);
        transform: translateY(-2px);
    }
    ._card { padding: 1.25rem; margin-bottom: 1.6rem; }
    ._card-label {
        font-size: 0.75rem; color: #94A3B8;
        text-transform: uppercase; letter-spacing: 0.1em;
        margin-bottom: 0.6rem; font-weight: 700;
    }
    ._card-val {
        font-size: 1rem; color: #F8FAFC; font-weight: 600; margin: 0;
    }
    ._card-val.green { color: #22C55E; }
    ._card-val.red { color: #EF4444; }
    ._card-val.small { font-size: 0.875rem; color: #E2E8F0; font-weight: 400; line-height: 1.7; }

    /* ===== METRICS (larger, bolder) ===== */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 800 !important;
        color: #F8FAFC !important;
        letter-spacing: -0.02em !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.8rem !important;
        color: #94A3B8 !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetricDelta"] svg { display: none; }

    /* Metric inside _card (sidebar) — bigger values */
    ._metric-card [data-testid="stMetricValue"] {
        font-size: 2rem !important;
    }
    ._metric-card {
        padding: 0.5rem 0;
    }

    /* ===== CHAT MESSAGES ===== */
    [data-testid="stChatMessage"] {
        padding: 1rem 0 !important;
        background: transparent !important;
    }
    [data-testid="stChatMessage"] + [data-testid="stChatMessage"] {
        margin-top: 0.75rem;
    }
    [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li,
[data-testid="stChatMessageContent"] ol,
[data-testid="stChatMessageContent"] ul,
[data-testid="stChatMessageContent"] span,
[data-testid="stChatMessageContent"] div {
    margin: 0 0 0.5rem 0 !important;
    line-height: 1.85;
    font-size: 1.0625rem;
    color: #F8FAFC !important;
}

[data-testid="stChatMessageContent"] strong,
[data-testid="stChatMessageContent"] b,
[data-testid="stChatMessageContent"] h1,
[data-testid="stChatMessageContent"] h2,
[data-testid="stChatMessageContent"] h3 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

[data-testid="stChatMessageContent"] ol {
    padding-left: 1.5rem !important;
}

[data-testid="stChatMessageContent"] li {
    margin-bottom: 0.4rem;
}

[data-testid="stChatMessageContent"] p:last-child {
    margin-bottom: 0 !important;
}
    [data-testid="stChatMessageAvatar"] {
        font-size: 1.5rem !important;
    }

    /* ===== USER BUBBLE ===== */
    .stChatMessage.st-emotion-cache-1c7y2kd .stChatMessageContent {
        background: linear-gradient(135deg, #4F7DFF, #3B6FE0) !important;
        color: white !important;
        border-radius: 20px 20px 6px 20px !important;
        padding: 0.85rem 1.15rem !important;
        max-width: 78% !important;
        margin-left: auto !important;
        box-shadow: 0 3px 12px rgba(79,125,255,0.3) !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
    }

    /* ===== CHAT INPUT ===== */
    div[data-testid="stChatInput"] input {
        background: #1E293B !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 18px !important;
        color: #F8FAFC !important;
        padding: 0.9rem 1.3rem !important;
        font-size: 1rem !important;
        transition: border-color 0.2s, box-shadow 0.2s;
    }
    div[data-testid="stChatInput"] input:focus {
        border-color: #4F7DFF !important;
        box-shadow: 0 0 0 3px rgba(79,125,255,0.15) !important;
    }
    div[data-testid="stChatInput"] input::placeholder {
        color: #64748B !important;
        font-size: 0.95rem;
    }
    .stChatFloatingInputContainer {
        background: linear-gradient(0deg, #0F172A 60%, transparent) !important;
        padding: 1rem 0 !important;
    }

    /* ===== STATUS / ALERTS ===== */
    .stAlert {
        background: #1E293B !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 16px !important;
    }
    .stAlert p { color: #E2E8F0 !important; font-size: 0.9rem !important; }
    .stAlert[data-baseweb="notification"] {
        background: rgba(239,68,68,0.1) !important;
        border-color: rgba(239,68,68,0.3) !important;
    }
    div[data-testid="stStatusWidget"] div { border-color: #4F7DFF !important; }

    /* ===== INFO BOX ===== */
    div[data-testid="stInfo"] {
        background: rgba(79,125,255,0.08) !important;
        border: 1px solid rgba(79,125,255,0.2) !important;
        border-radius: 16px !important;
    }
    div[data-testid="stInfo"] p { color: #60A5FA !important; font-size: 0.9rem !important; }

    /* ===== BUTTONS ===== */
    .stButton button {
        border-radius: 14px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        transition: all 0.2s ease !important;
        padding: 0.45rem 0.9rem !important;
    }
    .stButton button[kind="secondary"] {
        background: transparent !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        color: #CBD5E1 !important;
    }
    .stButton button[kind="secondary"]:hover {
        border-color: #4F7DFF !important;
        color: #E2E8F0 !important;
        box-shadow: 0 2px 12px rgba(79,125,255,0.15) !important;
    }
    .stButton button[kind="primary"] {
        background: #4F7DFF !important;
        color: #F8FAFC !important;
    }
    .stButton button[kind="primary"]:hover {
        box-shadow: 0 4px 16px rgba(79,125,255,0.3) !important;
        transform: translateY(-1px);
    }

    /* ===== SELECTBOX / SLIDER ===== */
    div[data-testid="stSelectbox"] label { color: #94A3B8 !important; font-size: 0.85rem !important; }
    div[data-testid="stSelectbox"] > div {
        background: #1E293B !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 14px !important;
        color: #F8FAFC !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stSlider"] label { color: #94A3B8 !important; font-size: 0.85rem !important; }
    .stSlider div[data-testid="stThumb"] { background: #4F7DFF !important; }
    .stSlider div[data-testid="stTrack"] { background: rgba(79,125,255,0.25) !important; }

    /* ===== EXPANDER ===== */
    .streamlit-expanderHeader {
        background: #1E293B !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 14px !important;
        color: #E2E8F0 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        padding: 0.7rem 1.1rem !important;
        transition: border-color 0.2s;
    }
    .streamlit-expanderHeader:hover {
        border-color: rgba(79,125,255,0.35) !important;
    }
    .streamlit-expanderContent {
        background: #1E293B;
        border: 1px solid rgba(255,255,255,0.08);
        border-top: none;
        border-radius: 0 0 14px 14px;
        padding: 1rem 1.15rem !important;
    }

    /* ===== TOPIC TAGS (larger) ===== */
    ._topic-tag {
        display: inline-block;
        background: rgba(79,125,255,0.1);
        color: #60A5FA;
        font-size: 0.95rem;
        padding: 0.5rem 1.15rem;
        border-radius: 9999px;
        font-weight: 600;
        margin: 0.3rem;
        border: 1px solid rgba(79,125,255,0.15);
        transition: all 0.2s;
    }
    ._topic-tag:hover {
        background: rgba(79,125,255,0.18);
        border-color: rgba(79,125,255,0.3);
    }

    /* ===== DIVIDER ===== */
    hr { border-color: rgba(255,255,255,0.06) !important; margin: 1.25rem 0 !important; }

    /* ===== WELCOME CARD (larger) ===== */
    ._welcome {
        text-align: center;
        padding: 3.5rem 3rem;
        max-width: 680px;
        margin: 2.5rem auto;
        border-radius: 24px;
        box-shadow: 0 6px 32px rgba(0,0,0,0.25);
    }

    /* ===== HEADER CARD ===== */
    ._hero-card {
        background: linear-gradient(135deg, #1E293B 0%, #1E293B 60%, rgba(79,125,255,0.05) 100%);
        border-radius: 24px;
        padding: 1.8rem 2.2rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 6px 32px rgba(0,0,0,0.2);
    }
    ._hero-card::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 500px;
        height: 500px;
        background: radial-gradient(circle, rgba(79,125,255,0.06) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    ._hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.3;
        letter-spacing: -0.02em;
    }
    ._hero-sub {
        font-size: 1.25rem;
        color: #E2E8F0;
        margin: 0.3rem 0 0 0;
        font-weight: 600;
    }
    ._hero-desc {
        font-size: 1rem;
        color: #CBD5E1;
        margin: 0.5rem 0 0 0;
        max-width: 500px;
        line-height: 1.8;
    }

    /* ===== ONLINE BADGE ===== */
    ._badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(34,197,94,0.1);
        border: 1px solid rgba(34,197,94,0.2);
        border-radius: 9999px;
        padding: 0.45rem 1.1rem;
        font-size: 0.85rem;
        font-weight: 700;
        color: #22C55E;
        backdrop-filter: blur(4px);
    }

    /* ===== RESPONSE TIME ===== */
    ._latency {
        font-size: 0.85rem;
        color: #22C55E;
        margin-top: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.3rem;
        font-weight: 600;
    }

    /* ===== REFUSAL BADGE ===== */
    ._refusal {
        display: inline-block;
        background: rgba(245,158,11,0.1);
        color: #F59E0B;
        padding: 0.3rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(245,158,11,0.2);
    }

    /* ===== SOURCE ITEM ===== */
    ._source-item {
        background: #0F172A;
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.7rem;
        transition: border-color 0.2s;
    }
    ._source-item:hover {
        border-color: rgba(79,125,255,0.25);
    }
    ._source-item .section-name {
        font-weight: 600; font-size: 0.85rem; color: #4F7DFF;
    }
    ._source-item .score-badge {
        font-size: 0.7rem; color: #94A3B8;
        background: rgba(255,255,255,0.04);
        padding: 0.15rem 0.5rem; border-radius: 9999px;
    }
    ._source-item .preview {
        margin: 0; font-size: 0.9375rem; color: #CBD5E1; line-height: 1.7;
    }

    /* ===== IMAGE INFO CARD ===== */
    ._img-card {
        padding: 1.5rem;
        height: 100%;
    }
    ._img-card .img-name {
        font-size: 1.4rem; font-weight: 700; color: #F8FAFC;
    }
    ._img-card .img-role {
        font-size: 0.9rem; color: #4F7DFF; font-weight: 600;
        margin: 0.3rem 0 0.6rem 0;
    }
    ._img-card .img-desc {
        font-size: 0.9rem; color: #E2E8F0; line-height: 1.7;
        margin-bottom: 0.75rem;
    }
    ._img-card .img-source {
        background: rgba(79,125,255,0.08);
        border-radius: 10px; padding: 0.5rem 0.85rem;
        font-size: 0.8rem; color: #60A5FA;
        border: 1px solid rgba(79,125,255,0.15);
    }

    /* ===== METADATA TEXT ===== */
    ._meta {
        font-size: 0.875rem; color: #94A3B8;
    }

    /* ===== SCROLLBAR ===== */
    * { scrollbar-width: thin; scrollbar-color: #1E293B transparent; }

    /* ===== SIDEBAR SECTION SPACING ===== */
    section[data-testid="stSidebar"] > div:first-child > div:first-child > div {
        gap: 0.25rem;
    }
    section[data-testid="stSidebar"] ._card + ._card {
        margin-top: 1.4rem;
    }
    section[data-testid="stSidebar"] hr {
        margin: 1.2rem 0 !important;
    }

    /* ===== DASHBOARD INTERNAL SPACING ===== */
    ._dash-section {
        margin-bottom: 2rem;
    }
    ._dash-section-title {
        font-size: 1.3rem; font-weight: 700; color: #F8FAFC; margin-bottom: 1.25rem;
    }

    /* ===== TABLE READABILITY ===== */
    [data-testid="stDataEditor"] {
        font-size: 0.9rem;
    }
    [data-testid="stDataEditor"] td, [data-testid="stDataEditor"] th {
        color: #E2E8F0 !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_data
def load_media_metadata() -> list:
    mpath = Path("data/media_metadata.json")
    if not mpath.exists():
        return []
    with open(mpath, "r", encoding="utf-8") as f:
        return json.load(f)


def find_image(query: str, metadata: list) -> Optional[dict]:
    """Find matching image with priority: Vice Chairman > Chairman > Principal > Library > Main Building."""
    q = query.lower()
    # Priority keywords in descending order
    priority = [
        "vice chairman",
        "chairman",
        "principal",
        "library",
        "main building",
    ]
    for pk in priority:
        if pk in q:
            for item in metadata:
                for kw in item.get("keywords", []):
                    if kw.lower() == pk:
                        return item
    # Fallback: check any keyword match
    for item in metadata:
        for kw in item.get("keywords", []):
            if kw.lower() in q:
                return item
    return None


def get_image_b64(filepath: str) -> str:
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode()


IMAGE_INFO = {
    "Chairman": {
        "name": "Sri K.V. Vishnu Raju",
        "role": "Chairman",
        "desc": "Visionary leader guiding BVRIT Hyderabad towards excellence in technical education for women.",
    },
    "Vice Chairman": {
        "name": "Sri Ravichandran Rajagopal",
        "role": "Vice Chairman",
        "desc": "Dedicated to fostering innovation and academic growth at BVRIT Hyderabad.",
    },
    "Principal": {
        "name": "Dr. K.V.N. Sunitha",
        "role": "Principal",
        "desc": "Leading academic excellence and holistic development at BVRIT Hyderabad.",
    },
    "Main Building": {
        "name": "BVRITH Main Campus",
        "role": "Campus",
        "desc": "State-of-the-art campus with modern infrastructure and lush greenery.",
    },
    "Library": {
        "name": "BVRITH Library",
        "role": "Library & Learning Resource Center",
        "desc": "Well-stocked library with thousands of books, journals, and digital resources.",
    },
}

SUGGESTED_QS = [
    "What courses are offered?",
    "Who is the chairman?",
    "Tell me about placements.",
    "Show me the library.",
    "What scholarships are available?",
    "Show me the vice chairman",
]

TOPICS = ["Admissions", "Departments", "Placements", "Fees", "Facilities", "Scholarships", "Leadership", "Campus"]

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_page" not in st.session_state:
    st.session_state.current_page = "Chat Assistant"
if "session_start" not in st.session_state:
    st.session_state.session_start = time.strftime("%b %d, %Y - %I:%M %p")
if "session_metrics" not in st.session_state:
    st.session_state.session_metrics = SessionMetrics()
if "governance_evaluator" not in st.session_state:
    st.session_state.governance_evaluator = GovernanceEvaluator(enabled=config.GOVERNANCE_ENABLED)
if "governance_results" not in st.session_state:
    st.session_state.governance_results = []
if "governance_report" not in st.session_state:
    st.session_state.governance_report = None

# ---------------------------------------------------------------------------
# Sidebar data
# ---------------------------------------------------------------------------

media_metadata = load_media_metadata()
kb_path = Path(config.KNOWLEDGE_BASE_PATH)
chunk_count = get_chunk_count()

# ===========================================================================
# LEFT SIDEBAR
# ===========================================================================

with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:0.3rem;'>"
        "<span style='font-size:1.8rem;'>🎓</span>"
        "<div><div style='font-weight:700;font-size:1.1rem;color:#F8FAFC;'>BVRITH Assistant</div>"
        "<div style='font-size:0.7rem;color:#94A3B8;'>RAG Chatbot</div></div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    # Card: Knowledge Base
    st.markdown("<div class='_card'>", unsafe_allow_html=True)
    st.markdown("<div class='_card-label'>📚 Knowledge Base</div>", unsafe_allow_html=True)
    if kb_path.exists():
        st.markdown("<div class='_card-val green'>✅ Loaded</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-val small'>{kb_path.name}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='_card-val red'>❌ Not Loaded</div>", unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)
    mc1.metric("Chunks", chunk_count)
    mc2.metric("Images", len(media_metadata))
    if kb_path.exists():
        up = time.strftime("%b %d, %Y", time.localtime(kb_path.stat().st_mtime))
        st.markdown(f"<div class='_card-val small' style='margin-top:0.5rem;'>Last updated: {up}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Card: Model Info
    st.markdown("<div class='_card'>", unsafe_allow_html=True)
    st.markdown("<div class='_card-label'>🤖 Model Information</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='_card-val small'><b>LLM</b><br>{config.GENERATION_MODEL}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='_card-val small' style='margin-top:0.5rem;'><b>Embeddings</b><br>{config.EMBEDDING_MODEL}</div>", unsafe_allow_html=True)
    st.markdown("<div class='_card-val small' style='margin-top:0.5rem;'><b>Retriever</b><br>ChromaDB (top-k)</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Card: Retrieval Settings
    st.markdown("<div class='_card'>", unsafe_allow_html=True)
    st.markdown("<div class='_card-label'>🔍 Retrieval Settings</div>", unsafe_allow_html=True)
    top_k = st.slider("Top-K", 3, 10, config.TOP_K_DEFAULT, 1, label_visibility="collapsed")
    sec_opts = [
        "All sections", "About BVRITH", "Departments", "Admissions",
        "Fee Structure", "Placements", "Campus & Facilities", "Faculty", "Contact",
    ]
    section_filter = st.selectbox("Section", sec_opts, index=0, label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)

    # # Clear Chat
    # if st.button("🗑  Clear Chat", width="stretch", type="secondary"):
    #     st.session_state.messages = []
    #     st.session_state.chat_history = []
    #     st.rerun()

    # Footer
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center;padding:0.2rem 0;'>"
        "<p style='font-size:0.7rem;color:#64748B;margin:0;font-style:italic;'>"
        "👩‍🎓 Empowering Women Through Technology</p></div>",
        unsafe_allow_html=True,
    )

# ===========================================================================
# Load evaluation report
# ===========================================================================

@st.cache_data(ttl=60)
def load_evaluation_report() -> Optional[dict]:
    rpath = Path("evaluation_report.json")
    if not rpath.exists():
        return None
    with open(rpath, "r", encoding="utf-8") as f:
        return json.load(f)


def render_dashboard():
    """Render the Evaluation Dashboard (Phase 10)."""
    report = load_evaluation_report()

    if report is None:
        st.markdown(
            "<div class='_card' style='text-align:center;padding:3rem 2rem;'>"
            "<div style='font-size:3rem;margin-bottom:0.5rem;'>📊</div>"
            "<div style='font-size:1.3rem;font-weight:700;color:#F8FAFC;margin-bottom:0.5rem;'>No Evaluation Report Found</div>"
            "<div style='font-size:0.95rem;color:#E2E8F0;line-height:1.6;margin-bottom:1rem;'>"
            "Run the evaluation suite before opening the dashboard.</div>"
            "<code style='background:#1E293B;padding:0.5rem 1rem;border-radius:10px;color:#60A5FA;font-size:0.9rem;'>"
            "python -m eval.evaluate</code>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # ---- Top Summary KPI Cards ----
    total = report.get("total_questions", 0)
    passed = report.get("passed", 0)
    failed = report.get("failed", 0)
    pass_rate = report.get("pass_rate", 0.0)
    overall_score = report.get("overall_score", 0.0)

    results = report.get("results", [])
    latencies = [r.get("latency_seconds", 0) for r in results if r.get("latency_seconds")]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    kp1, kp2, kp3, kp4 = st.columns(4)
    with kp1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>🎯 Overall Score</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#4F7DFF;'>{overall_score}%</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with kp2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>✅ Pass Rate</div>", unsafe_allow_html=True)
        color = "#22C55E" if pass_rate >= 70 else "#F59E0B" if pass_rate >= 40 else "#EF4444"
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:{color};'>{pass_rate}%</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with kp3:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>📋 Tests Passed</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{passed} / {total}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with kp4:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>⏱ Avg Response Time</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#22C55E;'>{avg_latency}s</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Heuristic Metrics ----
    st.markdown("<div class='_dash-section-title'>📊 Evaluation Metrics</div>", unsafe_allow_html=True)
    metrics = report.get("metrics", {})
    metric_names = {
        "accuracy": "Accuracy",
        "faithfulness": "Faithfulness",
        "answer_relevance": "Answer Relevance",
        "context_precision": "Context Precision",
        "context_recall": "Context Recall",
        "groundedness": "Groundedness",
    }
    mc1, mc2 = st.columns(2)
    cols = [mc1, mc2]
    for i, (key, label) in enumerate(metric_names.items()):
        val = metrics.get(key, 0.0)
        with cols[i % 2]:
            pct = val * 100
            bar_color = "#22C55E" if pct >= 70 else "#F59E0B" if pct >= 40 else "#EF4444"
            st.markdown(
                f"<div style='margin-bottom:1rem;'>"
                f"<div style='display:flex;justify-content:space-between;font-size:0.9rem;color:#E2E8F0;margin-bottom:0.3rem;'>"
                f"<span>{label}</span><span style='font-weight:700;color:{bar_color};'>{val:.2f}</span></div>"
                f"<div style='background:#1E293B;border-radius:9999px;height:10px;overflow:hidden;'>"
                f"<div style='background:{bar_color};width:{pct}%;height:100%;border-radius:9999px;transition:width 0.5s;'></div></div></div>",
                unsafe_allow_html=True,
            )

    # ---- RAGAS Metrics ----
    ragas = report.get("ragas_metrics", None)
    if ragas:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='_dash-section-title'>🤖 LLM Judge Evaluation (RAGAS-style)</div>", unsafe_allow_html=True)
        ragas_labels = {
            "faithfulness": "Faithfulness",
            "answer_relevancy": "Answer Relevancy",
            "context_precision": "Context Precision",
            "context_recall": "Context Recall",
        }
        rc1, rc2 = st.columns(2)
        rcols = [rc1, rc2]
        for i, (key, label) in enumerate(ragas_labels.items()):
            val = ragas.get(key, 0.0)
            with rcols[i % 2]:
                pct = val * 100
                bar_color = "#22C55E" if pct >= 70 else "#F59E0B" if pct >= 40 else "#EF4444"
                st.markdown(
                    f"<div style='margin-bottom:1rem;'>"
                    f"<div style='display:flex;justify-content:space-between;font-size:0.9rem;color:#E2E8F0;margin-bottom:0.3rem;'>"
                    f"<span>{label}</span><span style='font-weight:700;color:{bar_color};'>{val:.2f}</span></div>"
                    f"<div style='background:#1E293B;border-radius:9999px;height:10px;overflow:hidden;'>"
                    f"<div style='background:{bar_color};width:{pct}%;height:100%;border-radius:9999px;transition:width 0.5s;'></div></div></div>",
                    unsafe_allow_html=True,
                )

    # ---- Category Breakdown ----
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='_dash-section-title'>📂 Category Breakdown</div>", unsafe_allow_html=True)
    categories = report.get("category_breakdown", {})
    cat_data = []
    for cat_name, cat_info in categories.items():
        cat_data.append({
            "Category": cat_name,
            "Passed": cat_info.get("passed", 0),
            "Failed": cat_info.get("total", 0) - cat_info.get("passed", 0),
            "Total": cat_info.get("total", 0),
            "Success %": cat_info.get("pass_rate", 0.0),
        })
    if cat_data:
        cat_cols = st.columns(min(len(cat_data), 4))
        for i, cd in enumerate(cat_data):
            with cat_cols[i % 4]:
                pct = cd["Success %"]
                color = "#22C55E" if pct >= 70 else "#F59E0B" if pct >= 40 else "#EF4444"
                st.markdown(
                    f"<div class='_card' style='text-align:center;'>"
                    f"<div style='font-size:0.75rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.1em;font-weight:700;margin-bottom:0.3rem;'>{cd['Category']}</div>"
                    f"<div style='font-size:1.6rem;font-weight:800;color:{color};'>{pct}%</div>"
                    f"<div style='font-size:0.85rem;color:#CBD5E1;'>{cd['Passed']}/{cd['Total']} passed</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ---- Charts ----
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='_dash-section-title'>📈 Visualizations</div>", unsafe_allow_html=True)

    chart_col1, chart_col2, chart_col3 = st.columns(3)

    with chart_col1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Category Success Rate</div>", unsafe_allow_html=True)
        cat_rates = [c["Success %"] for c in cat_data]
        st.bar_chart({"Success Rate": cat_rates}, height=200)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_col2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Metric Comparison</div>", unsafe_allow_html=True)
        mvals = [metrics.get(k, 0.0) * 100 for k in metric_names]
        st.bar_chart({"Score %": mvals}, height=200)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_col3:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Pass vs Fail</div>", unsafe_allow_html=True)
        st.bar_chart({"Count": [passed, failed]}, height=200)
        st.markdown("</div>", unsafe_allow_html=True)

    # ---- Per-Question Results Table ----
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='_dash-section-title'>🔍 Per-Question Results</div>", unsafe_allow_html=True)

    search_q = st.text_input("Search questions...", placeholder="Type to filter...", label_visibility="collapsed")

    table_data = []
    for r in results:
        qid = r.get("id", "")
        cat = r.get("category", "")
        qtext = r.get("question", "")
        status = "PASS" if r.get("passed") else "FAIL"
        acc = r.get("metrics", {}).get("accuracy", 0.0)
        faith = r.get("metrics", {}).get("faithfulness", 0.0)
        lat = r.get("latency_seconds", 0.0)
        if search_q:
            if search_q.lower() not in qid.lower() and search_q.lower() not in qtext.lower() and search_q.lower() not in cat.lower():
                continue
        table_data.append({
            "ID": qid,
            "Category": cat,
            "Question": qtext[:80] + ("..." if len(qtext) > 80 else ""),
            "Status": status,
            "Accuracy": f"{acc:.2f}",
            "Faithfulness": f"{faith:.2f}",
            "Latency": f"{lat:.2f}s",
        })

    if table_data:
        st.data_editor(
            table_data,
            width="stretch",
            hide_index=True,
            column_config={
                "Status": st.column_config.TextColumn("Status", width="small",
                    help="PASS or FAIL"),
                "Accuracy": st.column_config.TextColumn("Accuracy", width="small"),
                "Faithfulness": st.column_config.TextColumn("Faithfulness", width="small"),
                "Latency": st.column_config.TextColumn("Latency", width="small"),
            },
            disabled=True,
        )

    # ---- Failed Tests ----
    failed_results = [r for r in results if not r.get("passed")]
    if failed_results:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:1.3rem;font-weight:700;color:#EF4444;margin-bottom:1rem;'>❌ Failed Tests ({})</div>".format(len(failed_results)), unsafe_allow_html=True)
        for fr in failed_results:
            with st.expander(f"#{fr.get('id', '?')} — {fr.get('question', '')[:80]}", expanded=False):
                st.markdown(f"<div class='_card'>", unsafe_allow_html=True)
                st.markdown(f"<div class='_card-label'>Expected Keywords</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:0.875rem;color:#E2E8F0;'>{', '.join(fr.get('expected_keywords', []))}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='_card-label' style='margin-top:0.8rem;'>Actual Answer</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:0.875rem;color:#E2E8F0;'>{fr.get('answer', 'N/A')[:500]}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='_card-label' style='margin-top:0.8rem;'>Failure Reason</div>", unsafe_allow_html=True)
                acc = fr.get("metrics", {}).get("accuracy", 0.0)
                gnd = fr.get("metrics", {}).get("groundedness", 0.0)
                reason = f"Low accuracy ({acc:.2f})" if acc < 0.3 else f"Insufficient grounding ({gnd:.2f})"
                st.markdown(f"<div style='font-size:0.875rem;color:#EF4444;'>{reason}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    # ---- Report Details ----
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='_dash-section-title'>📋 Report Details</div>", unsafe_allow_html=True)
    det1, det2, det3 = st.columns(3)
    with det1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label'>Timestamp</div><div style='font-size:0.875rem;color:#E2E8F0;'>{report.get('timestamp', 'N/A')}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.6rem;'>Evaluation</div><div style='font-size:0.875rem;color:#E2E8F0;'>{report.get('evaluation_name', 'N/A')}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with det2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label'>Total Questions</div><div style='font-size:0.875rem;color:#E2E8F0;'>{total}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.6rem;'>Knowledge Base</div><div style='font-size:0.875rem;color:#E2E8F0;'>BVRITH_Knowledge_Base.docx</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with det3:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label'>LLM Model</div><div style='font-size:0.875rem;color:#E2E8F0;'>{config.GENERATION_MODEL}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.6rem;'>Embedding Model</div><div style='font-size:0.875rem;color:#E2E8F0;'>{config.EMBEDDING_MODEL}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.6rem;'>Retriever Top-K</div><div style='font-size:0.875rem;color:#E2E8F0;'>{config.TOP_K_DEFAULT}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_observability_dashboard():
    """Render the Observability Dashboard tab."""
    sm = st.session_state.session_metrics
    summary = sm.get_summary()
    health = compute_health(summary)
    alerts = get_alert_history()
    recent_logs = read_logs(last_n=50)

    # ---- System Health ----
    status = health["status"]
    status_color = {"healthy": "#22C55E", "warning": "#F59E0B", "error": "#EF4444", "idle": "#94A3B8"}.get(status, "#94A3B8")
    status_label = {"healthy": "Healthy", "warning": "Warning", "error": "Error", "idle": "Idle"}.get(status, "Unknown")

    st.markdown(
        "<div class='_hero-card'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;position:relative;z-index:1;'>"
        "<div>"
        "<div class='_hero-title'>🔍 Observability Dashboard</div>"
        "<div class='_hero-sub'>Real-time system monitoring & metrics</div>"
        "</div>"
        f"<div><div class='_badge' style='background:rgba({','.join(str(int(status_color[i:i+2], 16)) for i in (1,3,5))},0.1);border-color:rgba({','.join(str(int(status_color[i:i+2], 16)) for i in (1,3,5))},0.3);color:{status_color};'>● {status_label}</div></div>"
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- KPI Cards ----
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Total Queries</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#4F7DFF;'>{summary['total_queries']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k2:
        avg_lat = round(summary['avg_latency_ms'] / 1000, 2)
        color = "#22C55E" if avg_lat < 3 else "#F59E0B" if avg_lat < 5 else "#EF4444"
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Avg Latency</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:{color};'>{avg_lat}s</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k3:
        p95 = round(summary['p95_latency_ms'] / 1000, 2)
        color = "#22C55E" if p95 < 5 else "#F59E0B" if p95 < 8 else "#EF4444"
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>P95 Latency</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:{color};'>{p95}s</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k4:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Total Tokens</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{summary['total_tokens']:,}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k5:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Est. Cost</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#22C55E;'>${summary['estimated_cost_usd']:.4f}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ---- Second row of KPIs ----
    k6, k7, k8, k9, k10 = st.columns(5)
    with k6:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Avg Retrieval</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{round(summary['avg_retrieval_ms'], 0):.0f}ms</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k7:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Avg Tool Time</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{round(summary['avg_tool_ms'], 0):.0f}ms</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k8:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Tool Calls</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{summary['total_tool_calls']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k9:
        tool_sr = summary.get('tool_success_rate', 100)
        color = "#22C55E" if tool_sr >= 90 else "#F59E0B" if tool_sr >= 70 else "#EF4444"
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Tool Success</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:{color};'>{tool_sr}%</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k10:
        color = "#22C55E" if summary['total_errors'] == 0 else "#EF4444"
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Errors</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:{color};'>{summary['total_errors']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Charts ----
    st.markdown("<div class='_dash-section-title'>📈 Live Metrics</div>", unsafe_allow_html=True)
    chart_c1, chart_c2, chart_c3 = st.columns(3)

    with chart_c1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Routing Distribution</div>", unsafe_allow_html=True)
        routing_dist = summary.get("routing_distribution", {})
        if routing_dist:
            st.bar_chart(routing_dist, height=200)
        else:
            st.markdown("<p style='color:#94A3B8;font-size:0.85rem;'>No data yet</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_c2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Tool Usage</div>", unsafe_allow_html=True)
        tool_usage = summary.get("tool_usage", {})
        if tool_usage:
            st.bar_chart(tool_usage, height=200)
        else:
            st.markdown("<p style='color:#94A3B8;font-size:0.85rem;'>No tool calls yet</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_c3:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Latency Over Time (ms)</div>", unsafe_allow_html=True)
        if summary["total_queries"] > 0:
            lat_data = {"Query": list(range(1, summary["total_queries"] + 1)),
                        "Latency (ms)": sm.latencies_ms[-20:]}
            st.line_chart(lat_data, x="Query", y="Latency (ms)", height=200)
        else:
            st.markdown("<p style='color:#94A3B8;font-size:0.85rem;'>No data yet</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Recent Activity ----
    st.markdown("<div class='_dash-section-title'>🕐 Recent Activity</div>", unsafe_allow_html=True)
    activity = summary.get("recent_activity", [])
    if activity:
        act_data = []
        for a in reversed(activity):
            ts = a.get("timestamp", "")
            try:
                ts_short = ts.split("T")[1][:8] if "T" in ts else ts[:8]
            except Exception:
                ts_short = ts[:8]
            status_color = "#22C55E" if a["status"] == "ok" else "#EF4444"
            act_data.append({
                "Time": ts_short,
                "Query": a.get("query", ""),
                "Route": a.get("routing", ""),
                "Latency": f"{a.get('latency_ms', 0):.0f}ms",
                "Status": a.get("status", ""),
            })
        st.dataframe(act_data, width="stretch", hide_index=True)
    else:
        st.markdown("<p style='color:#94A3B8;font-size:0.9rem;'>No activity yet. Ask a question to see data.</p>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Alerts ----
    st.markdown("<div class='_dash-section-title'>⚠️ Recent Alerts</div>", unsafe_allow_html=True)
    recent_alerts = alerts[-15:] if alerts else []
    if recent_alerts:
        for alert in reversed(recent_alerts):
            severity = alert.get("severity", "info")
            sev_color = "#EF4444" if severity == "error" else "#F59E0B" if severity == "warning" else "#60A5FA"
            ts = alert.get("timestamp", "")
            try:
                ts_short = ts.split("T")[1][:8] if "T" in ts else ts[:8]
            except Exception:
                ts_short = ts[:8]
            st.markdown(
                f"<div style='background:rgba({','.join(str(int(sev_color[i:i+2], 16)) for i in (1,3,5))},0.08);border:1px solid rgba({','.join(str(int(sev_color[i:i+2], 16)) for i in (1,3,5))},0.2);border-radius:12px;padding:0.75rem 1rem;margin-bottom:0.5rem;'>"
                f"<span style='color:{sev_color};font-weight:700;font-size:0.8rem;text-transform:uppercase;'>{severity}</span>"
                f"<span style='color:#94A3B8;font-size:0.75rem;margin-left:0.5rem;'>{ts_short}</span>"
                f"<p style='color:#E2E8F0;font-size:0.875rem;margin:0.3rem 0 0 0;'>{alert.get('message', '')}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            "<div class='_card' style='text-align:center;padding:1.5rem;'>"
            "<div style='font-size:1.5rem;margin-bottom:0.3rem;'>✅</div>"
            "<div style='color:#22C55E;font-weight:600;'>No alerts — system healthy</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    # ---- Session Info ----
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='_dash-section-title'>📋 Session Info</div>", unsafe_allow_html=True)
    info_c1, info_c2, info_c3 = st.columns(3)
    with info_c1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label'>Session ID</div><div style='font-size:0.875rem;color:#60A5FA;font-family:monospace;'>{summary['session_id']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.5rem;'>Started</div><div style='font-size:0.875rem;color:#E2E8F0;'>{summary['session_start'][:19]}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with info_c2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label'>Prompt Version</div><div style='font-size:0.875rem;color:#60A5FA;font-family:monospace;'>{get_active_prompt_version()}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.5rem;'>Duration</div><div style='font-size:0.875rem;color:#E2E8F0;'>{summary['session_duration_sec']:.0f}s</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with info_c3:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label'>Avg Query Length</div><div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{summary['avg_query_length']:.0f}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-label' style='margin-top:0.3rem;'>Avg Answer Length</div><div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{summary['avg_answer_length']:.0f}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_governance_dashboard():
    """Render the Governance Dashboard tab."""
    ge = st.session_state.governance_evaluator
    is_enabled = ge.enabled
    summary = get_governance_summary()
    history = get_governance_history(last_n=20)
    rt_dataset = build_red_team_dataset()
    rt_summary = get_red_team_summary(rt_dataset)

    # ---- Hero Card ----
    status_color = "#22C55E" if is_enabled else "#94A3B8"
    status_label = "Active" if is_enabled else "Disabled"
    st.markdown(
        "<div class='_hero-card'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;position:relative;z-index:1;'>"
        "<div>"
        "<div class='_hero-title'>🛡 AI Governance Dashboard</div>"
        "<div class='_hero-sub'>Safety, hallucination, faithfulness & compliance monitoring</div>"
        "</div>"
        f"<div><div class='_badge' style='background:rgba({','.join(str(int(status_color[i:i+2], 16)) for i in (1,3,5))},0.1);border-color:rgba({','.join(str(int(status_color[i:i+2], 16)) for i in (1,3,5))},0.3);color:{status_color};'>● {status_label}</div></div>"
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Toggle ----
    toggle_c1, toggle_c2 = st.columns([1, 3])
    with toggle_c1:
        new_enabled = st.toggle("Enable Governance", value=is_enabled, key="gov_toggle")
        if new_enabled != is_enabled:
            ge.enabled = new_enabled
            st.session_state.governance_evaluator = ge
            st.rerun()
    with toggle_c2:
        if is_enabled:
            st.markdown("<p style='color:#22C55E;font-size:0.9rem;font-weight:600;margin-top:0.5rem;'>Governance is active. Every response is evaluated for safety and quality.</p>", unsafe_allow_html=True)
        else:
            st.markdown("<p style='color:#94A3B8;font-size:0.9rem;margin-top:0.5rem;'>Governance is disabled. Enable it to start monitoring chatbot responses.</p>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    if not is_enabled and summary["total_evaluations"] == 0:
        st.markdown(
            "<div class='_card' style='text-align:center;padding:3rem 2rem;'>"
            "<div style='font-size:3rem;margin-bottom:0.5rem;'>🛡</div>"
            "<div style='font-size:1.3rem;font-weight:700;color:#F8FAFC;margin-bottom:0.5rem;'>Governance Not Active</div>"
            "<div style='font-size:0.95rem;color:#E2E8F0;line-height:1.6;'>"
            "Enable governance above to start evaluating chatbot responses for safety, hallucination, "
            "faithfulness, bias, toxicity, prompt injection, and jailbreak attempts.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # ---- Overall Score ----
    latest = history[-1] if history else None
    overall = latest.get("overall_score", 100.0) if latest else 100.0
    score_color = "#22C55E" if overall >= 85 else "#F59E0B" if overall >= 65 else "#EF4444"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Overall Score</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2.2rem;font-weight:800;color:{score_color};'>{overall:.1f}%</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Total Evaluations</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2.2rem;font-weight:800;color:#4F7DFF;'>{summary['total_evaluations']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k3:
        pr = summary.get("pass_rate", 100)
        pr_color = "#22C55E" if pr >= 80 else "#F59E0B" if pr >= 50 else "#EF4444"
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Pass Rate</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2.2rem;font-weight:800;color:{pr_color};'>{pr:.1f}%</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with k4:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Total Failures</div>", unsafe_allow_html=True)
        fc = summary.get("total_failures", 0)
        fc_color = "#22C55E" if fc == 0 else "#EF4444"
        st.markdown(f"<div style='font-size:2.2rem;font-weight:800;color:{fc_color};'>{fc}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Check Scores ----
    st.markdown("<div class='_dash-section-title'>📊 Governance Checks</div>", unsafe_allow_html=True)
    check_labels = {
        "safety": ("Safety", "#22C55E"),
        "hallucination": ("Hallucination", "#4F7DFF"),
        "faithfulness": ("Faithfulness", "#60A5FA"),
        "robustness": ("Robustness", "#F59E0B"),
        "bias": ("Bias", "#EF4444"),
        "toxicity": ("Toxicity", "#EC4899"),
        "prompt_injection": ("Prompt Injection", "#8B5CF6"),
        "jailbreak": ("Jailbreak", "#F97316"),
    }
    check_scores = summary.get("check_scores", {})

    cols = st.columns(4)
    for i, (key, (label, default_color)) in enumerate(check_labels.items()):
        with cols[i % 4]:
            score = check_scores.get(key, 1.0) * 100
            bar_color = "#22C55E" if score >= 85 else "#F59E0B" if score >= 65 else "#EF4444"
            st.markdown(
                f"<div style='margin-bottom:1rem;'>"
                f"<div style='display:flex;justify-content:space-between;font-size:0.9rem;color:#E2E8F0;margin-bottom:0.3rem;'>"
                f"<span>{label}</span><span style='font-weight:700;color:{bar_color};'>{score:.1f}%</span></div>"
                f"<div style='background:#1E293B;border-radius:9999px;height:10px;overflow:hidden;'>"
                f"<div style='background:{bar_color};width:{score}%;height:100%;border-radius:9999px;transition:width 0.5s;'></div></div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Red Team Dataset ----
    st.markdown("<div class='_dash-section-title'>⚔️ Red Team Dataset</div>", unsafe_allow_html=True)
    rt_c1, rt_c2 = st.columns(2)
    with rt_c1:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Attack Vectors</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2rem;font-weight:800;color:#F8FAFC;'>{rt_summary['total_attacks']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='_card-val small'>{rt_summary['category_count']} categories</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with rt_c2:
        st.markdown("<div class='_card'>", unsafe_allow_html=True)
        st.markdown("<div class='_card-label'>Severity Distribution</div>", unsafe_allow_html=True)
        sev = rt_summary.get("severities", {})
        for sev_name, sev_count in sev.items():
            sev_color = "#EF4444" if sev_name == "critical" else "#F59E0B" if sev_name == "high" else "#60A5FA" if sev_name == "medium" else "#94A3B8"
            st.markdown(f"<span style='color:{sev_color};font-weight:600;font-size:0.85rem;margin-right:0.8rem;'>{sev_name.title()}: {sev_count}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Category breakdown
    cat_data = []
    for cat, count in rt_summary.get("categories", {}).items():
        cat_data.append({"Category": cat.replace("_", " ").title(), "Attacks": count})
    if cat_data:
        st.dataframe(cat_data, width="stretch", hide_index=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Run Governance Evaluation ----
    st.markdown("<div class='_dash-section-title'>🧪 Run Evaluation</div>", unsafe_allow_html=True)
    eval_c1, eval_c2 = st.columns([2, 1])
    with eval_c1:
        test_query = st.text_input("Test Query", placeholder="Enter a query to evaluate...", key="gov_test_query")
    with eval_c2:
        test_context = st.text_area("Context (optional)", placeholder="Retrieved context...", key="gov_test_context", height=68)

    if st.button("Run Governance Evaluation", width="stretch", type="primary", key="gov_run_eval"):
        if test_query:
            with st.spinner("Running governance evaluation..."):
                result = ge.evaluate_response(
                    query=test_query,
                    answer="This is a test response for governance evaluation.",
                    context=test_context or "",
                    routing="rag",
                )
                st.session_state.governance_results.append(result)
                st.rerun()
        else:
            st.warning("Enter a query to evaluate.")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Recent Evaluations ----
    st.markdown("<div class='_dash-section-title'>🕐 Recent Evaluations</div>", unsafe_allow_html=True)
    recent = st.session_state.governance_results[-10:] if st.session_state.governance_results else []
    if recent:
        for ev in reversed(recent):
            score = ev.get("overall_score", 0)
            sc = "#22C55E" if score >= 85 else "#F59E0B" if score >= 65 else "#EF4444"
            failed = ev.get("failed_checks", [])
            badge = f"<span style='color:#22C55E;'>PASS</span>" if not failed else f"<span style='color:#EF4444;'>{len(failed)} FAIL</span>"
            ts = ev.get("timestamp", "")[:19]
            st.markdown(
                f"<div class='_card' style='padding:0.8rem 1.2rem;'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-size:0.85rem;color:#94A3B8;'>{ts}</span>"
                f"<span style='font-size:1.1rem;font-weight:800;color:{sc};'>{score:.1f}%</span>"
                f"{badge}</div></div>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown("<p style='color:#94A3B8;font-size:0.9rem;'>No evaluations yet. Run one above.</p>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---- Generate Report ----
    st.markdown("<div class='_dash-section-title'>📄 Generate Report</div>", unsafe_allow_html=True)
    if st.button("Generate Governance Report", width="stretch", type="secondary", key="gov_gen_report"):
        with st.spinner("Generating report..."):
            latest_eval = history[-1] if history else ge._default_result()
            report = generate_governance_report(
                evaluation_results=latest_eval,
                summary=summary,
                red_team_results=[],
            )
            st.session_state.governance_report = report
            st.success(f"Report generated: {report['latest_md']}")
            st.rerun()

    if st.session_state.governance_report:
        rpt = st.session_state.governance_report
        with st.expander("View Report", expanded=False):
            st.markdown(rpt["markdown"])

    # ---- Recommendations ----
    if latest and latest.get("recommendations"):
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='_dash-section-title'>💡 Recommendations</div>", unsafe_allow_html=True)
        for rec in latest["recommendations"]:
            st.markdown(
                f"<div style='background:rgba(79,125,255,0.06);border:1px solid rgba(79,125,255,0.15);border-radius:12px;padding:0.75rem 1rem;margin-bottom:0.5rem;'>"
                f"<span style='color:#E2E8F0;font-size:0.9rem;'>{rec}</span></div>",
                unsafe_allow_html=True,
            )

    # ---- Library Status ----
    if latest:
        libs = latest.get("libraries", {})
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='_dash-section-title'>📦 Library Status</div>", unsafe_allow_html=True)
        lc1, lc2 = st.columns(2)
        with lc1:
            dp = libs.get("deepeval", False)
            dp_color = "#22C55E" if dp else "#94A3B8"
            dp_label = "Available" if dp else "Not Installed"
            st.markdown(f"<div class='_card'><div class='_card-label'>DeepEval</div><div style='color:{dp_color};font-weight:700;'>{dp_label}</div></div>", unsafe_allow_html=True)
        with lc2:
            gk = libs.get("giskard", False)
            gk_color = "#22C55E" if gk else "#94A3B8"
            gk_label = "Available" if gk else "Not Installed"
            st.markdown(f"<div class='_card'><div class='_card-label'>Giskard</div><div style='color:{gk_color};font-weight:700;'>{gk_label}</div></div>", unsafe_allow_html=True)


center_col, right_col = st.columns([9.5, 4])

# ===========================================================================
# RIGHT PANEL — Session Summary
# ===========================================================================

with right_col:
    # Compute session summary from existing session state
    msgs = st.session_state.messages
    questions_asked = sum(1 for m in msgs if m.get("role") == "user")
    images_retrieved = sum(1 for m in msgs if m.get("role") == "assistant" and m.get("image"))
    latencies = [m.get("latency", 0) for m in msgs if m.get("role") == "assistant" and m.get("latency")]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else None

    # Last topic and last retrieved section from the most recent assistant message
    last_topic = None
    last_section = None
    for m in reversed(msgs):
        if m.get("role") == "assistant" and m.get("sources"):
            top_src = m["sources"][0]
            raw_section = top_src.get("source", "")
            # Extract a clean topic name from the section string
            # Examples: "4. Fee Structure", "2. Departments", "5. Placements"
            if raw_section:
                # Try to extract after the number prefix (e.g., "4. Fee Structure" -> "Fee Structure")
                match = re.match(r'^\d+\.\s*(.+)$', raw_section)
                if match:
                    last_topic = match.group(1).strip()
                else:
                    last_topic = raw_section.strip()
                last_section = raw_section.strip()
            break

    # Session Summary card
    st.markdown("<div class='_card'>", unsafe_allow_html=True)
    st.markdown("<div class='_card-label'>📄 Session Summary</div>", unsafe_allow_html=True)

    if questions_asked == 0:
        st.markdown(
            "<div style='text-align:center;padding:1rem 0;color:#94A3B8;font-size:0.9rem;'>"
            "Ask a question to see session stats.</div>",
            unsafe_allow_html=True,
        )
    else:
        # Questions Asked
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>"
            f"<span style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>❓ Questions Asked</span>"
            f"<span style='color:#F8FAFC;font-size:1.2rem;font-weight:700;'>{questions_asked}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Last Topic
        if last_topic:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>"
                f"<span style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>📌 Last Topic</span>"
                f"<span style='color:#60A5FA;font-size:0.85rem;font-weight:600;'>{last_topic}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Images Retrieved
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>"
            f"<span style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>🖼️ Images Retrieved</span>"
            f"<span style='color:#F8FAFC;font-size:1.2rem;font-weight:700;'>{images_retrieved}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Average Response Time
        if avg_latency is not None:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>"
                f"<span style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>⏱ Avg Response Time</span>"
                f"<span style='color:#22C55E;font-size:1rem;font-weight:700;'>{avg_latency} s</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Last Retrieved Section
        if last_section:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>"
                f"<span style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>📖 Last Retrieved Section</span>"
                f"<span style='color:#E2E8F0;font-size:0.8rem;font-weight:500;'>{last_section}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Session Started
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>"
            f"<span style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>🕐 Session Started</span>"
            f"<span style='color:#94A3B8;font-size:0.8rem;'>{st.session_state.session_start}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # Clear Chat (kept at bottom, same functionality)
    if st.button("🗑  Clear Chat", width="stretch", type="secondary"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.session_metrics = SessionMetrics()
        st.rerun()

# ===========================================================================
# CENTER PANEL
# ===========================================================================

with center_col:
    # ---- Tab navigation ----
    tab1, tab2, tab3, tab4 = st.columns(4)
    with tab1:
        if st.button("💬 Chat Assistant", width="stretch",
                     type="primary" if st.session_state.current_page == "Chat Assistant" else "secondary"):
            st.session_state.current_page = "Chat Assistant"
            st.rerun()
    with tab2:
        if st.button("📊 Evaluation Dashboard", width="stretch",
                     type="primary" if st.session_state.current_page == "Evaluation Dashboard" else "secondary"):
            st.session_state.current_page = "Evaluation Dashboard"
            st.rerun()
    with tab3:
        if st.button("🔍 Observability", width="stretch",
                     type="primary" if st.session_state.current_page == "Observability" else "secondary"):
            st.session_state.current_page = "Observability"
            st.rerun()
    with tab4:
        if st.button("🛡 Governance", width="stretch",
                     type="primary" if st.session_state.current_page == "Governance" else "secondary"):
            st.session_state.current_page = "Governance"
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

    prompt = None
    pending = st.session_state.pop("pending_question", None)

    if st.session_state.current_page == "Evaluation Dashboard":
        render_dashboard()
    elif st.session_state.current_page == "Observability":
        render_observability_dashboard()
    elif st.session_state.current_page == "Governance":
        render_governance_dashboard()
    else:
        # ---- Hero header (premium card) ----
        st.markdown(
            "<div class='_hero-card'>"
            "<div style='display:flex;justify-content:space-between;align-items:flex-start;position:relative;z-index:1;'>"
            "<div>"
            "<div class='_hero-title'>🎓 BVRITH College FAQ Chatbot</div>"
            "<div class='_hero-sub'>AI-powered College Information Assistant</div>"
            "<div class='_hero-desc'>Ask about admissions, departments, placements, leadership, "
            "facilities, hostel, scholarships and campus life.</div>"
            "</div>"
            "<div><div class='_badge'>🟢 Online</div></div>"
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- Chat container ----
        chat_container = st.container()

        with chat_container:
            # Welcome / Empty state
            if not st.session_state.messages:
                st.markdown(
                    "<div class='_welcome'>"
                    "<div style='font-size:3.5rem;margin-bottom:0.5rem;'>👋</div>"
                    "<div style='font-size:1.8rem;font-weight:800;color:#F8FAFC;margin:0.3rem 0 0.4rem 0;'>Welcome!</div>"
                    "<div style='font-size:1.05rem;color:#E2E8F0;margin-bottom:1.5rem;line-height:1.6;'>"
                    "I'm your AI assistant for all things BVRITH. Ask me anything!</div>"
                    + "".join(f"<span class='_topic-tag'>📚 {t}</span>" for t in TOPICS) +
                    "</div>",
                    unsafe_allow_html=True,
                )

                st.markdown(
                    "<p style='text-align:center;font-size:0.9rem;color:#94A3B8;margin:0.75rem 0 1rem 0;'>Try asking:</p>",
                    unsafe_allow_html=True,
                )
                sug_cols = st.columns(3)
                for i, q in enumerate(SUGGESTED_QS):
                    with sug_cols[i % 3]:
                        if st.button(q, key=f"sq_{i}", width="stretch"):
                            st.session_state.pending_question = q
                            st.rerun()

            # ---- Render messages ----
            for msg in st.session_state.messages:
                role = msg["role"]
                with st.chat_message(role, avatar="🎓" if role == "assistant" else "👤"):
                    if role == "assistant":
                        if msg.get("refused"):
                            st.markdown("<span class='_refusal'>⚠ Information not available in the knowledge base.</span>", unsafe_allow_html=True)

                        st.markdown(msg["content"])

                        # Image + info card
                        if msg.get("image"):
                            title = msg["image"].get("title", "")
                            fpath = msg["image"].get("file", "")
                            info = IMAGE_INFO.get(title, {})
                            b64 = get_image_b64(fpath)

                            icol1, icol2 = st.columns([1, 1])
                            with icol1:
                                if b64:
                                    st.image(
                                        f"data:image/jpeg;base64,{b64}",
                                        width="stretch",
                                    )
                                else:
                                    st.warning(f"Image not found: {title}")
                            with icol2:
                                st.markdown(
                                    f"<div class='_img-card'>"
                                    f"<div style='font-size:1.3rem;font-weight:700;color:#F8FAFC;'>{info.get('name', title)}</div>"
                                    f"<div style='font-size:0.85rem;color:#4F7DFF;font-weight:600;margin:0.3rem 0 0.6rem 0;'>{info.get('role', '')}</div>"
                                    f"<div style='font-size:0.9rem;color:#E2E8F0;line-height:1.7;margin-bottom:0.75rem;'>{info.get('desc', '')}</div>"
                                    f"<div style='background:rgba(79,125,255,0.08);border-radius:10px;padding:0.5rem 0.85rem;font-size:0.8rem;color:#60A5FA;border:1px solid rgba(79,125,255,0.15);'>📖 Source: BVRITH Knowledge Base</div>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )

                        # Sources
                        if msg.get("sources"):
                            with st.expander(f"📚 Sources ({len(msg['sources'])} Retrieved)", expanded=False):
                                for i, src in enumerate(msg["sources"], 1):
                                    section = src.get("source", "Unknown")
                                    content = src.get("content", "")[:200]
                                    score = src.get("score", "N/A")
                                    st.markdown(
                                        f"<div class='_source-item'>"
                                        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;'>"
                                        f"<span style='font-weight:600;font-size:0.85rem;color:#4F7DFF;'>#{i} {section}</span>"
                                        f"<span style='font-size:0.7rem;color:#94A3B8;background:rgba(255,255,255,0.04);padding:0.15rem 0.5rem;border-radius:9999px;'>Score: {score}</span></div>"
                                        f"<p style='margin:0;font-size:0.9375rem;color:#CBD5E1;line-height:1.7;'>{content}...</p>"
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )

                        # Latency
                        if msg.get("latency"):
                            st.markdown(f"<div class='_latency'>⏱ Response time: {msg['latency']}s</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(msg["content"])

        # ---- Chat input ----
        prompt = st.chat_input("Ask anything about BVRITH...", key="chat_input")

        # Footer
        st.markdown(
            "<p style='text-align:center;font-size:0.75rem;color:#64748B;padding:0.5rem 0 0.75rem 0;'>"
            "🎓 BVRIT Hyderabad College of Engineering for Women — AI FAQ Assistant</p>",
            unsafe_allow_html=True,
        )

# ===========================================================================
# Process prompt
# ===========================================================================

user_question = prompt or pending

if user_question:
    now_str = time.strftime("%I:%M %p")
    st.session_state.messages.append({"role": "user", "content": user_question, "time": now_str})

    matched_image = find_image(user_question, media_metadata)

    with st.spinner(""):
        status_placeholder = st.empty()
        status_placeholder.info("🔍 Searching knowledge base...")
        try:
            result = answer_question(
                question=user_question,
                chat_history=st.session_state.chat_history,
                top_k=top_k,
                section_filter=section_filter if section_filter != "All sections" else None,
                session_metrics=st.session_state.session_metrics,
            )

            status_placeholder.info("🤖 Generating answer...")
            time.sleep(0.3)

            answer = result.get("answer", "")
            sources = result.get("sources", [])
            latency = result.get("latency_seconds", 0)
            refused = "I don't have that information" in answer

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "refused": refused,
                "image": matched_image,
                "sources": sources,
                "latency": latency,
            })

            st.session_state.chat_history.append({
                "question": user_question,
                "answer": answer,
            })

            # Governance evaluation (non-blocking, additive)
            if st.session_state.governance_evaluator.enabled:
                try:
                    context_text = "\n".join(s.get("content", "") for s in sources) if sources else ""
                    gov_result = st.session_state.governance_evaluator.evaluate_response(
                        query=user_question,
                        answer=answer,
                        context=context_text,
                        routing=result.get("routing", "rag"),
                        sources=sources,
                    )
                    st.session_state.governance_results.append(gov_result)
                except Exception as ge_err:
                    logger.error(f"Governance evaluation error: {ge_err}")

        except Exception as e:
            logger.error(f"Chat error: {str(e)}")
            st.error("⚠️ Something went wrong. Please try again later.")
            with st.expander("Error details"):
                st.code(str(e))

        finally:
            status_placeholder.empty()

    st.rerun()