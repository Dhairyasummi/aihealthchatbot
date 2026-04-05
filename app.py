"""
app.py — Streamlit UI for the AI Health Chatbot.
Stateless RAG: each query is handled independently with no conversation history.
"""

import streamlit as st
import os
import time

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f1419 0%, #1a2332 50%, #0f1e2e 100%);
        min-height: 100vh;
    }

    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 900px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
        border-right: 1px solid rgba(99, 179, 237, 0.15);
    }
    [data-testid="stSidebar"] * { color: #d1d5db !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #93c5fd !important; }

    /* Hero header */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa, #34d399, #60a5fa);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 3s linear infinite;
        margin-bottom: 0.3rem;
    }
    @keyframes shine {
        to { background-position: 200% center; }
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 300;
    }

    /* Query card */
    .query-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(99, 179, 237, 0.2);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(10px);
    }

    /* Answer card */
    .answer-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(52, 211, 153, 0.25);
        border-left: 4px solid #34d399;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        line-height: 1.75;
        color: #e2e8f0;
    }

    /* Emergency banner */
    .emergency-banner {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.3), rgba(185, 28, 28, 0.2));
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        animation: pulse-border 1.5s ease infinite;
    }
    @keyframes pulse-border {
        0%, 100% { border-color: #ef4444; box-shadow: 0 0 0 0 rgba(239,68,68,0.4); }
        50% { border-color: #fca5a5; box-shadow: 0 0 0 6px rgba(239,68,68,0); }
    }

    /* Disclaimer */
    .disclaimer-box {
        background: rgba(251, 191, 36, 0.08);
        border: 1px solid rgba(251, 191, 36, 0.3);
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin-top: 1.5rem;
        font-size: 0.85rem;
        color: #fbbf24;
    }

    /* Stats chips */
    .stat-chip {
        display: inline-block;
        background: rgba(96, 165, 250, 0.1);
        border: 1px solid rgba(96, 165, 250, 0.3);
        border-radius: 20px;
        padding: 0.3rem 0.9rem;
        font-size: 0.82rem;
        color: #93c5fd;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }

    /* Source item */
    .source-item {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(99, 179, 237, 0.15);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.88rem;
        color: #94a3b8;
    }
    .similarity-badge {
        display: inline-block;
        background: rgba(52, 211, 153, 0.15);
        border: 1px solid rgba(52, 211, 153, 0.4);
        border-radius: 12px;
        padding: 0.1rem 0.6rem;
        font-size: 0.78rem;
        color: #34d399;
        margin-left: 0.5rem;
    }

    /* Input styling */
    .stTextArea textarea {
        background: rgba(15, 23, 42, 0.9) !important;
        border: 1px solid rgba(99, 179, 237, 0.3) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        font-size: 1rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #60a5fa !important;
        box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.1) !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #0ea5e9) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 2.5rem !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        transition: all 0.25s ease !important;
        letter-spacing: 0.02em !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1d4ed8, #0284c7) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4) !important;
    }

    /* Divider */
    hr { border-color: rgba(99, 179, 237, 0.1) !important; }

    /* Expander */
    [data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.5) !important;
        border: 1px solid rgba(99, 179, 237, 0.15) !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Import chatbot (lazy, to give a useful error if not ingested) ─────────────
@st.cache_resource(show_spinner=False)
def load_chatbot():
    """Load the chatbot module (caches the ChromaDB connection + model)."""
    try:
        from chatbot import answer_query, _get_embedding_model, _get_collection
        # Pre-warm the model and DB connection
        _get_embedding_model()
        _get_collection()
        return answer_query
    except Exception as e:
        return str(e)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 AI Health Assistant")
    st.markdown("---")

    st.markdown("### ℹ️ About")
    st.markdown(
        """
        This chatbot uses **Retrieval-Augmented Generation (RAG)** to answer
        health questions based on a curated medical knowledge base.

        **How it works:**
        1. Your question is converted to an embedding.
        2. The most relevant health documents are retrieved from ChromaDB.
        3. Retrieved context + your question is sent to the LLM.
        4. The answer is based *only* on retrieved knowledge.
        """
    )
    st.markdown("---")

    st.markdown("### ⚙️ System Info")
    st.markdown(
        """
        - **Embeddings:** `all-MiniLM-L6-v2`
        - **Vector DB:** ChromaDB (local)
        - **LLM:** OpenAI GPT-3.5-turbo
        - **Top-K retrieval:** 5 documents
        - **Chat history:** ❌ None (stateless)
        """
    )
    st.markdown("---")

    st.markdown("### 🔑 API Key Status")
    if os.getenv("GROQ_API_KEY"):
        st.success("✅ Groq API key detected")
    else:
        st.error("❌ GROQ_API_KEY not set")
        st.caption("Add it to a `.env` file or set as environment variable.")

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem; color:#64748b; text-align:center;'>"
        "🩺 AI Health Assistant v1.0<br>"
        "Built with Streamlit + ChromaDB + OpenAI"
        "</div>",
        unsafe_allow_html=True,
    )

# ─── Hero Header ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-header">
        <div class="hero-title">🩺 AI Health Assistant</div>
        <p class="hero-subtitle">
            Ask any health question — get context-aware answers powered by medical knowledge retrieval.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─── Load chatbot ─────────────────────────────────────────────────────────────
with st.spinner("🔄 Loading knowledge base and embedding model…"):
    answer_query = load_chatbot()

if isinstance(answer_query, str):
    st.error(
        f"❌ **Failed to load the chatbot.** Please run `python ingest.py` first to populate the knowledge base.\n\n**Error:** {answer_query}"
    )
    st.stop()

# ─── Query Input Card ─────────────────────────────────────────────────────────
st.markdown('<div class="query-card">', unsafe_allow_html=True)
st.markdown("### 💬 Ask a Health Question")

query = st.text_area(
    label="Your Question",
    placeholder="e.g. What are the symptoms of diabetes? How is hypertension treated?",
    height=110,
    label_visibility="collapsed",
    key="query_input",
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    ask_clicked = st.button("🔍 Get Answer", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# ─── Example Questions ────────────────────────────────────────────────────────
st.markdown("**💡 Try these examples:**")
example_cols = st.columns(3)
examples = [
    "Symptoms of diabetes?",
    "How to treat hypertension?",
    "What triggers asthma?",
    "Difference between flu and cold?",
    "Migraine treatments?",
    "Tips to prevent heart disease?",
]
for i, ex in enumerate(examples):
    with example_cols[i % 3]:
        st.markdown(f'<div class="stat-chip">📌 {ex}</div>', unsafe_allow_html=True)

# ─── Process Query ────────────────────────────────────────────────────────────
if ask_clicked:
    if not query or not query.strip():
        st.warning("⚠️ Please enter a health question before clicking **Get Answer**.")
        st.stop()

    st.markdown("---")

    with st.spinner("🔄 Retrieving relevant context and generating answer…"):
        start_time = time.time()
        result = answer_query(query.strip())
        elapsed = time.time() - start_time

    # Emergency Banner
    if result["is_emergency"]:
        st.markdown(
            f"""
            <div class="emergency-banner">
                <strong>🚨 EMERGENCY DETECTED</strong><br>
                Your query may indicate a medical emergency. 
                <strong>Call emergency services (e.g., 911) immediately or go to the nearest emergency room.</strong>
                Do NOT rely on this chatbot in an emergency situation.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Answer
    st.markdown("### 💊 Answer")
    st.markdown(
        f'<div class="answer-card">{result["answer"]}</div>',
        unsafe_allow_html=True,
    )

    # Stats row
    num_sources = len(result["sources"])
    st.markdown(
        f"""
        <div style="margin: 0.8rem 0 1.2rem;">
            <span class="stat-chip">⏱ {elapsed:.1f}s</span>
            <span class="stat-chip">📄 {num_sources} source(s) retrieved</span>
            <span class="stat-chip">🔒 No history stored</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Retrieved Sources (expandable)
    if result["sources"]:
        with st.expander(f"📚 View Retrieved Sources ({num_sources} documents)", expanded=False):
            for i, src in enumerate(result["sources"], start=1):
                # Truncate long snippets for display
                snippet = src["text"][:350] + ("…" if len(src["text"]) > 350 else "")
                similarity_pct = int(src["similarity"] * 100)
                st.markdown(
                    f"""
                    <div class="source-item">
                        <strong>Source {i}</strong>
                        <span class="similarity-badge">🎯 {similarity_pct}% match</span>
                        <hr style="margin: 0.4rem 0; border-color: rgba(99,179,237,0.1);">
                        {snippet}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info(
            "ℹ️ No highly relevant documents were found in the knowledge base for this query. "
            "The answer may be limited — please consult a healthcare professional."
        )

    # Disclaimer
    st.markdown(
        f'<div class="disclaimer-box">⚠️ <strong>Medical Disclaimer:</strong> {result["disclaimer"].replace("⚠️ **Medical Disclaimer:** ", "")}</div>',
        unsafe_allow_html=True,
    )

# ─── Footer (always shown) ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #475569; font-size: 0.82rem; padding: 1rem 0;">
        🩺 <strong>AI Health Assistant</strong> — For educational purposes only. 
        Not a substitute for professional medical advice. &nbsp;|&nbsp; 
        Built with Streamlit · ChromaDB · OpenAI · sentence-transformers
    </div>
    """,
    unsafe_allow_html=True,
)
