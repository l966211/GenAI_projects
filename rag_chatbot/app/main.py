"""
Phase 4 — Streamlit UI
Run locally:  streamlit run app/main.py
In Docker:    docker run -p 8501:8501 rag-chatbot
"""

import os
from datetime import date, timedelta

import streamlit as st

from app.llm_engine import answer_query
from app.memory import create_memory, clear_memory
from app.rag_pipeline import get_collection_stats

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Research Chatbot",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "memory" not in st.session_state:
    st.session_state.memory = create_memory(window_size=6)

if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role": "user"|"assistant", "content": ..., "sources": [...]}

# ---------------------------------------------------------------------------
# Sidebar — filters & settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🔍 RAG Chatbot")
    st.caption("Powered by ChromaDB + GPT-4o-mini")

    st.divider()
    st.subheader("📅 Date Range Filter")
    col1, col2 = st.columns(2)
    with col1:
        date_from = st.date_input(
            "From",
            value=date(2023, 1, 1),
            min_value=date(2000, 1, 1),
            max_value=date.today(),
        )
    with col2:
        date_to = st.date_input(
            "To",
            value=date.today(),
            min_value=date(2000, 1, 1),
            max_value=date.today(),
        )

    st.divider()
    st.subheader("🏭 Industry Filter")
    industries = [
        "All",
        "Financial",
        "Consumer",
        "ER&I",
        "LSHC",
        "TMT",
        "Government",
    ]
    industry_filter = st.selectbox("Industry", industries)

    st.divider()
    st.subheader("⚙️ Settings")
    top_k = st.slider("Top-k chunks to retrieve", min_value=3, max_value=10, value=5)
    relevance_threshold = st.slider(
        "Min relevance score", min_value=0.1, max_value=0.9, value=0.3, step=0.05,
        help="Chunks below this score are discarded to reduce hallucinations"
    )
    os.environ["RELEVANCE_THRESHOLD"] = str(relevance_threshold)
    os.environ["TOP_K"] = str(top_k)

    st.divider()
    # Index stats
    try:
        stats = get_collection_stats()
        st.metric("Indexed chunks", stats["total_chunks"])
    except Exception:
        st.warning("ChromaDB not yet indexed. Run indexer first.")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        clear_memory(st.session_state.memory)
        st.session_state.memory = create_memory()
        st.rerun()

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("💬 RAG Research Assistant")
st.caption(
    "Ask questions about GenAI across Energy, Finance, Consumer, Healthcare, TMT & Government sectors."
)

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['title']}**  \n"
                        f"🏭 {src['industry']} &nbsp;|&nbsp; 📅 {src['published_date']} &nbsp;|&nbsp; "
                        f"🔗 [{src['url'][:60]}...]({src['url']})  \n"
                        f"Relevance: `{src['relevance_score']}`"
                    )

# Chat input
if prompt := st.chat_input("Ask anything about GenAI in your industry…"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching articles and generating response…"):
            result = answer_query(
                query=prompt,
                memory=st.session_state.memory,
                date_from=date_from.strftime("%Y-%m-%d"),
                date_to=date_to.strftime("%Y-%m-%d"),
                industry_filter=None if industry_filter == "All" else industry_filter,
                n_results=top_k,
            )

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander(f"📚 Sources ({len(result['sources'])})"):
                for src in result["sources"]:
                    st.markdown(
                        f"**{src['title']}**  \n"
                        f"🏭 {src['industry']} &nbsp;|&nbsp; 📅 {src['published_date']} &nbsp;|&nbsp; "
                        f"🔗 [{src['url'][:60]}...]({src['url']})  \n"
                        f"Relevance: `{src['relevance_score']}`"
                    )

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
