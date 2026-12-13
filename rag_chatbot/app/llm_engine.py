"""
Phase 3 — LLM Query Engine
Combines retrieved context + chat history → generates a grounded response.

Hallucination controls applied:
  1. STRICT system prompt: LLM is instructed to ONLY use the retrieved context.
  2. "No answer" fallback: if retrieved chunks have low relevance, return a
     canned "I could not find relevant information" message instead of guessing.
  3. Source citations are always surfaced so the user can verify.
  4. temperature=0 for deterministic, conservative answers.
"""

import os
import logging
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from app.rag_pipeline import retrieve
from app.memory import get_history_as_text, add_exchange, ConversationBufferWindowMemory

log = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")          # cheap & fast; swap to gpt-4o for quality
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.30"))  # min score to trust a chunk
TOP_K = int(os.getenv("TOP_K", "5"))

# ---------------------------------------------------------------------------
# System prompt — this is the primary hallucination guard
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a research assistant that answers questions STRICTLY based on the provided article excerpts.

RULES — follow them without exception:
1. Use ONLY the information in the "CONTEXT" section below. Do NOT draw on outside knowledge.
2. If the context does not contain enough information to answer the question, say:
   "I couldn't find relevant information in the provided articles for this query."
   Do NOT guess, extrapolate, or fabricate.
3. Always end your response with a "Sources" section listing every article you referenced.
4. Keep answers concise (3–5 sentences per point). Use bullet points for lists.
5. If the user's question is a follow-up, use the conversation history to stay coherent,
   but still cite only from the context provided.

Format your response as:
[Answer text]

**Sources:**
- [Title] — [Industry] | [URL] | Published: [Date]
"""


def build_prompt(
    query: str,
    context_chunks: list[dict],
    chat_history: str,
) -> list:
    """Construct the message list for the LLM call."""
    # Build context block
    context_lines = []
    for i, chunk in enumerate(context_chunks, 1):
        context_lines.append(
            f"--- Excerpt {i} ---\n"
            f"Title: {chunk['title']}\n"
            f"Industry: {chunk['industry']}\n"
            f"Published: {chunk['published_date']}\n"
            f"URL: {chunk['url']}\n"
            f"Relevance: {chunk['relevance_score']}\n\n"
            f"{chunk['content']}\n"
        )
    context_block = "\n".join(context_lines)

    history_block = f"\n\nCONVERSATION HISTORY:\n{chat_history}" if chat_history else ""

    user_content = (
        f"CONTEXT:\n{context_block}"
        f"{history_block}"
        f"\n\nQUESTION:\n{query}"
    )

    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]


def get_llm():
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or export it before running."
        )
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,            # deterministic — reduces hallucination
        max_tokens=1024,
        openai_api_key=OPENAI_API_KEY,
    )


def format_no_answer() -> dict:
    return {
        "answer": (
            "I couldn't find relevant information in the provided articles for this query. "
            "Try rephrasing your question or broadening the date range filter."
        ),
        "sources": [],
        "retrieved_chunks": [],
    }


def answer_query(
    query: str,
    memory: ConversationBufferWindowMemory,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    industry_filter: Optional[str] = None,
    n_results: int = TOP_K,
) -> dict:
    """
    Full RAG pipeline for a single user query:
      retrieve → filter low-relevance → build prompt → LLM → save to memory

    Returns:
        {
          "answer":           str,
          "sources":          list[dict],   # deduplicated article references
          "retrieved_chunks": list[dict],   # raw chunks (for debugging/eval)
        }
    """
    # --- Retrieve ---
    chunks = retrieve(
        query=query,
        n_results=n_results,
        date_from=date_from,
        date_to=date_to,
        industry_filter=industry_filter,
    )

    # --- Hallucination guard: reject if nothing is relevant enough ---
    good_chunks = [c for c in chunks if c["relevance_score"] >= RELEVANCE_THRESHOLD]
    if not good_chunks:
        log.warning("No chunks met relevance threshold %.2f for query: %s", RELEVANCE_THRESHOLD, query)
        return format_no_answer()

    # --- Build prompt ---
    chat_history = get_history_as_text(memory)
    messages = build_prompt(query, good_chunks, chat_history)

    # --- Call LLM ---
    try:
        llm = get_llm()
        response = llm.invoke(messages)
        answer_text = response.content
    except Exception as e:
        log.error("LLM call failed: %s", e)
        return {
            "answer": f"LLM error: {e}",
            "sources": [],
            "retrieved_chunks": good_chunks,
        }

    # --- Deduplicate sources ---
    seen_urls = set()
    sources = []
    for chunk in good_chunks:
        if chunk["url"] not in seen_urls:
            seen_urls.add(chunk["url"])
            sources.append({
                "title":          chunk["title"],
                "industry":       chunk["industry"],
                "url":            chunk["url"],
                "published_date": chunk["published_date"],
                "relevance_score": chunk["relevance_score"],
            })

    # --- Save exchange to memory ---
    add_exchange(memory, query, answer_text)

    return {
        "answer":           answer_text,
        "sources":          sources,
        "retrieved_chunks": good_chunks,
    }
