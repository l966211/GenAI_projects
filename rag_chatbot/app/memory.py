"""
Phase 3 — Chat Memory & Context Handling

Uses LangChain's ConversationBufferWindowMemory to maintain the last N
exchanges so follow-up questions remain coherent.

The memory object is stored in Streamlit's session_state so it
persists across re-runs within the same browser session.
"""

from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import HumanMessage, AIMessage


def create_memory(window_size: int = 6) -> ConversationBufferWindowMemory:
    """
    Create a sliding-window conversation memory.

    window_size=6 keeps the last 6 turns (3 user + 3 assistant) — enough
    context for follow-up questions without blowing up the token budget.
    """
    return ConversationBufferWindowMemory(
        k=window_size,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )


def get_history_as_text(memory: ConversationBufferWindowMemory) -> str:
    """
    Return the conversation history as a formatted string for injection
    into the LLM prompt.
    """
    messages = memory.chat_memory.messages
    if not messages:
        return ""

    lines = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {msg.content}")

    return "\n".join(lines)


def add_exchange(
    memory: ConversationBufferWindowMemory,
    user_msg: str,
    ai_msg: str,
) -> None:
    """Save one Q&A turn into memory."""
    memory.chat_memory.add_user_message(user_msg)
    memory.chat_memory.add_ai_message(ai_msg)


def clear_memory(memory: ConversationBufferWindowMemory) -> None:
    """Wipe all stored exchanges."""
    memory.clear()
