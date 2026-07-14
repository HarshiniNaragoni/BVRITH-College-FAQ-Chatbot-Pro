"""Conversation memory management for the BVRITH College FAQ Chatbot.
"""

from typing import List, Dict
from langchain_core.messages import HumanMessage, AIMessage


def format_chat_history(history: List[Dict[str, str]], last_n: int = 5) -> List:
    """Convert raw chat history dicts to LangChain message objects."""
    messages = []
    for turn in history[-last_n:]:
        messages.append(HumanMessage(content=turn.get("question", "")))
        messages.append(AIMessage(content=turn.get("answer", "")))
    return messages