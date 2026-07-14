"""RAG chatbot chain for the BVRITH College FAQ Chatbot.

Supports function calling for fee calculations and date checks.
Observability hooks capture metrics for every query.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retriever import retrieve
from src.prompts import SYSTEM_PROMPT
from src.llm_clients import create_generation_llm
from src.memory import format_chat_history
from src.logger import logger
from src.tools.tool_registry import get_tool_schemas_for_llm, execute_tool
from src.observability import log_query, SessionMetrics, get_active_prompt_version


GREETING_KEYWORDS = {
    "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
    "howdy", "greetings", "what's up", "sup", "yo", "how are you",
    "hii", "helo", "heloo",
}


def _is_greeting(question: str) -> bool:
    """Check if the question is a simple greeting (no retrieval needed)."""
    q = question.strip().lower().rstrip("!.?")
    if q in GREETING_KEYWORDS:
        return True
    if len(q.split()) <= 3 and any(kw in q for kw in ("hi", "hello", "hey")):
        return True
    return False


def _build_greeting_response(question: str) -> str:
    """Generate a friendly greeting response."""
    q = question.strip().lower()
    if "morning" in q:
        return "Good morning! I'm the BVRITH College Information Assistant. How can I help you today? You can ask me about admissions, fees, departments, placements, scholarships, and more."
    if "afternoon" in q:
        return "Good afternoon! I'm the BVRITH College Information Assistant. How can I help you today? You can ask me about admissions, fees, departments, placements, scholarships, and more."
    if "evening" in q:
        return "Good evening! I'm the BVRITH College Information Assistant. How can I help you today? You can ask me about admissions, fees, departments, placements, scholarships, and more."
    if "how are you" in q:
        return "I'm doing great, thank you for asking! I'm here to help you with any questions about BVRIT Hyderabad College of Engineering for Women. What would you like to know?"
    return "Hello! I'm the BVRITH College Information Assistant. I can help you with information about BVRIT Hyderabad College of Engineering for Women — admissions, fees, departments, placements, scholarships, campus facilities, and more. What would you like to know?"


def _format_sources_from_docs(retrieved_docs: list) -> List[Dict[str, Any]]:
    """Extract source metadata from retrieved documents."""
    sources = []
    for i, doc in enumerate(retrieved_docs):
        sources.append({
            "content": doc.page_content[:200],
            "source": doc.metadata.get("source", "Unknown"),
            "score": doc.metadata.get("score", "N/A"),
        })
    return sources


def _build_context(retrieved_docs: list) -> str:
    """Build context string from retrieved documents."""
    parts = []
    for i, doc in enumerate(retrieved_docs):
        parts.append(f"[Source {i+1}] {doc.page_content}")
    return "\n\n".join(parts)


def _extract_token_usage(response) -> Dict[str, Any]:
    """Extract token usage from LLM response metadata."""
    try:
        meta = response.response_metadata
        usage = meta.get("token_usage", {})
        return {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }
    except Exception:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def answer_question(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    top_k: int = 5,
    section_filter: Optional[str] = None,
    session_metrics: Optional[SessionMetrics] = None,
) -> Dict[str, Any]:
    """Answer a question using the full RAG pipeline with function calling support.

    Routing:
      - Greeting → no retrieval, no tool, conversation response
      - Normal question → RAG only
      - Fee calculation → RAG + fee_calculator tool
      - Deadline question → RAG + date_checker tool
    """
    if chat_history is None:
        chat_history = []

    start_time = time.time()
    routing_decision = "rag"
    retrieval_data = {"time_ms": 0, "chunk_count": 0, "top_score": 0, "sections": []}
    llm_data = {"model": "", "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "estimated_cost_usd": 0, "latency_ms": 0,
                "success": True, "error": None}
    tool_data = {"calls": [], "total_time_ms": 0}
    image_retrieved = False
    error_msg = None

    try:
        model_name = ""
        try:
            model_name = create_generation_llm().model_name
        except Exception:
            pass

        # --- Greeting path (no retrieval, no tool) ---
        if _is_greeting(question):
            elapsed = time.time() - start_time
            routing_decision = "greeting"
            logger.info(f"Routing: GREETING — {question[:60]}")
            answer = _build_greeting_response(question)

            log_query(
                query=question,
                routing="greeting",
                answer_length=len(answer),
                llm_data={"model": model_name, "prompt_tokens": 0, "completion_tokens": 0,
                           "total_tokens": 0, "estimated_cost_usd": 0, "latency_ms": 0,
                           "success": True, "error": None},
                total_latency_ms=round(elapsed * 1000, 1),
                prompt_chars=len(question),
                session_metrics=session_metrics,
            )

            return {
                "answer": answer,
                "sources": [],
                "latency_seconds": round(elapsed, 2),
                "chunk_count": 0,
                "routing": routing_decision,
            }

        # --- Retrieval (timed) ---
        retrieval_start = time.time()
        retrieved_docs = retrieve(question, top_k=top_k, section_filter=section_filter)
        retrieval_ms = (time.time() - retrieval_start) * 1000

        sources = _format_sources_from_docs(retrieved_docs)
        context = _build_context(retrieved_docs)
        history_messages = format_chat_history(chat_history)

        # Build retrieval metrics
        top_score = 0
        sections = []
        for doc in retrieved_docs:
            s = doc.metadata.get("score", 0)
            if isinstance(s, (int, float)) and s > top_score:
                top_score = s
            sec = doc.metadata.get("source", "")
            if sec and sec not in sections:
                sections.append(sec)
        retrieval_data = {
            "time_ms": round(retrieval_ms, 1),
            "chunk_count": len(retrieved_docs),
            "top_score": round(top_score, 4),
            "sections": sections[:10],
        }

        # --- Build messages ---
        system_msg = SystemMessage(content=SYSTEM_PROMPT)
        messages = [system_msg]
        messages.extend(history_messages)
        messages.append(HumanMessage(content=f"Question: {question}\n\nContext:\n{context}"))

        prompt_chars = sum(len(m.content) for m in messages if hasattr(m, "content"))

        # --- Call LLM with tools (timed) ---
        llm = create_generation_llm()
        tool_schemas = get_tool_schemas_for_llm()
        llm_with_tools = llm.bind_tools(tool_schemas)

        llm_start = time.time()
        response = llm_with_tools.invoke(messages)
        llm_ms = (time.time() - llm_start) * 1000

        tokens = _extract_token_usage(response)
        cost = 0
        try:
            from src.observability import estimate_cost
            cost = estimate_cost(model_name, tokens["prompt_tokens"], tokens["completion_tokens"])
        except Exception:
            pass

        llm_data = {
            "model": model_name,
            "prompt_tokens": tokens["prompt_tokens"],
            "completion_tokens": tokens["completion_tokens"],
            "total_tokens": tokens["total_tokens"],
            "estimated_cost_usd": cost,
            "latency_ms": round(llm_ms, 1),
            "success": True,
            "error": None,
        }

        # --- Check for tool calls ---
        if response.tool_calls:
            tool_calls = response.tool_calls
            routing_decision = "tool"
            logger.info(f"Routing: TOOL — {len(tool_calls)} tool call(s): {[tc['name'] for tc in tool_calls]}")

            # Execute all tool calls (timed)
            tool_results = []
            tool_calls_log = []
            tool_total_start = time.time()

            for tc in tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]
                tc_start = time.time()
                result_str = execute_tool(tool_name, tool_args)
                tc_ms = (time.time() - tc_start) * 1000

                tool_results.append({
                    "tool_call_id": tc["id"],
                    "name": tool_name,
                    "result": result_str,
                })

                # Check if tool returned an error
                tool_success = True
                tool_err = None
                try:
                    tool_result_obj = json.loads(result_str)
                    if tool_result_obj.get("error"):
                        tool_success = False
                        tool_err = tool_result_obj.get("message", "")
                except Exception:
                    pass

                tool_calls_log.append({
                    "name": tool_name,
                    "execution_time_ms": round(tc_ms, 1),
                    "success": tool_success,
                    "error": tool_err,
                })

            tool_total_ms = (time.time() - tool_total_start) * 1000
            tool_data = {
                "calls": tool_calls_log,
                "total_time_ms": round(tool_total_ms, 1),
            }

            # Add the assistant message with tool calls
            messages.append(response)

            # Add tool result messages
            for tr in tool_results:
                messages.append(ToolMessage(
                    content=tr["result"],
                    tool_call_id=tr["tool_call_id"],
                ))

            # Get final answer incorporating tool results (timed)
            final_llm_start = time.time()
            final_response = llm.invoke(messages)
            final_llm_ms = (time.time() - final_llm_start) * 1000

            final_tokens = _extract_token_usage(final_response)
            tokens["prompt_tokens"] += final_tokens["prompt_tokens"]
            tokens["completion_tokens"] += final_tokens["completion_tokens"]
            tokens["total_tokens"] += final_tokens["total_tokens"]
            llm_data["latency_ms"] = round(llm_ms + final_llm_ms, 1)
            llm_data["prompt_tokens"] = tokens["prompt_tokens"]
            llm_data["completion_tokens"] = tokens["completion_tokens"]
            llm_data["total_tokens"] = tokens["total_tokens"]

            try:
                from src.observability import estimate_cost
                llm_data["estimated_cost_usd"] = estimate_cost(
                    model_name, tokens["prompt_tokens"], tokens["completion_tokens"]
                )
            except Exception:
                pass

            answer = final_response.content
        else:
            # --- Normal RAG response (no tool) ---
            routing_decision = "rag"
            logger.info(f"Routing: RAG — {question[:60]}")
            answer = response.content

        elapsed = time.time() - start_time
        logger.info(f"Response in {elapsed:.2f}s (routing={routing_decision})")

        # --- Log to observability ---
        log_query(
            query=question,
            routing=routing_decision,
            answer_length=len(answer),
            retrieval_data=retrieval_data,
            llm_data=llm_data,
            tool_data=tool_data,
            image_retrieved=image_retrieved,
            total_latency_ms=round(elapsed * 1000, 1),
            prompt_chars=prompt_chars,
            session_metrics=session_metrics,
        )

        return {
            "answer": answer,
            "sources": sources,
            "latency_seconds": round(elapsed, 2),
            "chunk_count": len(retrieved_docs),
            "routing": routing_decision,
        }

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = str(e)
        logger.error(f"Error: {error_msg}")

        llm_data["success"] = False
        llm_data["error"] = error_msg

        log_query(
            query=question,
            routing="error",
            answer_length=0,
            retrieval_data=retrieval_data,
            llm_data=llm_data,
            tool_data=tool_data,
            error=error_msg,
            total_latency_ms=round(elapsed * 1000, 1),
            prompt_chars=len(question),
            session_metrics=session_metrics,
        )

        return {
            "answer": "I'm sorry, an error occurred while processing your question.",
            "sources": [],
            "latency_seconds": round(elapsed, 2),
            "chunk_count": 0,
            "routing": "error",
            "error": error_msg,
        }
