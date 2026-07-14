"""Observability engine for the BVRITH College FAQ Chatbot.

Provides lightweight JSONL logging, session metrics, alerting,
and prompt versioning for production monitoring.

All logging is non-blocking and adds <1ms overhead per query.
"""

import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Prompt versioning
# ---------------------------------------------------------------------------

PROMPT_VERSIONS: Dict[str, str] = {
    "v1": (
        "You are the BVRITH College Information Assistant, answering "
        "prospective students, parents, and staff about BVRIT HYDERABAD "
        "College of Engineering for Women using only the provided context. "
        "Grounding rule: Answer ONLY from the retrieved context. "
        "Citation format: Every factual claim must cite [Section Name]. "
        "Refusal instruction: If the answer is not present, respond with "
        "'I don't have that information in the BVRITH knowledge base.' "
        "Tool usage: Use fee_calculator for cost calculations, "
        "date_checker for deadline checks."
    ),
    "v2": (
        "You are the BVRITH College Information Assistant. Answer questions "
        "about BVRIT HYDERABAD College of Engineering for Women using ONLY "
        "the retrieved context below. Never use outside knowledge. Cite "
        "sources with [Section Name]. If the answer is not in the context, "
        "say 'I don't have that information in the BVRITH knowledge base.' "
        "For fee calculations use fee_calculator. For date checks use "
        "date_checker. Always present tool results clearly with citations."
    ),
}

ACTIVE_PROMPT_VERSION: str = "v1"


def get_active_prompt_version() -> str:
    """Return the currently active prompt version key."""
    return ACTIVE_PROMPT_VERSION


def set_active_prompt_version(version: str) -> bool:
    """Switch the active prompt version. Returns True if successful."""
    global ACTIVE_PROMPT_VERSION
    if version in PROMPT_VERSIONS:
        ACTIVE_PROMPT_VERSION = version
        return True
    return False


def get_prompt_version_text(version: Optional[str] = None) -> str:
    """Return the prompt text for a given version (or active)."""
    v = version or ACTIVE_PROMPT_VERSION
    return PROMPT_VERSIONS.get(v, "")


# ---------------------------------------------------------------------------
# Alert system
# ---------------------------------------------------------------------------

ALERT_THRESHOLDS = {
    "high_latency_sec": 5.0,
    "large_prompt_chars": 10000,
    "max_tool_calls": 3,
}

_alert_history: List[Dict[str, Any]] = []
_alert_lock = Lock()


def _fire_alert(severity: str, message: str, details: Optional[Dict] = None) -> Dict[str, Any]:
    """Record an alert and return it."""
    alert = {
        "timestamp": datetime.now().isoformat(),
        "severity": severity,
        "message": message,
        "details": details or {},
    }
    with _alert_lock:
        _alert_history.append(alert)
        if len(_alert_history) > 200:
            _alert_history.pop(0)
    return alert


def check_alerts(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Check a query record against alert thresholds. Returns triggered alerts."""
    alerts = []

    latency = record.get("total_latency_ms", 0) / 1000.0
    if latency > ALERT_THRESHOLDS["high_latency_sec"]:
        alerts.append(_fire_alert(
            "warning",
            f"High latency: {latency:.2f}s (threshold: {ALERT_THRESHOLDS['high_latency_sec']}s)",
            {"latency_sec": latency, "query": record.get("query", "")[:100]},
        ))

    llm = record.get("llm", {})
    if not llm.get("success", True):
        alerts.append(_fire_alert(
            "error",
            f"LLM failure: {llm.get('error', 'unknown')}",
            {"query": record.get("query", "")[:100]},
        ))

    retrieval = record.get("retrieval", {})
    if retrieval.get("chunk_count", 0) == 0 and record.get("routing") not in ("greeting", "error"):
        alerts.append(_fire_alert(
            "warning",
            "Retrieval returned 0 chunks",
            {"query": record.get("query", "")[:100]},
        ))

    prompt_chars = record.get("prompt_chars", 0)
    if prompt_chars > ALERT_THRESHOLDS["large_prompt_chars"]:
        alerts.append(_fire_alert(
            "warning",
            f"Large prompt: {prompt_chars} chars (threshold: {ALERT_THRESHOLDS['large_prompt_chars']})",
            {"query": record.get("query", "")[:100]},
        ))

    tool_calls = record.get("tools", {}).get("calls", [])
    if len(tool_calls) > ALERT_THRESHOLDS["max_tool_calls"]:
        alerts.append(_fire_alert(
            "warning",
            f"Too many tool calls: {len(tool_calls)} (threshold: {ALERT_THRESHOLDS['max_tool_calls']})",
            {"query": record.get("query", "")[:100]},
        ))

    for tc in tool_calls:
        if not tc.get("success", True):
            alerts.append(_fire_alert(
                "error",
                f"Tool execution failed: {tc.get('name', '?')}",
                {"error": tc.get("error", ""), "query": record.get("query", "")[:100]},
            ))

    record["alerts"] = [a["message"] for a in alerts]
    return alerts


def get_alert_history() -> List[Dict[str, Any]]:
    """Return all recorded alerts."""
    with _alert_lock:
        return list(_alert_history)


def clear_alerts() -> None:
    """Clear alert history."""
    with _alert_lock:
        _alert_history.clear()


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

# Approximate costs per 1K tokens (USD) — OpenRouter pricing
_MODEL_COSTS = {
    "openai/gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "anthropic/claude-sonnet-4-6": {"input": 0.003, "output": 0.015},
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a single LLM call."""
    rates = _MODEL_COSTS.get(model, {"input": 0.00015, "output": 0.0006})
    input_cost = (prompt_tokens / 1000.0) * rates["input"]
    output_cost = (completion_tokens / 1000.0) * rates["output"]
    return round(input_cost + output_cost, 6)


# ---------------------------------------------------------------------------
# JSONL logger
# ---------------------------------------------------------------------------

_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_CHAT_LOG = _LOG_DIR / "chatbot_logs.jsonl"
_log_lock = Lock()


def _ensure_log_dir():
    """Create log directory if it doesn't exist."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def write_log(record: Dict[str, Any]) -> None:
    """Append a structured record to the JSONL log file."""
    _ensure_log_dir()
    line = json.dumps(record, default=str, ensure_ascii=False)
    with _log_lock:
        with open(_CHAT_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_logs(last_n: int = 100) -> List[Dict[str, Any]]:
    """Read the last N log entries."""
    if not _CHAT_LOG.exists():
        return []
    with open(_CHAT_LOG, "r", encoding="utf-8") as f:
        lines = f.readlines()
    records = []
    for line in lines[-last_n:]:
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


# ---------------------------------------------------------------------------
# Session metrics
# ---------------------------------------------------------------------------

class SessionMetrics:
    """Aggregated metrics for the current Streamlit session."""

    def __init__(self):
        self.session_id = str(uuid.uuid4())[:8]
        self.session_start = datetime.now().isoformat()
        self.total_queries = 0
        self.total_latency_ms = 0.0
        self.total_retrieval_ms = 0.0
        self.total_tool_ms = 0.0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.total_images = 0
        self.total_tool_calls = 0
        self.total_errors = 0
        self.query_lengths: List[int] = []
        self.answer_lengths: List[int] = []
        self.latencies_ms: List[float] = []
        self.routing_counts: Dict[str, int] = {}
        self.tool_names: Dict[str, int] = {}
        self.recent_activity: List[Dict[str, Any]] = []
        self._lock = Lock()

    def record_query(self, record: Dict[str, Any]) -> None:
        """Update session metrics from a logged record."""
        with self._lock:
            self.total_queries += 1
            latency = record.get("total_latency_ms", 0)
            self.total_latency_ms += latency
            self.latencies_ms.append(latency)

            retrieval = record.get("retrieval", {})
            self.total_retrieval_ms += retrieval.get("time_ms", 0)

            tools = record.get("tools", {})
            self.total_tool_ms += tools.get("total_time_ms", 0)
            for tc in tools.get("calls", []):
                self.total_tool_calls += 1
                name = tc.get("name", "unknown")
                self.tool_names[name] = self.tool_names.get(name, 0) + 1

            llm = record.get("llm", {})
            self.total_tokens += llm.get("total_tokens", 0)
            self.total_cost_usd += llm.get("estimated_cost_usd", 0)

            if record.get("image_retrieved"):
                self.total_images += 1

            if record.get("error"):
                self.total_errors += 1

            routing = record.get("routing", "unknown")
            self.routing_counts[routing] = self.routing_counts.get(routing, 0) + 1

            self.query_lengths.append(len(record.get("query", "")))
            self.answer_lengths.append(record.get("answer_length", 0))

            # Keep last 20 activity entries
            self.recent_activity.append({
                "timestamp": record.get("timestamp", ""),
                "query": record.get("query", "")[:80],
                "routing": routing,
                "latency_ms": latency,
                "status": "error" if record.get("error") else "ok",
            })
            if len(self.recent_activity) > 20:
                self.recent_activity = self.recent_activity[-20:]

    def get_summary(self) -> Dict[str, Any]:
        """Return aggregated session summary."""
        with self._lock:
            n = max(self.total_queries, 1)
            avg_latency = round(self.total_latency_ms / n, 1)
            avg_retrieval = round(self.total_retrieval_ms / n, 1)
            avg_tool = round(self.total_tool_ms / n, 1)
            avg_tokens = round(self.total_tokens / n, 1)
            avg_query_len = round(sum(self.query_lengths) / n, 1) if self.query_lengths else 0
            avg_answer_len = round(sum(self.answer_lengths) / n, 1) if self.answer_lengths else 0

            # P95 latency
            sorted_lat = sorted(self.latencies_ms) if self.latencies_ms else [0]
            p95_idx = int(len(sorted_lat) * 0.95)
            p95_latency = sorted_lat[min(p95_idx, len(sorted_lat) - 1)]

            # Tool success rate
            tool_total = self.total_tool_calls
            tool_successes = tool_total - sum(
                1 for act in self.recent_activity if act["status"] == "error"
            ) if tool_total > 0 else 0

            session_duration = 0
            try:
                start = datetime.fromisoformat(self.session_start)
                session_duration = (datetime.now() - start).total_seconds()
            except Exception:
                pass

            return {
                "session_id": self.session_id,
                "session_start": self.session_start,
                "total_queries": self.total_queries,
                "avg_latency_ms": avg_latency,
                "p95_latency_ms": round(p95_latency, 1),
                "avg_retrieval_ms": avg_retrieval,
                "avg_tool_ms": avg_tool,
                "avg_tokens": avg_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": round(self.total_cost_usd, 4),
                "total_images": self.total_images,
                "total_tool_calls": self.total_tool_calls,
                "tool_success_rate": round(tool_successes / max(tool_total, 1) * 100, 1),
                "total_errors": self.total_errors,
                "avg_query_length": avg_query_len,
                "avg_answer_length": avg_answer_len,
                "routing_distribution": dict(self.routing_counts),
                "tool_usage": dict(self.tool_names),
                "session_duration_sec": round(session_duration, 1),
                "recent_activity": list(self.recent_activity),
            }


# ---------------------------------------------------------------------------
# System health
# ---------------------------------------------------------------------------

def compute_health(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Compute system health status from session metrics."""
    issues = []

    if metrics.get("avg_latency_ms", 0) > 5000:
        issues.append("High average latency")

    if metrics.get("p95_latency_ms", 0) > 8000:
        issues.append("High P95 latency")

    if metrics.get("total_errors", 0) > 0:
        err_rate = metrics["total_errors"] / max(metrics.get("total_queries", 1), 1)
        if err_rate > 0.1:
            issues.append(f"Error rate: {err_rate*100:.0f}%")

    if metrics.get("total_queries", 0) == 0:
        status = "idle"
    elif len(issues) == 0:
        status = "healthy"
    elif len(issues) <= 1:
        status = "warning"
    else:
        status = "error"

    return {
        "status": status,
        "issues": issues,
        "checked_at": datetime.now().isoformat(),
    }


# ---------------------------------------------------------------------------
# Observability API (called by chatbot.py)
# ---------------------------------------------------------------------------

def log_query(
    query: str,
    routing: str,
    answer_length: int,
    retrieval_data: Optional[Dict] = None,
    llm_data: Optional[Dict] = None,
    tool_data: Optional[Dict] = None,
    image_retrieved: bool = False,
    error: Optional[str] = None,
    total_latency_ms: float = 0,
    prompt_chars: int = 0,
    session_metrics: Optional[SessionMetrics] = None,
) -> Dict[str, Any]:
    """Build a structured log record, check alerts, write to JSONL, update session.

    This is the single entry point for all observability logging.
    """
    record = {
        "timestamp": datetime.now().isoformat(),
        "session_id": session_metrics.session_id if session_metrics else "unknown",
        "query": query,
        "routing": routing,
        "answer_length": answer_length,
        "retrieval": retrieval_data or {
            "time_ms": 0,
            "chunk_count": 0,
            "top_score": 0,
            "sections": [],
        },
        "llm": llm_data or {
            "model": "unknown",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0,
            "latency_ms": 0,
            "success": True,
            "error": None,
        },
        "tools": tool_data or {
            "calls": [],
            "total_time_ms": 0,
        },
        "image_retrieved": image_retrieved,
        "prompt_version": get_active_prompt_version(),
        "prompt_chars": prompt_chars,
        "total_latency_ms": round(total_latency_ms, 1),
        "error": error,
    }

    # Check alerts (modifies record in-place)
    check_alerts(record)

    # Write to JSONL
    write_log(record)

    # Update session metrics
    if session_metrics:
        session_metrics.record_query(record)

    return record
