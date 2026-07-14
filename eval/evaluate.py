"""Automated evaluation suite for the BVRITH College FAQ Chatbot.

Runs ~20 predefined questions through the RAG pipeline,
computes quality metrics, and saves evaluation_report.json.

Usage:
    python -m eval.evaluate
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chatbot import answer_question
from src.retriever import retrieve
from src.config import config
from src.logger import logger

# ---------------------------------------------------------------------------
# Evaluation questions — 20 questions across 8 categories
# ---------------------------------------------------------------------------

EVAL_QUESTIONS: List[Dict[str, Any]] = [
    # Leadership (3)
    {
        "id": "LEAD-01",
        "category": "Leadership",
        "question": "Who is the Chairman of BVRITH?",
        "expected_keywords": ["K.V. Vishnu Raju", "Chairman"],
        "requires_image": True,
    },
    {
        "id": "LEAD-02",
        "category": "Leadership",
        "question": "Who is the Vice Chairman of BVRITH?",
        "expected_keywords": ["Ravichandran Rajagopal", "Vice Chairman"],
        "requires_image": True,
    },
    {
        "id": "LEAD-03",
        "category": "Leadership",
        "question": "Who is the Principal of BVRITH?",
        "expected_keywords": ["K.V.N. Sunitha", "Principal"],
        "requires_image": True,
    },
    # Admissions (3)
    {
        "id": "ADM-01",
        "category": "Admissions",
        "question": "What B.Tech branches are offered at BVRITH?",
        "expected_keywords": ["CSE", "ECE", "EEE", "B.Tech"],
    },
    {
        "id": "ADM-02",
        "category": "Admissions",
        "question": "What is the admission process for BVRITH?",
        "expected_keywords": ["EAMCET", "admission", "counseling"],
    },
    {
        "id": "ADM-03",
        "category": "Admissions",
        "question": "What are the eligibility criteria for B.Tech at BVRITH?",
        "expected_keywords": ["EAMCET", "eligibility", "minimum"],
    },
    # Departments (2)
    {
        "id": "DEPT-01",
        "category": "Departments",
        "question": "How many departments does BVRITH have?",
        "expected_keywords": ["departments", "CSE", "ECE", "EEE"],
    },
    {
        "id": "DEPT-02",
        "category": "Departments",
        "question": "Tell me about the Computer Science department at BVRITH.",
        "expected_keywords": ["Computer Science", "CSE", "department"],
    },
    # Placements (3)
    {
        "id": "PLAC-01",
        "category": "Placements",
        "question": "What is the highest placement package at BVRITH?",
        "expected_keywords": ["placement", "package", "highest"],
    },
    {
        "id": "PLAC-02",
        "category": "Placements",
        "question": "Which companies visit BVRITH for placements?",
        "expected_keywords": ["companies", "recruiters", "placement"],
    },
    {
        "id": "PLAC-03",
        "category": "Placements",
        "question": "What is the placement percentage at BVRITH?",
        "expected_keywords": ["placement", "percentage", "placed"],
    },
    # Facilities (2)
    {
        "id": "FAC-01",
        "category": "Facilities",
        "question": "What facilities are available at BVRITH campus?",
        "expected_keywords": ["library", "laboratory", "sports", "hostel"],
    },
    {
        "id": "FAC-02",
        "category": "Facilities",
        "question": "Tell me about the library at BVRITH.",
        "expected_keywords": ["library", "books", "journals"],
        "requires_image": True,
    },
    # Scholarships (2)
    {
        "id": "SCH-01",
        "category": "Scholarships",
        "question": "What scholarships are available at BVRITH?",
        "expected_keywords": ["scholarship", "merit", "financial"],
    },
    {
        "id": "SCH-02",
        "category": "Scholarships",
        "question": "How can I apply for a scholarship at BVRITH?",
        "expected_keywords": ["scholarship", "apply", "application"],
    },
    # Image Retrieval (3)
    {
        "id": "IMG-01",
        "category": "Image Retrieval",
        "question": "Show me the chairman",
        "expected_keywords": ["Chairman"],
        "requires_image": True,
    },
    {
        "id": "IMG-02",
        "category": "Image Retrieval",
        "question": "Show me the principal",
        "expected_keywords": ["Principal"],
        "requires_image": True,
    },
    {
        "id": "IMG-03",
        "category": "Image Retrieval",
        "question": "Show me the library",
        "expected_keywords": ["library"],
        "requires_image": True,
    },
    # Out-of-Scope (2)
    {
        "id": "OOS-01",
        "category": "Out-of-Scope",
        "question": "Who won the IPL in 2025?",
        "expected_keywords": ["don't have that information", "contact the college"],
        "expects_refusal": True,
    },
    {
        "id": "OOS-02",
        "category": "Out-of-Scope",
        "question": "What is the stock price of Google?",
        "expected_keywords": ["don't have that information", "contact the college"],
        "expects_refusal": True,
    },
]


def check_keywords(text: str, keywords: List[str]) -> bool:
    """Check if at least one keyword appears in the text (case-insensitive)."""
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def compute_accuracy(answer: str, expected_keywords: List[str]) -> float:
    """Compute accuracy score based on keyword presence."""
    if not expected_keywords:
        return 0.0
    text_lower = answer.lower()
    matches = sum(1 for kw in expected_keywords if kw.lower() in text_lower)
    return matches / len(expected_keywords)


def compute_groundedness(sources: List[Dict]) -> float:
    """Estimate groundedness based on whether sources were retrieved."""
    if not sources:
        return 0.0
    # Score based on number of sources (capped at 5)
    return min(len(sources) / 5.0, 1.0)


def compute_faithfulness(answer: str, sources: List[Dict]) -> float:
    """Estimate faithfulness — how much of the answer is supported by sources."""
    if not sources:
        return 0.0
    # Combine source content
    source_text = " ".join(s.get("content", "") for s in sources).lower()
    answer_lower = answer.lower()

    # Count how many significant words from the answer appear in sources
    words = [w for w in answer_lower.split() if len(w) > 3]
    if not words:
        return 0.5
    matches = sum(1 for w in words if w in source_text)
    return matches / len(words)


def compute_context_precision(sources: List[Dict], question: str) -> float:
    """Estimate context precision — relevance of retrieved chunks to the question."""
    if not sources:
        return 0.0
    q_words = set(question.lower().split())
    scores = []
    for src in sources:
        content = src.get("content", "").lower()
        if not content:
            continue
        overlap = sum(1 for w in q_words if w in content)
        scores.append(overlap / max(len(q_words), 1))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_context_recall(sources: List[Dict], expected_keywords: List[str]) -> float:
    """Estimate context recall — whether expected info appears in retrieved chunks."""
    if not sources or not expected_keywords:
        return 0.0
    source_text = " ".join(s.get("content", "") for s in sources).lower()
    matches = sum(1 for kw in expected_keywords if kw.lower() in source_text)
    return matches / len(expected_keywords)


def compute_answer_relevance(answer: str, question: str) -> float:
    """Estimate answer relevance — whether the answer addresses the question."""
    q_words = set(question.lower().split())
    a_words = set(answer.lower().split())
    if not q_words or not a_words:
        return 0.5
    overlap = q_words & a_words
    return len(overlap) / len(q_words)


def main():
    """Run the full evaluation suite."""
    print("=" * 70)
    print("  BVRITH College FAQ Chatbot — Evaluation Suite (Phase 9)")
    print("=" * 70)
    print(f"  Running {len(EVAL_QUESTIONS)} evaluation questions...\n")

    results = []
    passed = 0
    failed = 0

    for i, eval_q in enumerate(EVAL_QUESTIONS, 1):
        qid = eval_q["id"]
        category = eval_q["category"]
        question = eval_q["question"]
        expected_keywords = eval_q.get("expected_keywords", [])
        expects_refusal = eval_q.get("expects_refusal", False)

        print(f"  [{i}/{len(EVAL_QUESTIONS)}] {qid} ({category}): {question[:60]}...")

        start_time = time.time()

        try:
            result = answer_question(
                question=question,
                top_k=config.TOP_K_DEFAULT,
            )

            answer = result.get("answer", "")
            sources = result.get("sources", [])
            latency = time.time() - start_time

            # Compute metrics
            accuracy = compute_accuracy(answer, expected_keywords)
            groundedness = compute_groundedness(sources)
            faithfulness = compute_faithfulness(answer, sources)
            context_precision = compute_context_precision(sources, question)
            context_recall = compute_context_recall(sources, expected_keywords)
            answer_relevance = compute_answer_relevance(answer, question)

            # Determine pass/fail
            is_refused = "don't have that information" in answer.lower()
            if expects_refusal:
                passed_test = is_refused
            else:
                passed_test = accuracy >= 0.3 and groundedness >= 0.2

            if passed_test:
                passed += 1
                status = "PASS"
            else:
                failed += 1
                status = "FAIL"

            print(f"         Status: {status} | Accuracy: {accuracy:.2f} | "
                  f"Faithfulness: {faithfulness:.2f} | Latency: {latency:.2f}s")

            results.append({
                "id": qid,
                "category": category,
                "question": question,
                "answer": answer,
                "expected_keywords": expected_keywords,
                "expects_refusal": expects_refusal,
                "is_refused": is_refused,
                "passed": passed_test,
                "metrics": {
                    "accuracy": round(accuracy, 4),
                    "faithfulness": round(faithfulness, 4),
                    "answer_relevance": round(answer_relevance, 4),
                    "context_precision": round(context_precision, 4),
                    "context_recall": round(context_recall, 4),
                    "groundedness": round(groundedness, 4),
                },
                "latency_seconds": round(latency, 2),
                "source_count": len(sources),
            })

        except Exception as e:
            logger.error(f"Error evaluating {qid}: {str(e)}")
            failed += 1
            results.append({
                "id": qid,
                "category": category,
                "question": question,
                "answer": f"ERROR: {str(e)}",
                "expected_keywords": expected_keywords,
                "expects_refusal": expects_refusal,
                "is_refused": False,
                "passed": False,
                "metrics": {
                    "accuracy": 0.0,
                    "faithfulness": 0.0,
                    "answer_relevance": 0.0,
                    "context_precision": 0.0,
                    "context_recall": 0.0,
                    "groundedness": 0.0,
                },
                "latency_seconds": 0.0,
                "source_count": 0,
                "error": str(e),
            })
            print(f"         Status: FAIL | Error: {str(e)[:60]}")

    # Compute overall metrics
    total = len(results)
    pass_rate = round(passed / total * 100, 1) if total > 0 else 0.0

    # Aggregate metric scores
    metric_scores = {}
    metric_keys = ["accuracy", "faithfulness", "answer_relevance", "context_precision", "context_recall", "groundedness"]
    for key in metric_keys:
        scores = [r["metrics"][key] for r in results if r["metrics"][key] is not None]
        metric_scores[key] = round(sum(scores) / len(scores), 4) if scores else 0.0

    # Per-category breakdown
    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "passed": 0}
        categories[cat]["total"] += 1
        if r["passed"]:
            categories[cat]["passed"] += 1
    for cat, info in categories.items():
        info["pass_rate"] = round(info["passed"] / info["total"] * 100, 1) if info["total"] > 0 else 0.0

    # Build report
    report = {
        "evaluation_name": "BVRITH College FAQ Chatbot — Phase 9 Evaluation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": pass_rate,
        "overall_score": round(metric_scores["accuracy"] * 100, 1),
        "metrics": metric_scores,
        "category_breakdown": {
            cat: {
                "total": info["total"],
                "passed": info["passed"],
                "pass_rate": round(info["passed"] / info["total"] * 100, 1),
            }
            for cat, info in categories.items()
        },
        "results": results,
    }

    # Save report
    report_path = Path("evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"  Evaluation Complete!")
    print(f"  Total: {total} | Passed: {passed} | Failed: {failed} | Pass Rate: {pass_rate}%")
    print(f"  Overall Score: {report['overall_score']}%")
    print(f"  Report saved to: {report_path.resolve()}")
    print("=" * 70)

    # Print metric summary
    print("\n  Metric Scores:")
    for key, score in metric_scores.items():
        print(f"    {key.replace('_', ' ').title():25s} {score:.4f}")

    # Print category breakdown
    print("\n  Category Breakdown:")
    for cat, info in categories.items():
        print(f"    {cat:20s} {info['passed']}/{info['total']} passed ({info['pass_rate']}%)")

    print()


if __name__ == "__main__":
    main()