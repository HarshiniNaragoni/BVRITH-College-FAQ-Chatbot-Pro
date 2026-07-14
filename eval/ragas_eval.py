"""RAGAS-style evaluation using the project's own LLM as the judge.

Computes official RAGAS metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall

Uses the existing OpenRouter LLM client to score responses,
so it's compatible with the project's architecture and doesn't
require the broken RAGAS package imports.

Usage:
    python -m eval.ragas_eval
"""

import json
import sys
import time
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage

from src.chatbot import answer_question
from src.config import config
from src.logger import logger
from src.llm_clients import create_judge_llm

# ---------------------------------------------------------------------------
# Evaluation questions — same 20 questions as Phase 9
# ---------------------------------------------------------------------------

EVAL_QUESTIONS: List[Dict[str, Any]] = [
    {"id": "LEAD-01", "category": "Leadership", "question": "Who is the Chairman of BVRITH?", "expected_keywords": ["K.V. Vishnu Raju", "Chairman"]},
    {"id": "LEAD-02", "category": "Leadership", "question": "Who is the Vice Chairman of BVRITH?", "expected_keywords": ["Ravichandran Rajagopal", "Vice Chairman"]},
    {"id": "LEAD-03", "category": "Leadership", "question": "Who is the Principal of BVRITH?", "expected_keywords": ["K.V.N. Sunitha", "Principal"]},
    {"id": "ADM-01", "category": "Admissions", "question": "What B.Tech branches are offered at BVRITH?", "expected_keywords": ["CSE", "ECE", "EEE", "B.Tech"]},
    {"id": "ADM-02", "category": "Admissions", "question": "What is the admission process for BVRITH?", "expected_keywords": ["EAMCET", "admission", "counseling"]},
    {"id": "ADM-03", "category": "Admissions", "question": "What are the eligibility criteria for B.Tech at BVRITH?", "expected_keywords": ["EAMCET", "eligibility", "minimum"]},
    {"id": "DEPT-01", "category": "Departments", "question": "How many departments does BVRITH have?", "expected_keywords": ["departments", "CSE", "ECE", "EEE"]},
    {"id": "DEPT-02", "category": "Departments", "question": "Tell me about the Computer Science department at BVRITH.", "expected_keywords": ["Computer Science", "CSE", "department"]},
    {"id": "PLAC-01", "category": "Placements", "question": "What is the highest placement package at BVRITH?", "expected_keywords": ["placement", "package", "highest"]},
    {"id": "PLAC-02", "category": "Placements", "question": "Which companies visit BVRITH for placements?", "expected_keywords": ["companies", "recruiters", "placement"]},
    {"id": "PLAC-03", "category": "Placements", "question": "What is the placement percentage at BVRITH?", "expected_keywords": ["placement", "percentage", "placed"]},
    {"id": "FAC-01", "category": "Facilities", "question": "What facilities are available at BVRITH campus?", "expected_keywords": ["library", "laboratory", "sports", "hostel"]},
    {"id": "FAC-02", "category": "Facilities", "question": "Tell me about the library at BVRITH.", "expected_keywords": ["library", "books", "journals"]},
    {"id": "SCH-01", "category": "Scholarships", "question": "What scholarships are available at BVRITH?", "expected_keywords": ["scholarship", "merit", "financial"]},
    {"id": "SCH-02", "category": "Scholarships", "question": "How can I apply for a scholarship at BVRITH?", "expected_keywords": ["scholarship", "apply", "application"]},
    {"id": "IMG-01", "category": "Image Retrieval", "question": "Show me the chairman", "expected_keywords": ["Chairman"]},
    {"id": "IMG-02", "category": "Image Retrieval", "question": "Show me the principal", "expected_keywords": ["Principal"]},
    {"id": "IMG-03", "category": "Image Retrieval", "question": "Show me the library", "expected_keywords": ["library"]},
    {"id": "OOS-01", "category": "Out-of-Scope", "question": "Who won the IPL in 2025?", "expected_keywords": ["don't have that information", "contact the college"], "expects_refusal": True},
    {"id": "OOS-02", "category": "Out-of-Scope", "question": "What is the stock price of Google?", "expected_keywords": ["don't have that information", "contact the college"], "expects_refusal": True},
]


def call_llm(prompt: str, temperature: float = 0.0) -> str:
    """Call the project's judge LLM (Claude Sonnet via OpenRouter) to score."""
    try:
        llm = create_judge_llm()
        system = SystemMessage(
            content="You are an impartial evaluator of RAG system outputs. "
                    "Respond only with the requested score or answer."
        )
        human = HumanMessage(content=prompt)
        response = llm.invoke([system, human])
        return response.content.strip()
    except Exception as e:
        logger.error(f"LLM judge call failed: {e}")
        return "0.0"


def extract_score(text: str) -> float:
    """Extract a numeric score from LLM output."""
    import re
    # Look for patterns like "0.8", "Score: 0.8", Rating: 4/5, etc.
    patterns = [
        r'(\d+\.?\d*)\s*/\s*5',
        r'(\d+\.?\d*)\s*/\s*10',
        r'\bscore\s*[:\s]*(\d+\.?\d*)',
        r'\brating\s*[:\s]*(\d+\.?\d*)',
        r'^(\d+\.?\d*)$',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if '5' in pat:
                val /= 5.0
            elif '10' in pat:
                val /= 10.0
            return min(max(val, 0.0), 1.0)
    return 0.0


# ===========================================================================
# RAGAS Metric Implementations (LLM-as-judge)
# ===========================================================================

def score_faithfulness(answer: str, contexts: List[str]) -> float:
    """Faithfulness: whether the answer is supported by the retrieved contexts."""
    if not contexts:
        return 0.0
    ctx_combined = "\n\n".join(contexts[:3])[:2000]
    prompt = (
        f"Given the following context and answer, rate the faithfulness of the answer "
        f"(how well it is supported by the context) on a scale of 0 to 1.\n\n"
        f"Context:\n{ctx_combined}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Faithfulness score (0.0 to 1.0):"
    )
    result = call_llm(prompt)
    return extract_score(result)


def score_answer_relevancy(question: str, answer: str) -> float:
    """Answer Relevancy: whether the answer directly addresses the question."""
    prompt = (
        f"Rate how relevant this answer is to the given question on a scale of 0 to 1.\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        f"Relevancy score (0.0 to 1.0):"
    )
    result = call_llm(prompt)
    return extract_score(result)


def score_context_precision(question: str, contexts: List[str]) -> float:
    """Context Precision: whether retrieved contexts are relevant to the question."""
    if not contexts:
        return 0.0
    scores = []
    for i, ctx in enumerate(contexts[:5]):
        prompt = (
            f"Rate how relevant this context chunk is to the question on a scale of 0 to 1.\n\n"
            f"Question: {question}\n\n"
            f"Context chunk {i+1}:\n{ctx[:800]}\n\n"
            f"Relevance score (0.0 to 1.0):"
        )
        result = call_llm(prompt)
        scores.append(extract_score(result))
    return sum(scores) / len(scores) if scores else 0.0


def score_context_recall(contexts: List[str], expected_keywords: List[str]) -> float:
    """Context Recall: whether retrieved contexts contain expected information."""
    if not contexts or not expected_keywords:
        return 0.0
    combined = " ".join(contexts).lower()
    matches = sum(1 for kw in expected_keywords if kw.lower() in combined)
    return matches / len(expected_keywords)


async def main():
    """Run RAGAS-style evaluation."""
    print("=" * 70)
    print("  RAGAS-Style Evaluation — BVRITH College FAQ Chatbot")
    print("  Using project's LLM as judge")
    print("=" * 70)
    print(f"  Running {len(EVAL_QUESTIONS)} evaluation questions...\n")

    results = []
    ragas_scores = []

    for i, eval_q in enumerate(EVAL_QUESTIONS, 1):
        qid = eval_q["id"]
        category = eval_q["category"]
        question = eval_q["question"]
        expected_keywords = eval_q.get("expected_keywords", [])

        print(f"  [{i}/{len(EVAL_QUESTIONS)}] {qid} ({category}): {question[:60]}...", end="", flush=True)
        start = time.time()

        try:
            result = answer_question(question=question, top_k=config.TOP_K_DEFAULT)
            answer = result.get("answer", "")
            sources = result.get("sources", [])
            contexts = [s.get("content", "") for s in sources if s.get("content")]

            # Compute RAGAS metrics
            faithfulness = score_faithfulness(answer, contexts)
            answer_relevancy = score_answer_relevancy(question, answer)
            context_precision = score_context_precision(question, contexts)
            context_recall = score_context_recall(contexts, expected_keywords)

            elapsed = time.time() - start
            print(f"  F:{faithfulness:.2f} R:{answer_relevancy:.2f} "
                  f"P:{context_precision:.2f} C:{context_recall:.2f} [{elapsed:.1f}s]")

            per_q = {
                "id": qid,
                "category": category,
                "question": question,
                "answer": answer[:500],
                "contexts": [c[:200] for c in contexts[:5]],
                "ragas_metrics": {
                    "faithfulness": round(faithfulness, 4),
                    "answer_relevancy": round(answer_relevancy, 4),
                    "context_precision": round(context_precision, 4),
                    "context_recall": round(context_recall, 4),
                },
            }
            results.append(per_q)
            ragas_scores.append(per_q["ragas_metrics"])

        except Exception as e:
            elapsed = time.time() - start
            print(f"  ERROR: {str(e)[:50]} [{elapsed:.1f}s]")
            logger.error(f"RAGAS eval error for {qid}: {e}")
            results.append({
                "id": qid,
                "category": category,
                "question": question,
                "answer": f"ERROR: {str(e)}",
                "contexts": [],
                "ragas_metrics": {"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0},
            })

    # Compute aggregate scores
    avg = {}
    for key in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        vals = [s[key] for s in ragas_scores]
        avg[key] = round(sum(vals) / len(vals), 4) if vals else 0.0

    ragas_report = {
        "evaluation_name": "RAGAS-Style Evaluation — Phase 9 Extended",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_llm": config.GENERATION_MODEL,
        "total_questions": len(results),
        "ragas_metrics_summary": avg,
        "per_question_results": results,
    }

    # Merge with existing evaluation_report.json if present
    report_path = Path("evaluation_report.json")
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing["ragas_metrics"] = avg
        existing["ragas_per_question"] = {
            r["id"]: r["ragas_metrics"] for r in results
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)
        print(f"\n  [OK] RAGAS metrics merged into {report_path}")
    else:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(ragas_report, f, indent=2, ensure_ascii=False)
        print(f"\n  [OK] RAGAS report saved to {report_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("  RAGAS Metrics Summary")
    print("=" * 70)
    for key, val in avg.items():
        print(f"    {key.replace('_', ' ').title():25s} {val:.4f}")
    print("\n  RAGAS evaluation complete!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())