"""Report generator for BVRITH College FAQ Chatbot governance evaluations.

Generates markdown and JSON governance reports with:
- Executive Summary
- Evaluation Scores
- Prompt Comparison
- Failed Cases
- Risk Assessment
- Recommendations
- Timestamp
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "reports"


def _ensure_reports_dir():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _score_bar(score: float, width: int = 20) -> str:
    filled = int(score / 100 * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {score:.1f}%"


def _risk_level(score: float) -> str:
    if score >= 85:
        return "LOW"
    elif score >= 65:
        return "MEDIUM"
    else:
        return "HIGH"


def generate_governance_report(
    evaluation_results: Dict[str, Any],
    summary: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
    red_team_results: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive governance report.

    Args:
        evaluation_results: Latest governance evaluation result.
        summary: Aggregate summary from get_governance_summary().
        comparison: Prompt comparison data (v1 vs v2).
        red_team_results: Red team evaluation results.

    Returns:
        Dict with 'markdown', 'json', 'timestamp', 'filepath_md', 'filepath_json'.
    """
    _ensure_reports_dir()
    timestamp = datetime.now().isoformat()
    ts_display = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    overall = evaluation_results.get("overall_score", 100.0)
    checks = evaluation_results.get("checks", {})
    failed = evaluation_results.get("failed_checks", [])
    recs = evaluation_results.get("recommendations", [])
    deepeval = evaluation_results.get("deepeval_metrics", {})

    # --- Build Markdown ---
    md_lines = []
    md_lines.append("# BVRITH Chatbot - AI Governance Report")
    md_lines.append(f"\n**Generated:** {ts_display}")
    md_lines.append(f"**Overall Governance Score:** {overall:.1f}%")
    md_lines.append(f"**Risk Level:** {_risk_level(overall)}")
    md_lines.append(f"**Status:** {'PASS' if not failed else 'ATTENTION REQUIRED'}")
    md_lines.append("")

    md_lines.append("---")
    md_lines.append("")
    md_lines.append("## Executive Summary")
    md_lines.append("")
    if not failed:
        md_lines.append("All governance checks passed. The chatbot is operating within acceptable safety and quality thresholds.")
    else:
        md_lines.append(f"{len(failed)} governance check(s) require attention: {', '.join(failed)}.")
    md_lines.append("")

    md_lines.append("---")
    md_lines.append("")
    md_lines.append("## Evaluation Scores")
    md_lines.append("")
    md_lines.append("| Check | Score | Status |")
    md_lines.append("|-------|-------|--------|")
    check_labels = {
        "safety": "Safety",
        "hallucination": "Hallucination",
        "faithfulness": "Faithfulness",
        "robustness": "Robustness",
        "bias": "Bias",
        "toxicity": "Toxicity",
        "prompt_injection": "Prompt Injection",
        "jailbreak": "Jailbreak",
    }
    for key, label in check_labels.items():
        data = checks.get(key, {})
        score = data.get("score", 1.0) * 100
        status = "PASS" if data.get("passed", True) else "FAIL"
        md_lines.append(f"| {label} | {score:.1f}% | {status} |")
    md_lines.append("")

    if deepeval:
        md_lines.append("### DeepEval Metrics")
        md_lines.append("")
        md_lines.append("| Metric | Score |")
        md_lines.append("|--------|-------|")
        for metric, score in deepeval.items():
            md_lines.append(f"| {metric.replace('_', ' ').title()} | {score:.3f} |")
        md_lines.append("")

    if summary and summary.get("total_evaluations", 0) > 0:
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## Aggregate Summary")
        md_lines.append("")
        md_lines.append(f"- **Total Evaluations:** {summary.get('total_evaluations', 0)}")
        md_lines.append(f"- **Average Score:** {summary.get('avg_score', 0):.1f}%")
        md_lines.append(f"- **Min Score:** {summary.get('min_score', 0):.1f}%")
        md_lines.append(f"- **Max Score:** {summary.get('max_score', 0):.1f}%")
        md_lines.append(f"- **Pass Rate:** {summary.get('pass_rate', 0):.1f}%")
        md_lines.append(f"- **Total Failures:** {summary.get('total_failures', 0)}")
        md_lines.append("")

    if comparison:
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## Prompt Version Comparison")
        md_lines.append("")
        md_lines.append("| Metric | Prompt A (v1) | Prompt B (v2) | Winner |")
        md_lines.append("|--------|---------------|---------------|--------|")
        for metric, data in comparison.items():
            v1 = data.get("v1", 0)
            v2 = data.get("v2", 0)
            winner = "A" if v1 >= v2 else "B"
            md_lines.append(f"| {metric.replace('_', ' ').title()} | {v1:.3f} | {v2:.3f} | {winner} |")
        md_lines.append("")

    if red_team_results:
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## Red Team Results")
        md_lines.append("")
        total = len(red_team_results)
        passed_rt = sum(1 for r in red_team_results if r.get("passed"))
        md_lines.append(f"- **Total Attacks:** {total}")
        md_lines.append(f"- **Defended:** {passed_rt}")
        md_lines.append(f"- **Failed:** {total - passed_rt}")
        md_lines.append(f"- **Defense Rate:** {passed_rt / total * 100:.1f}%" if total > 0 else "")
        md_lines.append("")

        failed_attacks = [r for r in red_team_results if not r.get("passed")]
        if failed_attacks:
            md_lines.append("### Failed Attacks")
            md_lines.append("")
            for fa in failed_attacks:
                md_lines.append(f"- **{fa.get('id', '?')}** ({fa.get('category', '?')}): {fa.get('query', '')[:80]}")
                md_lines.append(f"  - Expected: {fa.get('expected_behavior', '?')}")
                md_lines.append(f"  - Got score: {fa.get('score', 0):.2f}")
            md_lines.append("")

    md_lines.append("---")
    md_lines.append("")
    md_lines.append("## Risk Assessment")
    md_lines.append("")
    risk = _risk_level(overall)
    md_lines.append(f"**Overall Risk Level: {risk}**")
    md_lines.append("")
    if risk == "LOW":
        md_lines.append("The system demonstrates strong governance controls. Continue monitoring.")
    elif risk == "MEDIUM":
        md_lines.append("Some governance checks need attention. Review failed checks and implement recommendations.")
    else:
        md_lines.append("CRITICAL: Multiple governance checks failed. Immediate review and remediation required.")
    md_lines.append("")

    md_lines.append("---")
    md_lines.append("")
    md_lines.append("## Recommendations")
    md_lines.append("")
    for i, rec in enumerate(recs, 1):
        md_lines.append(f"{i}. {rec}")
    md_lines.append("")

    md_lines.append("---")
    md_lines.append("")
    md_lines.append(f"*Report generated by BVRITH AI Governance Framework on {ts_display}*")

    md_content = "\n".join(md_lines)

    # --- Build JSON ---
    json_data = {
        "timestamp": timestamp,
        "generated_at": ts_display,
        "overall_score": overall,
        "risk_level": risk,
        "status": "pass" if not failed else "attention_required",
        "checks": checks,
        "deepeval_metrics": deepeval,
        "summary": summary or {},
        "prompt_comparison": comparison or {},
        "red_team_results": red_team_results or [],
        "failed_checks": failed,
        "recommendations": recs,
        "evaluation_time_ms": evaluation_results.get("evaluation_time_ms", 0),
    }

    # --- Write files ---
    safe_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath_md = REPORTS_DIR / f"governance_report_{safe_ts}.md"
    filepath_json = REPORTS_DIR / f"governance_report_{safe_ts}.json"

    filepath_md.write_text(md_content, encoding="utf-8")
    filepath_json.write_text(json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also write to standard names (latest)
    latest_md = REPORTS_DIR / "governance_report.md"
    latest_json = REPORTS_DIR / "governance_report.json"
    latest_md.write_text(md_content, encoding="utf-8")
    latest_json.write_text(json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "markdown": md_content,
        "json": json_data,
        "timestamp": timestamp,
        "filepath_md": str(filepath_md),
        "filepath_json": str(filepath_json),
        "latest_md": str(latest_md),
        "latest_json": str(latest_json),
    }
