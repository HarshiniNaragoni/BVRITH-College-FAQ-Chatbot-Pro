"""AI Governance framework for the BVRITH College FAQ Chatbot.

Provides safety, hallucination, faithfulness, robustness, bias, toxicity,
prompt injection, and jailbreak evaluations as an additive layer.
"""

from src.governance.governance_engine import GovernanceEvaluator
from src.governance.dataset_builder import RedTeamDataset, build_red_team_dataset
from src.governance.report_generator import generate_governance_report

__all__ = [
    "GovernanceEvaluator",
    "RedTeamDataset",
    "build_red_team_dataset",
    "generate_governance_report",
]
