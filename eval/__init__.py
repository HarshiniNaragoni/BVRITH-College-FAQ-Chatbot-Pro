"""Evaluation package for the BVRITH College FAQ Chatbot.

This package implements the 8-dimension evaluation suite as specified
in §9 of spec.md. It follows the three-LLM pattern:
- LLM #1 (test generator) — generates 20 test cases
- LLM #2 (system under test) — the chatbot RAG pipeline
- LLM #3 (judge) — scores responses per-dimension rubric

Submodules: generate_tests, run_tests, judge, ragas_eval, report
"""

__version__ = "0.1.0"