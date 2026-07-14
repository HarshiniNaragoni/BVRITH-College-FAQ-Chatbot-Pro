"""Smoke test for function calling integration."""

import sys
import io
sys.path.insert(0, ".")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from src.chatbot import answer_question

TESTS = [
    ("Greeting", "Hello!"),
    ("Greeting 2", "Good morning!"),
    ("Greeting 3", "How are you?"),
    ("RAG Only", "What departments are available at BVRITH?"),
    ("RAG Only 2", "Tell me about placements."),
    ("Fee Calculator", "What is the total cost for CSE including hostel?"),
    ("Fee Calculator 2", "Calculate the 4-year fee for CSE with 25% scholarship."),
    ("Date Checker", "When is the admission deadline?"),
    ("Date Checker 2", "Has the EAMCET counselling date passed?"),
]

for label, question in TESTS:
    print(f"\n{'='*60}")
    print(f"[{label}] Q: {question}")
    print("-"*60)
    result = answer_question(question, top_k=5)
    routing = result.get("routing", "N/A")
    answer = result.get("answer", "")
    sources = len(result.get("sources", []))
    latency = result.get("latency_seconds", 0)
    print(f"Routing: {routing}")
    print(f"Sources: {sources} | Latency: {latency}s")
    print(f"Answer: {answer[:250]}...")
