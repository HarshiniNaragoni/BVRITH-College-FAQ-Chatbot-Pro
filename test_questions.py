"""Test script to run the 7 evaluation questions against the chatbot backend."""

import sys
import io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Fix Windows console encoding for Unicode
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from src.chatbot import answer_question
from src.logger import logger

TEST_QUESTIONS = [
    "What B.Tech branches are offered?",
    "Who is the Chairman?",
    "What is the tuition fee for CSE?",
    "What is the highest placement package?",
    "What is the library?",
    "What scholarships are available?",
    "What is the hostel fee?",
]

def main():
    print("=" * 70)
    print("  BVRITH College FAQ Chatbot -- Automated Test Suite")
    print("=" * 70)

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'=' * 70}")
        print(f"Test {i}/7: {question}")
        print('-' * 70)
        
        result = answer_question(question, top_k=5)
        
        answer = result["answer"]
        sources = result["sources"]
        latency = result["latency_seconds"]
        chunk_count = result["chunk_count"]
        
        print(f"\nANSWER:\n{answer}\n")
        print(f"SOURCES: {chunk_count} chunks | Latency: {latency}s")
        
        for j, src in enumerate(sources, 1):
            print(f"  [{j}] Source: {src['source']}")
        
        print()

    print("=" * 70)
    print("  All tests completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()