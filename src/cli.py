"""CLI interface for testing the BVRITH College FAQ Chatbot backend.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chatbot import answer_question
from src.retriever import get_chunk_count
from src.config import config
from src.logger import logger


def process_question(question: str, chat_history=None, top_k: int = 5):
    """Process a single question and display results."""
    print("=" * 70)
    print(f"QUESTION: {question}")
    print("-" * 70)
    result = answer_question(question, chat_history=chat_history, top_k=top_k)
    print(f"\nANSWER:\n{result['answer']}\n")
    print(f"SOURCES ({result['chunk_count']} chunks retrieved):")
    for i, source in enumerate(result.get("sources", []), 1):
        src = source.get("source", "Unknown")
        score = source.get("score", "N/A")
        print(f"  [{i}] Source: {src} | Score: {score}")
    print(f"\nLATENCY: {result['latency_seconds']}s")
    return result


def interactive_mode():
    """Run in interactive chat mode."""
    print("=" * 70)
    print("  BVRITH College FAQ Chatbot -- CLI Test Mode")
    print("=" * 70)
    print(f"  Model: {config.GENERATION_MODEL}")
    print(f"  Embedding: {config.EMBEDDING_MODEL}")
    print(f"  Top-K: {config.TOP_K_DEFAULT}")
    print(f"  Vector count: {get_chunk_count()}")
    print("=" * 70)
    print("  Type 'exit' to quit, 'clear' to clear history.\n")
    chat_history = []
    while True:
        try:
            question = input("You: ").strip()
            if question.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if question.lower() == "clear":
                chat_history = []
                print("History cleared.")
                continue
            if not question:
                continue
            result = process_question(question, chat_history)
            chat_history.append({"question": question, "answer": result["answer"]})
            if len(chat_history) > 10:
                chat_history = chat_history[-10:]
            print()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}\n")


def main():
    """CLI entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="BVRITH College FAQ Chatbot CLI")
    parser.add_argument("--question", "-q", type=str, default=None, help="Single question to answer")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive chat mode")
    parser.add_argument("--top-k", type=int, default=config.TOP_K_DEFAULT, help="Number of chunks to retrieve")
    args = parser.parse_args()
    if args.question:
        process_question(args.question, top_k=args.top_k)
    elif args.interactive:
        interactive_mode()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()