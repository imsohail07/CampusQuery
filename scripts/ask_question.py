"""Ask one question against the saved FAISS index using Groq."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# When a file is executed as `python scripts/ask_question.py`, Python puts
# the scripts/ directory (not necessarily the project root) on sys.path.
# Add the project root before importing the src package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.answer_generator import GroqAnswerGenerator
from src.chatbot import RAGChatbot
from src.retriever import FAQRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the CampusQuery dataset chatbot."
    )
    parser.add_argument("question", nargs="+", help="Question to ask")
    parser.add_argument("--index", default="artifacts/faiss_index")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.30)
    args = parser.parse_args()

    # Resolve configuration and index paths from the project root, regardless
    # of the directory from which this script is launched.
    load_dotenv(PROJECT_ROOT / ".env")
    index_path = Path(args.index)
    if not index_path.is_absolute():
        index_path = PROJECT_ROOT / index_path

    if not index_path.exists():
        raise SystemExit(
            f"Index not found: {index_path}. "
            "Run `python scripts/build_index.py` from the project root first."
        )

    retriever = FAQRetriever.from_saved_index(str(index_path))
    generator = GroqAnswerGenerator()
    chatbot = RAGChatbot(
        retriever=retriever,
        answer_generator=generator,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
    )
    response = chatbot.ask(" ".join(args.question))

    print("\nANSWER\n------")
    print(response.answer)

    if response.source_records:
        print("\nSOURCES\n-------")
        for source in response.source_records:
            print(
                f"{source['record_id']} | {source['category']} | "
                f"similarity={source['similarity']:.4f}"
            )
            print(f"Dataset question: {source['question']}")
            print(f"Dataset answer: {source['answer']}\n")
    else:
        print("\nNo supporting dataset records were found.")


if __name__ == "__main__":
    main()
