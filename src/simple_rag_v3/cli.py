"""Command-line interface for the laptop-store RAG demo."""

from __future__ import annotations

import argparse

from .core.config import AppConfig
from .core.services import ServiceError
from .orchestrator.rag import RagAnswer, answer_question
from .retrieval.retriever import source_reference, unique_sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laptop-rag",
        description="Ask questions about the fictional Roa Warp Inventory store.",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved chunks before every answer.",
    )
    return parser


def _print_answer(answer: RagAnswer, *, show_context: bool) -> None:
    if show_context:
        print("\nRetrieved context")
        print("-----------------")
        for number, chunk in enumerate(answer.chunks, start=1):
            content = " ".join(chunk.document.page_content.split())
            print(f"{number}. {source_reference(chunk.document)} | score={chunk.score:.3f}")
            print(f"   {content}\n")

    print("\nAnswer")
    print("------")
    print(answer.text)
    sources = unique_sources(answer.chunks)
    if sources:
        print("\nSources")
        print("-------")
        for source in sources:
            print(f"- {source}")


def _run_chat(config: AppConfig, *, show_context: bool) -> None:
    print("Roa Warp Inventory RAG")
    print("Ask a question, or type 'exit' to finish. Each question is independent.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if not question:
            continue
        _print_answer(answer_question(question, config), show_context=show_context)
        print()


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = AppConfig.from_env()

    try:
        _run_chat(config, show_context=args.show_context)
    except (ServiceError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


def main() -> None:
    raise SystemExit(run())
