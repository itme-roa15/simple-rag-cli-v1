from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roa-rag-app",
        description="Ingest documents and chat with the local RAG application.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "ingest",
        help="Load the configured data directory into Qdrant.",
    )
    subparsers.add_parser(
        "chat",
        help="Start an interactive retrieval and answer session.",
    )
    return parser


def _run_ingest() -> int:
    from orchestration.ingest import run_ingestion

    def report_loaded_file(path: Path, document_count: int) -> None:
        unit_label = "unit" if document_count == 1 else "units"
        print(f"Loaded {path.name} ({document_count} document {unit_label})")

    print("Loading source files:")
    document_count, chunk_count = run_ingestion(
        on_file_loaded=report_loaded_file,
    )
    print(f"Ingested {document_count} document units as {chunk_count} chunks.")
    return 0


def _run_chat() -> int | None:
    from orchestration.chat import answer_question
    print("----------------------------------------------------------")
    print("Interactive RAG chat. Type 'exit' or press Ctrl-D to quit.")
    print("----------------------------------------------------------")
    while True:
        try:
            question = input("\nYou> ").strip()
        except EOFError:
            print()
            return 0

        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue

        try:
            answer = answer_question(question)
            if answer is None:
                print("Assistant> I couldn't find relevant context for that question.")
                continue

            print("Assistant> ", end="", flush=True)
            for token in answer:
                sys.stdout.write(token)
                sys.stdout.flush()
            print()
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        if args.command == "ingest":
            return _run_ingest()
        return _run_chat()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
