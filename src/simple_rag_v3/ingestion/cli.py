"""Setup command for indexing the source documents before runtime."""

import argparse

from ..core.config import AppConfig
from ..core.services import ServiceError
from .pipeline import ingest


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="laptop-rag-ingest",
        description="Load Roa Warp Inventory documents into Qdrant.",
    )


def run(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    config = AppConfig.from_env()
    try:
        document_count, chunk_count = ingest(config)
    except (ServiceError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    print(
        f"Indexed {document_count} loaded documents as {chunk_count} chunks "
        f"in Qdrant collection `{config.collection_name}`."
    )
    return 0


def main() -> None:
    raise SystemExit(run())
