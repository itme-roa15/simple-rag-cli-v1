"""Stage 4: retrieve relevant Qdrant chunks and format their sources."""

from dataclasses import dataclass
from typing import Iterable

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from ..core.config import AppConfig
from ..core.services import ServiceError, check_services, make_embeddings


@dataclass(frozen=True)
class RetrievedChunk:
    document: Document
    score: float


def retrieve(question: str, config: AppConfig) -> list[RetrievedChunk]:
    client = check_services(config, require_chat_model=True)
    if not client.collection_exists(config.collection_name):
        raise ServiceError(
            f"Qdrant collection `{config.collection_name}` does not exist. "
            "Run `uv run laptop-rag-ingest` first."
        )
    store = QdrantVectorStore(
        client=client, collection_name=config.collection_name, embedding=make_embeddings(config)
    )
    return [
        RetrievedChunk(document=document, score=score)
        for document, score in store.similarity_search_with_score(question, k=config.retrieval_count)
    ]


def source_reference(document: Document) -> str:
    metadata = document.metadata
    source = str(metadata.get("source", "unknown source"))
    if metadata.get("page_number") is not None:
        return f"{source}, page {metadata['page_number']}"
    if metadata.get("row_number") is not None:
        return f"{source}, row {metadata['row_number']}"
    return source


def format_context(chunks: Iterable[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[Source {number}: {source_reference(chunk.document)}]\n{chunk.document.page_content.strip()}"
        for number, chunk in enumerate(chunks, start=1)
    )


def unique_sources(chunks: Iterable[RetrievedChunk]) -> list[str]:
    return list(dict.fromkeys(source_reference(chunk.document) for chunk in chunks))
