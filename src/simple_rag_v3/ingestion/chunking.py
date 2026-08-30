"""Stage 2: split loaded documents and assign stable Qdrant IDs."""

from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..core.config import AppConfig


def chunk_documents(documents: list[Document], config: AppConfig) -> list[Document]:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    ).split_documents(documents)


def stable_chunk_ids(chunks: list[Document]) -> list[str]:
    """The same source chunk always receives the same Qdrant-compatible UUID."""
    ids = []
    for chunk in chunks:
        metadata = chunk.metadata
        identity = "|".join([
            str(metadata.get("source", "unknown")), str(metadata.get("page_number", "")),
            str(metadata.get("row_number", "")), str(metadata.get("start_index", 0)),
            chunk.page_content,
        ])
        ids.append(str(uuid5(NAMESPACE_URL, identity)))
    return ids
