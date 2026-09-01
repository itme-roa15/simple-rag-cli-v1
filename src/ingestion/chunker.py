import hashlib
from uuid import uuid5, NAMESPACE_URL

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.settings import AppConfig


def chunk_docs(docs: list[Document], conf: AppConfig) -> list[Document]:
    return RecursiveCharacterTextSplitter(
        chunk_size=conf.chunk_size,
        chunk_overlap=conf.chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""]
    ).split_documents(docs)


# To find where the chunk location of the docs is
def stable_chunk_id(chunk: Document) -> str:
    metadata = chunk.metadata

    # basically it just this identity = source|page_number|row_number|start_index
    identity = "|".join([
        str(metadata.get("source", "unknown")),
        str(metadata.get("page_number", "")),
        str(metadata.get("row_number", "")),
        str(metadata.get("start_index", 0)),
    ])
    return str(uuid5(NAMESPACE_URL, identity))


# to check wether the chunk has change?
def content_hash(chunk: Document) -> str:
    content = chunk.page_content.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def prepare_chunk(chunks: list[Document]) -> tuple[list[Document], list[str]]:
    ids = []
    for chunk in chunks:
        c_id = stable_chunk_id(chunk)

        chunk.metadata["chunk_id"] = c_id
        chunk.metadata["chunk_hash"] = content_hash(chunk)
        ids.append(c_id)

    return chunks, ids


