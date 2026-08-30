"""Stage 3: embed chunks and store them in Qdrant."""

from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance, VectorParams

from ..core.config import AppConfig
from ..core.services import check_services, make_embeddings
from .chunking import chunk_documents, stable_chunk_ids
from .loaders import load_documents


def ingest(config: AppConfig) -> tuple[int, int]:
    client = check_services(config, require_chat_model=False)
    documents = load_documents(config.data_dir)
    chunks = chunk_documents(documents, config)
    embeddings = make_embeddings(config)
    vector_size = len(embeddings.embed_query("embedding dimension probe"))

    if client.collection_exists(config.collection_name):
        client.delete_collection(config.collection_name)
    client.create_collection(
        collection_name=config.collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    store = QdrantVectorStore(client=client, collection_name=config.collection_name, embedding=embeddings)
    store.add_documents(chunks, ids=stable_chunk_ids(chunks))
    return len(documents), len(chunks)
