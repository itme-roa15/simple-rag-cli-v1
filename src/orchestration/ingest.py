from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import VectorParams, Distance, HnswConfigDiff

from core.client_init import embeddings, q_client
from core.settings import config
from ingestion.chunker import prepare_chunk, chunk_docs
from ingestion.loader import FileLoadedCallback, load_docs


def _init_qdrant_collection(vector_size:int):
    if not q_client.collection_exists(config.collection_name):
        q_client.create_collection(
            collection_name=config.collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
                hnsw_config=HnswConfigDiff(
                    m=16,
                    ef_construct=100,
                ),
            )
        )


def run_ingestion(
    on_file_loaded: FileLoadedCallback | None = None,
) -> tuple[int, int]:

    docs = load_docs(
        config.data_dir,
        on_file_loaded=on_file_loaded
    )

    raw_chunks = chunk_docs(docs, config)
    chunks, chunk_ids = prepare_chunk(raw_chunks)

    vector_size = len(
        embeddings.embed_query("embedding dimension probe")
    )

    _init_qdrant_collection(vector_size)

    existing_points = q_client.retrieve(
        collection_name=config.collection_name,
        ids=chunk_ids,
        with_payload=True,
        with_vectors=False,
    )

    existing_hashes = {
        str(point.id):
            point.payload["metadata"]["chunk_hash"]
        for point in existing_points
    }

    changed_chunks = [
        chunk
        for chunk in chunks
        if existing_hashes.get(
            chunk.metadata["chunk_id"]
        ) != chunk.metadata["chunk_hash"]
    ]

    store = QdrantVectorStore(
        client=q_client,
        collection_name=config.collection_name,
        embedding=embeddings
    )

    if changed_chunks:
        store.add_documents(
            documents=changed_chunks,
            ids=[
                chunk.metadata["chunk_id"]
                for chunk in changed_chunks
            ]
        )

    return len(docs), len(changed_chunks)