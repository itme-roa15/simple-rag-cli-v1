from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from core.client_init import q_client, embeddings
from core.settings import config


def retrieve(question: str) -> list[Document]:
    if not q_client.collection_exists(config.collection_name):
        raise RuntimeError(
            f"Qdrant collection '{config.collection_name}' does not exist."
        )
    vec_store = QdrantVectorStore(
        embedding=embeddings,
        client=q_client,
        collection_name=config.collection_name
    )

    res = vec_store.similarity_search_with_score(
        query=question,
        k=config.retrieval_count,
        score_threshold=config.score_th,
    )

    return [document for document, _score in res]
