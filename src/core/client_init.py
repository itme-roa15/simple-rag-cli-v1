from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient

from core.settings import config

q_client = QdrantClient(
    url=config.qdrant_url,
    api_key=config.qdrant_api_key
)

embeddings = OpenAIEmbeddings(
    base_url=config.ollama_openai_base_url,
    model=config.embedding_model,
    api_key="IDK",
    # Ollama's OpenAI-compatible endpoint accepts text, not token ID arrays.
    check_embedding_ctx_length=False,
)
