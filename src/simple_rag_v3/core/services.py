"""Shared local-service checks and client factories."""

import json
from urllib.error import URLError
from urllib.request import urlopen

from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient

from .config import AppConfig


class ServiceError(RuntimeError):
    """A friendly error for unavailable local services or models."""


def check_services(config: AppConfig, *, require_chat_model: bool) -> QdrantClient:
    try:
        with urlopen(f"{config.ollama_base_url.rstrip('/')}/api/tags", timeout=3) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, OSError) as exc:
        raise ServiceError(
            f"Cannot reach Ollama at {config.ollama_base_url}. Start it with `ollama serve`."
        ) from exc
    installed = {model.get("name", "") for model in payload.get("models", [])}
    required = {config.embedding_model} | ({config.chat_model} if require_chat_model else set())
    missing = sorted(required - installed)
    if missing:
        pulls = "\n".join(f"  ollama pull {model}" for model in missing)
        raise ServiceError(f"Missing Ollama model(s): {', '.join(missing)}\n{pulls}")

    client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key, timeout=5)
    try:
        client.get_collections()
    except Exception as exc:
        if getattr(exc, "status_code", None) in {401, 403}:
            raise ServiceError(
                "Qdrant requires authentication. Set QDRANT_API_KEY in your .env file."
            ) from exc
        raise ServiceError(
            f"Cannot reach Qdrant at {config.qdrant_url}. Start your Qdrant Docker container."
        ) from exc
    return client


def make_embeddings(config: AppConfig) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.embedding_model, base_url=config.ollama_base_url)
