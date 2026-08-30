"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class AppConfig:
    """All changeable settings in one place for easy classroom explanation."""

    ollama_base_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    chat_model: str = "gemma4:e2b"
    embedding_model: str = "bge-m3:latest"
    collection_name: str = "roa_warp_inventory_rag_demo"
    retrieval_count: int = 4
    chunk_size: int = 700
    chunk_overlap: int = 100
    data_dir: Path = PROJECT_ROOT / "data"

    @classmethod
    def from_env(cls) -> "AppConfig":
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", cls.ollama_base_url),
            qdrant_url=os.getenv("QDRANT_URL", cls.qdrant_url),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            chat_model=os.getenv("CHAT_MODEL", cls.chat_model),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            collection_name=os.getenv("QDRANT_COLLECTION", cls.collection_name),
            retrieval_count=int(os.getenv("RETRIEVAL_COUNT", cls.retrieval_count)),
            chunk_size=int(os.getenv("CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", cls.chunk_overlap)),
            data_dir=Path(os.getenv("DATA_DIR", str(cls.data_dir))).resolve(),
        )
