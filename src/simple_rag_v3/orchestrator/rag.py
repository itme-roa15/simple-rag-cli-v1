"""Small orchestrator that shows the complete retrieval-to-answer flow."""

from dataclasses import dataclass

from ..core.config import AppConfig
from ..generation.generator import FALLBACK_ANSWER, generate_answer
from ..retrieval.retriever import RetrievedChunk, format_context, retrieve


@dataclass(frozen=True)
class RagAnswer:
    text: str
    chunks: list[RetrievedChunk]


def answer_question(question: str, config: AppConfig) -> RagAnswer:
    chunks = retrieve(question, config)
    if not chunks:
        return RagAnswer(text=FALLBACK_ANSWER, chunks=[])
    return RagAnswer(text=generate_answer(question, format_context(chunks), config), chunks=chunks)
