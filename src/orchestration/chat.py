from collections.abc import Iterator

from generation.augment import format_context
from generation.generator import generate
from retrieval.retrieval import retrieve


def answer_question(question: str) -> Iterator[str] | None:

    documents = retrieve(question)
    if not documents:
        return None

    context = format_context(documents)
    return generate(question, context)
