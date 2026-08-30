from langchain_core.documents import Document

from simple_rag_v3.retrieval.retriever import (
    RetrievedChunk,
    format_context,
    source_reference,
    unique_sources,
)


def test_source_references_use_human_page_and_row_numbers() -> None:
    pdf = Document(page_content="policy", metadata={"source": "policy.pdf", "page_number": 2})
    csv = Document(page_content="employee", metadata={"source": "employees.csv", "row_number": 4})
    text = Document(page_content="catalog", metadata={"source": "catalog.txt"})
    assert source_reference(pdf) == "policy.pdf, page 2"
    assert source_reference(csv) == "employees.csv, row 4"
    assert source_reference(text) == "catalog.txt"


def test_context_is_labeled_and_sources_are_deduplicated() -> None:
    first = Document(page_content="First fact", metadata={"source": "orders.pdf", "page_number": 1})
    second = Document(page_content="Second fact", metadata={"source": "orders.pdf", "page_number": 1})
    chunks = [RetrievedChunk(first, 0.9), RetrievedChunk(second, 0.8)]
    assert "[Source 1: orders.pdf, page 1]" in format_context(chunks)
    assert "First fact" in format_context(chunks)
    assert unique_sources(chunks) == ["orders.pdf, page 1"]
