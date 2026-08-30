from pathlib import Path

from simple_rag_v3.core.config import AppConfig, PROJECT_ROOT
from simple_rag_v3.ingestion.chunking import chunk_documents, stable_chunk_ids
from simple_rag_v3.ingestion.loaders import load_documents


DATA_DIR = PROJECT_ROOT / "data"


def test_loads_every_supported_source_with_metadata() -> None:
    documents = load_documents(DATA_DIR)
    assert {document.metadata["source"] for document in documents} == {
        "employees.csv", "laptop_catalog.txt", "receipts.pdf", "orders.pdf", "store_policy.pdf",
    }
    assert sum(doc.metadata["source"] == "employees.csv" for doc in documents) == 6
    assert all("document_type" in document.metadata for document in documents)
    assert all("row_number" in doc.metadata for doc in documents if doc.metadata["source"] == "employees.csv")
    assert all("page_number" in doc.metadata for doc in documents if doc.metadata["source"].endswith(".pdf"))


def test_splitting_and_ids_are_deterministic_and_unique() -> None:
    config = AppConfig(data_dir=DATA_DIR, chunk_size=300, chunk_overlap=50)
    documents = load_documents(DATA_DIR)
    chunks = chunk_documents(documents, config)
    first_ids = stable_chunk_ids(chunks)
    assert first_ids == stable_chunk_ids(chunks)
    assert len(first_ids) == len(set(first_ids))
    assert len(chunks) > len(documents)


def test_missing_file_has_actionable_message(tmp_path: Path) -> None:
    try:
        load_documents(tmp_path)
    except FileNotFoundError as exc:
        assert "Required data file is missing" in str(exc)
    else:
        raise AssertionError("Expected missing data to raise FileNotFoundError")
