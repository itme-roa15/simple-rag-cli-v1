"""Stage 1: load CSV, text, and PDF files into LangChain Documents."""

import csv
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

DATA_FILES = {
    "employees.csv": "employee", "laptop_catalog.txt": "catalog",
    "receipts.pdf": "receipt", "orders.pdf": "order", "store_policy.pdf": "policy",
}


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required data file is missing: {path}")


def _load_csv(path: Path, document_type: str) -> list[Document]:
    documents = []
    with path.open(encoding="utf-8", newline="") as file:
        for row_number, row in enumerate(csv.DictReader(file), start=2):
            documents.append(Document(
                page_content="\n".join(f"{key}: {value}" for key, value in row.items()),
                metadata={"source": path.name, "document_type": document_type, "row_number": row_number},
            ))
    return documents


def _load_text(path: Path, document_type: str) -> list[Document]:
    return [Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"source": path.name, "document_type": document_type},
    )]


def _load_pdf(path: Path, document_type: str) -> list[Document]:
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": path.name, "document_type": document_type, "page_number": number},
        )
        for number, page in enumerate(PdfReader(path).pages, start=1)
    ]


def load_documents(data_dir: Path) -> list[Document]:
    """Load every configured sample file with useful source metadata."""
    documents: list[Document] = []
    for filename, document_type in DATA_FILES.items():
        path = data_dir / filename
        _require_file(path)
        loader = _load_csv if path.suffix == ".csv" else _load_text if path.suffix == ".txt" else _load_pdf
        documents.extend(loader(path, document_type))
    return documents
