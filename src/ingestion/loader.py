import csv
from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

DATA_FILES = {
    "employees.csv": "employee", "laptop_catalog.txt": "catalog",
    "orders.pdf": "order", "receipts.pdf": "receipt", "store_policy.pdf": "policy"
}

FileLoadedCallback = Callable[[Path, int], None]


def _load_csv(path: Path, doc_type: str) -> list[Document]:
    docs = []

    with path.open(encoding="UTF-8", newline="") as file:
        for row_number, row in enumerate(csv.DictReader(file), start=2):
            docs.append(Document(
                page_content="\n".join(f"{key}: {value}" for key, value in row.items()),
                metadata={
                    "source": path.name,
                    "document_type": doc_type,
                    "row_number": row_number,
                }
            ))

    return docs


def _load_text(path: Path, doc_type: str) -> list[Document]:
    return [Document(
        page_content=path.read_text(encoding="UTF-8"),
        metadata={"source": path.name, "document_type": doc_type}
    )]


def _load_pdf(path: Path, doc_type: str) -> list[Document]:
    documents = []

    for number, page in enumerate(PdfReader(path).pages, start=1):
        document = Document(
            page_content=page.extract_text() or "",
            metadata={
                "source": path.name,
                "document_type": doc_type,
                "page_number": number
            }
        )
        documents.append(document)

    return documents


# concise ver
# def _load_pdf(path: Path, document_type: str) -> list[Document]:
#     return [
#         Document(
#             page_content=page.extract_text() or "",
#             metadata={"source": path.name, "document_type": document_type, "page_number": number},
#         )
#         for number, page in enumerate(PdfReader(path).pages, start=1)
#     ]

def _require_file_exists(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required data file is missing: {path}")


def load_docs(
    data_dir: Path,
    on_file_loaded: FileLoadedCallback | None = None,
) -> list[Document]:
    docs = []
    for filename, doc_type in DATA_FILES.items():
        path = data_dir / filename
        _require_file_exists(path)
        loader = _load_csv if path.suffix == ".csv" else _load_text if path.suffix == ".txt" else _load_pdf

        loaded_docs = loader(path, doc_type)
        docs.extend(loaded_docs)
        if on_file_loaded is not None:
            on_file_loaded(path, len(loaded_docs))

    return docs
