from langchain_core.documents import Document


def source_reference(document: Document) -> str:
    metadata = document.metadata

    source = str(metadata.get("source", "unknown"))
    page = metadata.get("page_number")
    row = metadata.get("row_number")

    if page is not None:
        return f"{source}, page {page}"
    elif row is not None:
        return f"{source}, row {row}"

    return source


def format_context(documents: list[Document]) -> str:
    sections: list[str] = []

    for document in documents:
        content = document.page_content.strip()

        if not content:
            continue

        reference = source_reference(document)

        sec = f"Source reference: {reference}\n{content}"
        sections.append(sec)

    return "\n\n---\n\n".join(sections)
