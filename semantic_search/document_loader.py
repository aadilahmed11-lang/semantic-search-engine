
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    """
    Represents one source document.

    content: Actual text inside the document.
    metadata: Additional information about the document.
    """

    content: str
    metadata: dict


def load_documents(directory: str | Path) -> list[Document]:
    """
    Load all TXT documents from a directory.
    """

    directory = Path(directory)

    # 1. Check whether the directory exists
    if not directory.exists():
        raise FileNotFoundError(
            f"Document directory not found: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, received: {directory}"
        )

    documents = []

    # 2. Find all TXT files recursively
    text_files = sorted(directory.rglob("*.txt"))

    # 3. Read each file
    for file_path in text_files:

        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

        # 4. Ignore empty documents
        if not content:
            continue

        # 5. Create a Document object
        document = Document(
            content=content,
            metadata={
                "source": str(file_path),
                "filename": file_path.name,
                "file_type": "txt"
            }
        )

        documents.append(document)

    return documents
