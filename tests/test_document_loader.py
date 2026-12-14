
from pathlib import Path

from semantic_search.document_loader import load_documents


def test_load_documents():

    directory = Path("data/raw/sample_documents")

    documents = load_documents(directory)

    assert len(documents) == 3

    for document in documents:
        assert document.content
        assert "filename" in document.metadata
        assert "source" in document.metadata
        assert document.metadata["file_type"] == "txt"


def test_missing_directory():

    try:
        load_documents("non_existing_directory")
        assert False, "Expected FileNotFoundError"

    except FileNotFoundError:
        assert True
