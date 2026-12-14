
from semantic_search.document_loader import Document
from semantic_search.text_splitter import TextChunker


def test_chunking_creates_multiple_chunks():

    document = Document(
        content="Python is a programming language. " * 100,
        metadata={"filename": "test.txt"}
    )

    chunker = TextChunker(
        chunk_size=50,
        chunk_overlap=10
    )

    chunks = chunker.split_document(document)

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.content
        assert "chunk_index" in chunk.metadata


def test_chunk_metadata():

    document = Document(
        content="Machine learning is a branch of artificial intelligence. " * 20,
        metadata={"filename": "ml.txt"}
    )

    chunker = TextChunker(
        chunk_size=40,
        chunk_overlap=5
    )

    chunks = chunker.split_document(document)

    assert chunks[0].metadata["filename"] == "ml.txt"
    assert chunks[0].metadata["chunk_index"] == 0


def test_invalid_chunk_size():

    try:
        TextChunker(chunk_size=0)
        assert False

    except ValueError:
        assert True
