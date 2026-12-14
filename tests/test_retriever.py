
import numpy as np
import pytest

from semantic_search.document_loader import Document
from semantic_search.vector_store import FaissVectorStore
from semantic_search.retriever import SemanticRetriever


class FakeEmbeddingModel:

    def embed_text(self, text):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


@pytest.fixture
def retriever():

    documents = [
        Document(
            content="Machine learning learns from data.",
            metadata={"filename": "machine_learning.txt"}
        ),
        Document(
            content="Artificial intelligence includes machine learning.",
            metadata={"filename": "ai.txt"}
        ),
        Document(
            content="Weather conditions change daily.",
            metadata={"filename": "weather.txt"}
        )
    ]

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 0.0, 1.0]
        ],
        dtype=np.float32
    )

    vector_store = FaissVectorStore(dimension=3)
    vector_store.add_documents(documents, embeddings)

    return SemanticRetriever(
        embedding_model=FakeEmbeddingModel(),
        vector_store=vector_store,
        top_k=2
    )


def test_basic_search(retriever):

    results = retriever.search("How does AI learn?")

    assert len(results) == 2
    assert results[0][1] >= results[1][1]


def test_top_k_override(retriever):

    results = retriever.search(
        "AI learning",
        top_k=1
    )

    assert len(results) == 1


def test_similarity_threshold(retriever):

    results = retriever.search(
        "AI learning",
        score_threshold=0.9
    )

    assert all(score >= 0.9 for _, score in results)


def test_filename_filter(retriever):

    results = retriever.search(
        "AI learning",
        filename="machine_learning.txt"
    )

    assert len(results) == 1
    assert results[0][0].metadata["filename"] == "machine_learning.txt"


def test_combined_filters(retriever):

    results = retriever.search(
        "AI learning",
        top_k=2,
        score_threshold=0.5,
        filename="machine_learning.txt"
    )

    assert len(results) == 1
    assert results[0][1] >= 0.5


def test_empty_query(retriever):

    with pytest.raises(ValueError):
        retriever.search("   ")


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):
        retriever.search("AI", top_k=0)


def test_invalid_threshold(retriever):

    with pytest.raises(ValueError):
        retriever.search("AI", score_threshold=1.5)
