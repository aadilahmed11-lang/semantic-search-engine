
import numpy as np
import pytest

from semantic_search.document_loader import Document
from semantic_search.vector_store import FaissVectorStore


@pytest.fixture
def sample_store():

    store = FaissVectorStore(dimension=3)

    documents = [
        Document(
            content="Python programming",
            metadata={"filename": "python.txt"}
        ),
        Document(
            content="Machine learning",
            metadata={"filename": "ml.txt"}
        ),
        Document(
            content="Weather forecast",
            metadata={"filename": "weather.txt"}
        )
    ]

    embeddings = np.array([
        [1, 0, 0],
        [0.8, 0.6, 0],
        [0, 0, 1]
    ], dtype=np.float32)

    store.add_documents(documents, embeddings)

    return store


def test_add_documents(sample_store):

    assert sample_store.count() == 3


def test_search_returns_top_results(sample_store):

    query = np.array([1, 0, 0], dtype=np.float32)

    results = sample_store.search(query, top_k=2)

    assert len(results) == 2

    assert results[0][0].content == "Python programming"

    assert results[0][1] == pytest.approx(1.0)


def test_search_top_k_larger_than_index(sample_store):

    query = np.array([1, 0, 0], dtype=np.float32)

    results = sample_store.search(query, top_k=10)

    assert len(results) == 3


def test_search_empty_index():

    store = FaissVectorStore(dimension=3)

    query = np.array([1, 0, 0], dtype=np.float32)

    assert store.search(query, top_k=2) == []


def test_save_and_load(sample_store, tmp_path):

    sample_store.save(tmp_path)

    loaded_store = FaissVectorStore.load(tmp_path)

    assert loaded_store.count() == 3

    query = np.array([1, 0, 0], dtype=np.float32)

    results = loaded_store.search(query, top_k=1)

    assert results[0][0].content == "Python programming"


def test_dimension_mismatch(sample_store):

    query = np.array([1, 0], dtype=np.float32)

    with pytest.raises(ValueError):
        sample_store.search(query, top_k=2)


def test_invalid_top_k(sample_store):

    query = np.array([1, 0, 0], dtype=np.float32)

    with pytest.raises(ValueError):
        sample_store.search(query, top_k=0)


def test_invalid_embedding_count():

    store = FaissVectorStore(dimension=3)

    documents = [
        Document(
            content="Test document",
            metadata={}
        )
    ]

    embeddings = np.array([
        [1, 0, 0],
        [0, 1, 0]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_documents(documents, embeddings)
