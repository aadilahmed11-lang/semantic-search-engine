
import numpy as np
import pytest

from semantic_search.embeddings import EmbeddingModel


@pytest.fixture(scope="module")
def embedding_model():

    return EmbeddingModel()


def test_single_embedding(embedding_model):

    vector = embedding_model.embed_text(
        "Artificial intelligence is transforming technology."
    )

    assert vector.shape == (384,)
    assert vector.dtype == np.float32


def test_multiple_embeddings(embedding_model):

    texts = [
        "Python is a programming language.",
        "Machine learning uses data to learn patterns.",
        "Deep learning uses neural networks."
    ]

    vectors = embedding_model.embed_texts(texts)

    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32


def test_embedding_dimension(embedding_model):

    assert embedding_model.get_dimension() == 384


def test_empty_text(embedding_model):

    with pytest.raises(ValueError):
        embedding_model.embed_text("")


def test_empty_text_list(embedding_model):

    with pytest.raises(ValueError):
        embedding_model.embed_texts([])
