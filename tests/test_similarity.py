
import numpy as np
import pytest

from semantic_search.similarity import (
    normalize_vectors,
    cosine_similarity
)


def test_normalize_vector():

    vector = np.array([3, 4])

    normalized = normalize_vectors(vector)

    assert np.isclose(np.linalg.norm(normalized), 1.0)


def test_normalize_multiple_vectors():

    vectors = np.array([
        [3, 4],
        [5, 12]
    ])

    normalized = normalize_vectors(vectors)

    magnitudes = np.linalg.norm(normalized, axis=1)

    assert np.allclose(magnitudes, [1.0, 1.0])


def test_cosine_similarity_identical_vectors():

    A = np.array([1, 2, 3])
    B = np.array([1, 2, 3])

    score = cosine_similarity(A, B)

    assert np.isclose(score, 1.0)


def test_cosine_similarity_orthogonal_vectors():

    A = np.array([1, 0])
    B = np.array([0, 1])

    score = cosine_similarity(A, B)

    assert np.isclose(score, 0.0)


def test_cosine_similarity_opposite_vectors():

    A = np.array([1, 0])
    B = np.array([-1, 0])

    score = cosine_similarity(A, B)

    assert np.isclose(score, -1.0)


def test_query_against_multiple_vectors():

    query = np.array([1, 0])

    documents = np.array([
        [1, 0],
        [0, 1],
        [-1, 0]
    ])

    scores = cosine_similarity(query, documents)

    assert scores.shape == (3,)
    assert np.allclose(scores, [1.0, 0.0, -1.0])


def test_zero_vector_rejected():

    with pytest.raises(ValueError):
        normalize_vectors(np.array([0, 0]))


def test_dimension_mismatch():

    with pytest.raises(ValueError):
        cosine_similarity(
            np.array([1, 2]),
            np.array([1, 2, 3])
        )
