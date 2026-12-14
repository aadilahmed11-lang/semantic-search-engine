
import numpy as np


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """
    Normalize one vector or multiple vectors.

    Every non-zero vector will have magnitude 1.
    """

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim not in (1, 2):
        raise ValueError(
            "Input must be a 1D or 2D array."
        )

    if not np.all(np.isfinite(vectors)):
        raise ValueError("Vectors must contain finite values.")

    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
        single_vector = True
    else:
        single_vector = False

    magnitudes = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    if np.any(magnitudes == 0):
        raise ValueError("Cannot normalize a zero vector.")

    normalized = vectors / magnitudes

    if single_vector:
        return normalized[0]

    return normalized


def cosine_similarity(
    vector_a: np.ndarray,
    vector_b: np.ndarray
) -> float | np.ndarray:
    """
    Calculate cosine similarity.

    vector_a: One query vector with shape (dimensions,).

    vector_b:
        One vector with shape (dimensions,)
        OR multiple vectors with shape (number_of_vectors, dimensions).
    """

    vector_a = np.asarray(vector_a, dtype=np.float32)
    vector_b = np.asarray(vector_b, dtype=np.float32)

    if vector_a.ndim != 1:
        raise ValueError("vector_a must be one-dimensional.")

    if vector_b.ndim not in (1, 2):
        raise ValueError("vector_b must be one-dimensional or two-dimensional.")

    if vector_b.shape[-1] != vector_a.shape[0]:
        raise ValueError("Vector dimensions must match.")

    if not np.all(np.isfinite(vector_a)) or not np.all(np.isfinite(vector_b)):
        raise ValueError("Vectors must contain finite values.")

    norm_a = np.linalg.norm(vector_a)

    if norm_a == 0:
        raise ValueError("vector_a cannot be a zero vector.")

    norm_b = np.linalg.norm(vector_b, axis=-1)

    if np.any(norm_b == 0):
        raise ValueError("vector_b cannot contain zero vectors.")

    dot_product = np.dot(vector_b, vector_a)

    similarity = dot_product / (norm_b * norm_a)

    if vector_b.ndim == 1:
        return float(similarity)

    return similarity
