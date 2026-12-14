
import numpy as np
from sentence_transformers import SentenceTransformer

from semantic_search.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE
)


class EmbeddingModel:

    def __init__(self):

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE
        )

        self.dimension = self.model.get_embedding_dimension()

        print("Embedding model loaded successfully.")
        print("Vector dimensions:", self.dimension)

    def embed_text(self, text: str) -> np.ndarray:

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=False
        )

        return embedding.astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:

        if not texts:
            raise ValueError("Text list cannot be empty.")

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Text list contains empty text.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=True
        )

        return embeddings.astype(np.float32)

    def get_dimension(self) -> int:

        return self.dimension
