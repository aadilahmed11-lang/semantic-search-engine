
import json
from pathlib import Path

import faiss
import numpy as np

from semantic_search.document_loader import Document
from semantic_search.similarity import normalize_vectors


class FaissVectorStore:

    def __init__(self, dimension: int):

        if dimension <= 0:
            raise ValueError("Dimension must be positive.")

        self.dimension = dimension

        # Create an exact inner-product search index
        self.index = faiss.IndexFlatIP(dimension)

        # Keep document information in the same insertion order
        self.documents: list[Document] = []

    def add_documents(
        self,
        documents: list[Document],
        embeddings: np.ndarray
    ):

        if len(documents) == 0:
            raise ValueError("Documents cannot be empty.")

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if len(documents) != embeddings.shape[0]:
            raise ValueError(
                "Number of documents and embeddings must match."
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Embeddings must contain finite values.")

        # Normalize vectors for cosine similarity
        normalized_embeddings = normalize_vectors(embeddings)

        # Add vectors to FAISS
        self.index.add(normalized_embeddings)

        # Keep corresponding documents
        self.documents.extend(documents)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> list[tuple[Document, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional.")

        if query_embedding.shape[0] != self.dimension:
            raise ValueError("Query embedding dimension mismatch.")

        if not np.all(np.isfinite(query_embedding)):
            raise ValueError("Query embedding must contain finite values.")

        # Normalize query vector
        query_embedding = normalize_vectors(query_embedding)

        # FAISS expects a 2D query matrix
        query_embedding = query_embedding.reshape(1, -1)

        # Avoid requesting more results than available
        actual_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            actual_k
        )

        results = []

        for score, index_position in zip(
            scores[0],
            indices[0]
        ):

            if index_position == -1:
                continue

            document = self.documents[index_position]

            results.append(
                (document, float(score))
            )

        return results

    def save(self, directory: str | Path):

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "index.faiss"
        documents_path = directory / "documents.json"

        # Save FAISS index
        faiss.write_index(
            self.index,
            str(index_path)
        )

        # Save document content and metadata
        document_data = [
            {
                "content": document.content,
                "metadata": document.metadata
            }
            for document in self.documents
        ]

        documents_path.write_text(
            json.dumps(document_data, indent=4),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path):

        directory = Path(directory)

        index_path = directory / "index.faiss"
        documents_path = directory / "documents.json"

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}"
            )

        if not documents_path.exists():
            raise FileNotFoundError(
                f"Document metadata not found: {documents_path}"
            )

        # Load FAISS index
        index = faiss.read_index(str(index_path))

        # Create vector store with the saved dimension
        store = cls(index.d)

        store.index = index

        # Load corresponding documents
        document_data = json.loads(
            documents_path.read_text(encoding="utf-8")
        )

        store.documents = [
            Document(
                content=item["content"],
                metadata=item["metadata"]
            )
            for item in document_data
        ]

        if store.index.ntotal != len(store.documents):
            raise ValueError(
                "FAISS index and document metadata counts do not match."
            )

        return store

    def count(self) -> int:

        return self.index.ntotal
