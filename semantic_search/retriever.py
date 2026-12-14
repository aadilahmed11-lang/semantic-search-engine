
from semantic_search.embeddings import EmbeddingModel
from semantic_search.vector_store import FaissVectorStore


class SemanticRetriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FaissVectorStore,
        top_k: int = 5
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k

    def search(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        filename: str | None = None
    ):

        # Validate query
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        # Determine number of results
        if top_k is None:
            top_k = self.top_k

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Validate similarity threshold
        if score_threshold is not None:
            if not -1.0 <= score_threshold <= 1.0:
                raise ValueError(
                    "score_threshold must be between -1 and 1."
                )

        # Convert user query into an embedding
        query_embedding = self.embedding_model.embed_text(
            query.strip()
        )

        # Retrieve enough candidates before applying filters
        if filename is not None or score_threshold is not None:
            candidate_k = self.vector_store.count()
        else:
            candidate_k = top_k

        # Search FAISS
        results = self.vector_store.search(
            query_embedding,
            top_k=candidate_k
        )

        # Apply similarity threshold
        if score_threshold is not None:
            results = [
                (document, score)
                for document, score in results
                if score >= score_threshold
            ]

        # Apply filename filter
        if filename is not None:
            results = [
                (document, score)
                for document, score in results
                if document.metadata.get("filename") == filename
            ]

        # Return only the requested number of results
        return results[:top_k]
