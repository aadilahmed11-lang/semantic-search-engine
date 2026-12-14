
class HybridRetriever:

    def __init__(
        self,
        semantic_retriever,
        bm25_retriever,
        rrf_k=60
    ):
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def search(self, query, top_k=5, expanded_query=None):

        # Semantic search uses the original query
        semantic_results = self.semantic_retriever.search(
            query,
            top_k=top_k
        )

        # BM25 uses the expanded query when provided
        keyword_query = expanded_query if expanded_query else query

        bm25_results = self.bm25_retriever.search(
            keyword_query,
            top_k=top_k
        )

        rrf_scores = {}
        documents = {}

        # Combine semantic rankings
        for rank, (document, score) in enumerate(
            semantic_results,
            start=1
        ):
            key = document.metadata["filename"]
            documents[key] = document

            rrf_scores[key] = (
                rrf_scores.get(key, 0)
                + 1 / (self.rrf_k + rank)
            )

        # Combine BM25 rankings
        for rank, (document, score) in enumerate(
            bm25_results,
            start=1
        ):
            key = document.metadata["filename"]
            documents[key] = document

            rrf_scores[key] = (
                rrf_scores.get(key, 0)
                + 1 / (self.rrf_k + rank)
            )

        ranked_documents = sorted(
            rrf_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            (documents[key], score)
            for key, score in ranked_documents[:top_k]
        ]
