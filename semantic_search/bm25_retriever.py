
import re

from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self):
        self.documents = []
        self.tokenized_documents = []
        self.bm25 = None

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    def build_index(self, documents):

        self.documents = documents

        self.tokenized_documents = [
            self.tokenize(document.content)
            for document in documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

    def search(self, query, top_k=5):

        if self.bm25 is None:
            raise ValueError("BM25 index has not been built.")

        query_tokens = self.tokenize(query)

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            results.append(
                (self.documents[index], float(scores[index]))
            )

        return results
