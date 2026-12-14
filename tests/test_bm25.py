
from semantic_search.document_loader import load_documents
from semantic_search.bm25_retriever import BM25Retriever


def test_bm25_retrieval():

    documents = load_documents("data/test_uploads")

    retriever = BM25Retriever()
    retriever.build_index(documents)

    results = retriever.search(
        "machine learning patterns",
        top_k=3
    )

    assert len(results) == 3

    assert (
        results[0][0].metadata["filename"]
        == "machine_learning.txt"
    )
