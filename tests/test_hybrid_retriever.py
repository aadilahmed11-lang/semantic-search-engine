
from semantic_search.document_loader import load_documents
from semantic_search.embeddings import EmbeddingModel
from semantic_search.vector_store import FaissVectorStore
from semantic_search.retriever import SemanticRetriever
from semantic_search.bm25_retriever import BM25Retriever
from semantic_search.hybrid_retriever import HybridRetriever


def test_hybrid_retrieval():

    # 1. Load documents
    documents = load_documents("data/test_uploads")

    # 2. Load embedding model
    embedding_model = EmbeddingModel()

    # 3. Generate embeddings
    embeddings = embedding_model.embed_texts(
        [doc.content for doc in documents]
    )

    # 4. Create FAISS vector store
    vector_store = FaissVectorStore(
        dimension=embedding_model.get_dimension()
    )

    # 5. Add documents and embeddings
    vector_store.add_documents(
        documents,
        embeddings
    )

    # 6. Create semantic retriever
    semantic_retriever = SemanticRetriever(
        embedding_model,
        vector_store
    )

    # 7. Build BM25 index
    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(documents)

    # 8. Combine both retrievers
    hybrid_retriever = HybridRetriever(
        semantic_retriever,
        bm25_retriever
    )

    # 9. Search
    results = hybrid_retriever.search(
        "How do computers identify patterns?",
        top_k=3
    )

    # 10. Validate results
    assert len(results) == 3

    assert (
        results[0][0].metadata["filename"]
        == "machine_learning.txt"
    )
