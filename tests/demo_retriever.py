
from semantic_search.document_loader import load_documents
from semantic_search.text_splitter import TextChunker
from semantic_search.embeddings import EmbeddingModel
from semantic_search.vector_store import FaissVectorStore
from semantic_search.retriever import SemanticRetriever
from semantic_search.config import RAW_DATA_DIR, FAISS_INDEX_DIR


def main():

    print("Loading documents...")
    documents = load_documents(
        RAW_DATA_DIR / "sample_documents"
    )

    print("Splitting documents...")
    chunker = TextChunker(
        chunk_size=20,
        chunk_overlap=5
    )
    chunks = chunker.split_documents(documents)

    print("Loading embedding model...")
    embedding_model = EmbeddingModel()

    print("Generating embeddings...")
    embeddings = embedding_model.embed_texts(
        [chunk.content for chunk in chunks]
    )

    print("Creating FAISS vector store...")
    vector_store = FaissVectorStore(
        dimension=embedding_model.get_dimension()
    )

    vector_store.add_documents(chunks, embeddings)

    vector_store.save(FAISS_INDEX_DIR)

    print("Creating semantic retriever...")
    retriever = SemanticRetriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        top_k=3
    )

    query = "How do computers learn from data?"

    print("\nSearch query:", query)
    print("\nTop results:\n")

    results = retriever.search(query)

    for rank, (document, score) in enumerate(results, start=1):
        print("-" * 50)
        print("Rank:", rank)
        print("Similarity:", round(score, 4))
        print("Filename:", document.metadata["filename"])
        print("Chunk:", document.metadata["chunk_index"])
        print("Content:", document.content)

    print("\nTesting similarity threshold...")

    filtered_results = retriever.search(
        query,
        score_threshold=0.5
    )

    print("Results above threshold:", len(filtered_results))

    print("\nTesting filename filtering...")

    filename_results = retriever.search(
        query,
        filename="machine_learning.txt"
    )

    print("Results from machine_learning.txt:")

    for document, score in filename_results:
        print(
            round(score, 4),
            document.metadata["filename"],
            document.metadata["chunk_index"]
        )

    print("\nRetriever demonstration completed successfully!")


if __name__ == "__main__":
    main()
