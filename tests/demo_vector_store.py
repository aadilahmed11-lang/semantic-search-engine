
from semantic_search.document_loader import load_documents
from semantic_search.text_splitter import TextChunker
from semantic_search.embeddings import EmbeddingModel
from semantic_search.vector_store import FaissVectorStore


# 1. Load original documents
documents = load_documents("data/raw/sample_documents")

print("Original documents:", len(documents))


# 2. Split documents into chunks
chunker = TextChunker(
    chunk_size=20,
    chunk_overlap=5
)

chunks = chunker.split_documents(documents)

print("Total chunks:", len(chunks))


# 3. Generate embeddings
embedding_model = EmbeddingModel()

texts = [chunk.content for chunk in chunks]

embeddings = embedding_model.embed_texts(texts)

print("Embedding shape:", embeddings.shape)


# 4. Create FAISS vector store
vector_store = FaissVectorStore(
    dimension=embedding_model.get_dimension()
)


# 5. Add documents and embeddings
vector_store.add_documents(
    documents=chunks,
    embeddings=embeddings
)

print("\nVectors stored:", vector_store.count())


# 6. Search using a natural-language query
query = "How do computers learn from data?"

query_embedding = embedding_model.embed_text(query)

results = vector_store.search(
    query_embedding=query_embedding,
    top_k=3
)


# 7. Display search results
print("\nSearch query:", query)

for rank, (document, score) in enumerate(results, start=1):

    print("\n------------------------------")

    print("Rank:", rank)
    print("Similarity:", round(score, 4))
    print("Filename:", document.metadata["filename"])
    print("Chunk:", document.metadata["chunk_index"])
    print("Content:", document.content)


# 8. Save the index
vector_store.save("storage/faiss_index")

print("\nFAISS index saved successfully!")


# 9. Reload the saved index
loaded_store = FaissVectorStore.load(
    "storage/faiss_index"
)

print("Reloaded vector count:", loaded_store.count())


# 10. Search again using the reloaded index
loaded_results = loaded_store.search(
    query_embedding,
    top_k=3
)

print("\nSearch after reloading:")

for rank, (document, score) in enumerate(
    loaded_results,
    start=1
):

    print(
        rank,
        document.metadata["filename"],
        round(score, 4)
    )


print("\nFAISS demonstration completed successfully!")
