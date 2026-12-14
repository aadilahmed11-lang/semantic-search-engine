
from semantic_search.document_loader import load_documents
from semantic_search.text_splitter import TextChunker
from semantic_search.embeddings import EmbeddingModel


# Step 1: Load documents
documents = load_documents("data/raw/sample_documents")

print("Original documents:", len(documents))


# Step 2: Split documents into chunks
chunker = TextChunker(
    chunk_size=20,
    chunk_overlap=5
)

chunks = chunker.split_documents(documents)

print("Total chunks:", len(chunks))


# Step 3: Extract chunk text
texts = [chunk.content for chunk in chunks]


# Step 4: Load embedding model
embedding_model = EmbeddingModel()


# Step 5: Generate embeddings
vectors = embedding_model.embed_texts(texts)


# Step 6: Inspect the generated vectors
print("\nEmbedding Results")

print("Number of vectors:", len(vectors))
print("Vector dimensions:", vectors.shape)
print("Data type:", vectors.dtype)


# Step 7: Display the first vector
print("\nFirst chunk:")
print(chunks[0].content)

print("\nFirst embedding:")
print(vectors[0])


# Step 8: Verify the output
assert vectors.shape == (len(chunks), 384)

print("\nEmbedding generation successful!")
