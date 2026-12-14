
import numpy as np

from semantic_search.embeddings import EmbeddingModel
from semantic_search.similarity import (
    normalize_vectors,
    cosine_similarity
)


# Initialize embedding model
model = EmbeddingModel()


# Two semantically similar sentences
sentence_a = "I love learning artificial intelligence."
sentence_b = "I enjoy studying AI and machine learning."

# One semantically different sentence
sentence_c = "The weather is beautiful today."


# Generate embeddings
vector_a = model.embed_text(sentence_a)
vector_b = model.embed_text(sentence_b)
vector_c = model.embed_text(sentence_c)


# Calculate similarities
similarity_ab = cosine_similarity(vector_a, vector_b)
similarity_ac = cosine_similarity(vector_a, vector_c)


print("\nCosine Similarity Results")

print("Sentence A:", sentence_a)
print("Sentence B:", sentence_b)
print("Sentence C:", sentence_c)

print("\nA vs B:", similarity_ab)
print("A vs C:", similarity_ac)


# Demonstrate normalization
normalized_a = normalize_vectors(vector_a)

print("\nOriginal vector magnitude:")
print(np.linalg.norm(vector_a))

print("\nNormalized vector magnitude:")
print(np.linalg.norm(normalized_a))


# Verify normalized dot product
normalized_b = normalize_vectors(vector_b)

print("\nCosine similarity using normalized dot product:")
print(np.dot(normalized_a, normalized_b))


# Demonstrate query against multiple vectors
document_vectors = np.vstack([
    vector_a,
    vector_b,
    vector_c
])

scores = cosine_similarity(vector_a, document_vectors)

print("\nQuery against multiple vectors:")
print(scores)

print("\nSimilarity calculation successful!")
