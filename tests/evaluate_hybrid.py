
from semantic_search.document_loader import load_documents
from semantic_search.embeddings import EmbeddingModel
from semantic_search.vector_store import FaissVectorStore
from semantic_search.retriever import SemanticRetriever
from semantic_search.bm25_retriever import BM25Retriever
from semantic_search.hybrid_retriever import HybridRetriever
from semantic_search.query_expander import QueryExpander


# Load documents
documents = load_documents("data/test_uploads")

# Initialize embedding model
embedding_model = EmbeddingModel()

# Generate embeddings
embeddings = embedding_model.embed_texts(
    [doc.content for doc in documents]
)

# Build FAISS index
vector_store = FaissVectorStore(
    dimension=embedding_model.get_dimension()
)

vector_store.add_documents(
    documents,
    embeddings
)

# Initialize semantic retriever
semantic_retriever = SemanticRetriever(
    embedding_model,
    vector_store
)

# Build BM25 index
bm25_retriever = BM25Retriever()
bm25_retriever.build_index(documents)

# Initialize hybrid retriever
hybrid_retriever = HybridRetriever(
    semantic_retriever,
    bm25_retriever
)
query_expander = QueryExpander()


test_cases = [
    {
        "query": "How can an LLM use external knowledge?",
        "expected": "rag.txt",
    },
    {
        "query": "How do computers identify patterns?",
        "expected": "machine_learning.txt",
    },
    {
        "query": "How can I automate tasks using code?",
        "expected": "python.txt",
    },
]


correct = 0

for test in test_cases:

    expanded_query = query_expander.expand(test["query"])

    print(f"\nOriginal query: {test['query']}")
    print(f"Expanded query: {expanded_query}")

    results = hybrid_retriever.search(
    query=test["query"],
    expanded_query=expanded_query,
    top_k=3
    )
    predicted = (
        results[0][0].metadata["filename"]
        if results else None
    )

    expected = test["expected"]

    success = predicted == expected

    correct += int(success)

    print("\n" + "=" * 60)
    print("QUERY:", test["query"])
    print("EXPECTED:", expected)
    print("PREDICTED:", predicted)
    print("CORRECT:", success)

    print("\nFULL RANKING:")

    for rank, (document, score) in enumerate(
        results,
        start=1
    ):
        print(
            f"{rank}. {document.metadata['filename']} "
            f"| RRF Score: {score:.6f}"
        )


accuracy = correct / len(test_cases)

print("\n" + "=" * 60)
print("HYBRID SEARCH TOP-1 ACCURACY:", f"{accuracy:.2%}")
print("=" * 60)
