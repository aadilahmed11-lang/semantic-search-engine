
from semantic_search.pipeline import SemanticSearchPipeline

pipeline = SemanticSearchPipeline(top_k=5)

stats = pipeline.build_index(
    documents_dir="data/test_uploads"
)
print("\nINDEX STATISTICS")
print(stats)

queries = [
    "How can an LLM use external knowledge?",
    "How do computers identify patterns?",
    "How can I automate tasks using code?"
]

for query in queries:
    print("\n" + "=" * 60)
    print("QUERY:", query)
    print("=" * 60)

    results = pipeline.search(query, top_k=5)

    print("RESULT COUNT:", len(results))

    for rank, (document, score) in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Filename: {document.metadata.get('filename')}")
        print(f"Score: {score:.4f}")
        print(f"Content: {document.content[:200]}")
