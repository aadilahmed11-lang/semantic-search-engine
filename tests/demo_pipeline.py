
from semantic_search.pipeline import SemanticSearchPipeline


def main():

    print("=" * 55)
    print("SEMANTIC SEARCH ENGINE")
    print("=" * 55)

    # Step 1: Initialize pipeline
    pipeline = SemanticSearchPipeline(top_k=3)

    # Step 2: Load documents, chunk, embed and build FAISS index
    statistics = pipeline.build_index()

    print("\nIndex Statistics:")
    print(statistics)

    # Step 3: Search
    query = "How do computers learn from data?"

    print("\nSearch Query:", query)

    results = pipeline.search(query)

    print("\nSearch Results:")

    for rank, (document, score) in enumerate(results, start=1):

        print("\n" + "-" * 50)
        print("Rank:", rank)
        print("Similarity:", round(score, 4))
        print("Source:", document.metadata["filename"])
        print("Chunk:", document.metadata["chunk_index"])
        print("Content:", document.content)

    # Step 4: Test filtering
    print("\nTesting filename filter...")

    filtered_results = pipeline.search(
        query,
        filename="machine_learning.txt"
    )

    print("Filtered results:", len(filtered_results))

    # Step 5: Test index persistence
    print("\nTesting index reload...")

    new_pipeline = SemanticSearchPipeline(top_k=3)

    vector_count = new_pipeline.load_index()

    print("Reloaded vectors:", vector_count)

    # Step 6: Search using reloaded pipeline
    reloaded_results = new_pipeline.search(query)

    print("\nResults after reloading:", len(reloaded_results))

    print("\n" + "=" * 55)
    print("SEMANTIC SEARCH PIPELINE COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()

