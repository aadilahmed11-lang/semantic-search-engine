
from semantic_search.pipeline import SemanticSearchPipeline

pipeline = SemanticSearchPipeline(top_k=5)

pipeline.build_index(
    documents_dir="data/test_uploads"
)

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
    results = pipeline.search(test["query"], top_k=3)

    predicted = (
        results[0][0].metadata["filename"]
        if results else None
    )

    expected = test["expected"]

    success = predicted == expected
    correct += int(success)

    print("\nQuery:", test["query"])
    print("Expected:", expected)
    print("Predicted:", predicted)
    print("Correct:", success)

print("\nTOP-1 ACCURACY:", correct / len(test_cases))
