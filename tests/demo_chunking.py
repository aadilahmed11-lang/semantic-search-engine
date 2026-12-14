from semantic_search.document_loader import load_documents
from semantic_search.text_splitter import TextChunker


documents = load_documents("data/raw/sample_documents")

chunker = TextChunker(
    chunk_size=20,
    chunk_overlap=5
)

chunks = chunker.split_documents(documents)

print("Original documents:", len(documents))
print("Generated chunks:", len(chunks))

for chunk in chunks:

    print("\n------------------------------")

    print("Filename:", chunk.metadata["filename"])
    print("Chunk index:", chunk.metadata["chunk_index"])
    print("Start token:", chunk.metadata["start_token"])
    print("End token:", chunk.metadata["end_token"])

    print("Content:")
    print(chunk.content)