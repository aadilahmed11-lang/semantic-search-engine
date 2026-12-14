
from semantic_search.document_loader import Document
from semantic_search.tokenizer import TextTokenizer
from semantic_search.config import CHUNK_SIZE, CHUNK_OVERLAP


class TextChunker:

    def __init__(
        self,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.tokenizer = TextTokenizer()

    def split_document(self, document: Document) -> list[Document]:

        token_ids = self.tokenizer.encode(document.content)

        chunks = []

        start = 0

        while start < len(token_ids):

            end = start + self.chunk_size

            chunk_token_ids = token_ids[start:end]

            chunk_text = self.tokenizer.decode(
                chunk_token_ids
            ).strip()

            if chunk_text:

                chunk = Document(
                    content=chunk_text,
                    metadata={
                        **document.metadata,
                        "chunk_index": len(chunks),
                        "start_token": start,
                        "end_token": min(end, len(token_ids))
                    }
                )

                chunks.append(chunk)

            if end >= len(token_ids):
                break

            start = end - self.chunk_overlap

        return chunks

    def split_documents(
        self,
        documents: list[Document]
    ) -> list[Document]:

        all_chunks = []

        for document in documents:

            chunks = self.split_document(document)

            all_chunks.extend(chunks)

        return all_chunks
