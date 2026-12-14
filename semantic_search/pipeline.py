
from pathlib import Path

from semantic_search.config import (
    RAW_DATA_DIR,
    FAISS_INDEX_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K
)

from semantic_search.document_loader import load_documents
from semantic_search.text_splitter import TextChunker
from semantic_search.embeddings import EmbeddingModel
from semantic_search.vector_store import FaissVectorStore
from semantic_search.retriever import SemanticRetriever


class SemanticSearchPipeline:

    def __init__(
        self,
        embedding_model=None,
        top_k=TOP_K
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        self.embedding_model = embedding_model
        self.top_k = top_k

        self.vector_store = None
        self.retriever = None

    def build_index(
        self,
        documents_dir: str | Path = RAW_DATA_DIR / "sample_documents",
        index_dir: str | Path = FAISS_INDEX_DIR
    ):

        print("Loading documents...")

        documents = load_documents(documents_dir)

        if not documents:
            raise ValueError("No documents found.")

        print("Documents loaded:", len(documents))

        print("\nSplitting documents...")

        chunker = TextChunker(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        chunks = chunker.split_documents(documents)

        if not chunks:
            raise ValueError("No document chunks were generated.")

        print("Total chunks:", len(chunks))

        if self.embedding_model is None:
            self.embedding_model = EmbeddingModel()

        print("\nGenerating embeddings...")

        embeddings = self.embedding_model.embed_texts(
            [chunk.content for chunk in chunks]
        )

        print("Embedding shape:", embeddings.shape)

        print("\nCreating FAISS index...")

        self.vector_store = FaissVectorStore(
            dimension=self.embedding_model.get_dimension()
        )

        self.vector_store.add_documents(
            chunks,
            embeddings
        )

        self.vector_store.save(index_dir)

        print("FAISS index saved successfully.")

        self.retriever = SemanticRetriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            top_k=self.top_k
        )

        print("\nPipeline built successfully!")

        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "vectors": self.vector_store.count()
        }

    def load_index(
        self,
        index_dir: str | Path = FAISS_INDEX_DIR
    ):

        print("Loading FAISS index...")

        self.vector_store = FaissVectorStore.load(index_dir)

        if self.embedding_model is None:
            self.embedding_model = EmbeddingModel()

        if self.embedding_model.get_dimension() != self.vector_store.dimension:
            raise ValueError(
                "Embedding model dimension does not match FAISS index."
            )

        self.retriever = SemanticRetriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            top_k=self.top_k
        )

        print("Index loaded successfully.")

        return self.vector_store.count()

    def search(
        self,
        query,
        top_k=None,
        score_threshold=None,
        filename=None
    ):

        if self.retriever is None:
            raise RuntimeError(
                "Build or load the index before searching."
            )

        return self.retriever.search(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            filename=filename
        )
