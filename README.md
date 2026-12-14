# Semantic Search Engine

A Python-based Semantic Search Engine that retrieves relevant documents based on their meaning rather than relying only on exact keyword matches.

The project combines **Sentence Transformers, FAISS, BM25, Hybrid Search, Reciprocal Rank Fusion (RRF), and Query Expansion** to improve document retrieval.

## Project Overview

Traditional keyword-based search systems depend heavily on matching exact words. However, users often express queries differently from how information is written in documents.

This project addresses that limitation by generating text embeddings and comparing semantic similarity between user queries and document content.

It also combines semantic retrieval with keyword-based retrieval to provide a more comprehensive search mechanism.

## Key Features

- **Document Loading:** Recursively loads text documents from directories.
- **Tokenization:** Uses Hugging Face tokenizers to process text.
- **Text Chunking:** Splits documents into smaller chunks with configurable overlap.
- **Text Embeddings:** Generates 384-dimensional vector representations using Sentence Transformers.
- **Cosine Similarity:** Measures semantic similarity between vectors.
- **FAISS Vector Search:** Performs efficient similarity-based retrieval.
- **BM25 Retrieval:** Implements keyword-based document retrieval.
- **Hybrid Search:** Combines semantic and keyword retrieval.
- **Reciprocal Rank Fusion:** Merges ranked results from multiple retrieval methods.
- **Query Expansion:** Adds related terms to improve keyword matching.
- **Document Upload:** Supports uploading multiple TXT files through the interface.
- **Retrieval Diagnostics:** Displays retrieved content, similarity scores, and document metadata.
- **Retrieval Evaluation:** Evaluates retrieval performance using Top-1 accuracy.
- **Automated Testing:** Includes a test suite with 37 passing tests.

## System Architecture

```text
                 USER
                   |
                   v
             Search Query
                   |
                   v
          Query Expansion
                   |
          +--------+--------+
          |                 |
          v                 v
    Original Query    Expanded Query
          |                 |
          v                 v
     FAISS Search       BM25 Search
          |                 |
          +--------+--------+
                   |
                   v
       Reciprocal Rank Fusion
                   |
                   v
          Ranked Documents
                   |
                   v
          Search Results
                   |
                   v
          Streamlit UI
```

### Document Processing Pipeline

```text
        TXT Documents
               |
               v
        Document Loader
               |
               v
          Tokenization
               |
               v
          Text Chunking
               |
               v
       Sentence Transformers
               |
               v
        Text Embeddings
               |
               v
          FAISS Index
               |
               v
        Semantic Retrieval
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Sentence Transformers | Text embedding generation |
| Hugging Face Transformers | Tokenization |
| PyTorch | Deep learning backend |
| NumPy | Vector operations and similarity calculations |
| FAISS CPU | Vector indexing and similarity search |
| rank-bm25 | Keyword-based retrieval |
| Streamlit | Interactive web interface |
| Pytest | Automated testing |

### Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

- Generates 384-dimensional embeddings.
- Runs locally using CPU.
- Converts text into numerical vector representations.
- Supports semantic similarity comparisons.

## Project Structure

```text
semantic-search-engine/
│
├── semantic_search/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── tokenizer.py
│   ├── embeddings.py
│   ├── similarity.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── pipeline.py
│   ├── bm25_retriever.py
│   ├── hybrid_retriever.py
│   └── query_expander.py
│
├── data/
│   ├── raw/
│   │   └── sample_documents/
│   ├── processed/
│   └── test_uploads/
│
├── storage/
│   └── faiss_index/
│
├── tests/
│   ├── test_document_loader.py
│   ├── test_text_splitter.py
│   ├── test_embeddings.py
│   ├── test_similarity.py
│   ├── test_vector_store.py
│   ├── test_retriever.py
│   ├── demo_chunking.py
│   ├── demo_embeddings.py
│   ├── demo_similarity.py
│   ├── demo_vector_store.py
│   ├── demo_pipeline.py
│   ├── debug_retrieval.py
│   ├── evaluate_retrieval.py
│   ├── test_bm25.py
│   ├── test_hybrid_retriever.py
│   ├── evaluate_hybrid.py
│   └── test_query_expander.py
│
├── app.py
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```

*Note: The structure above highlights the main project files. Your local repository may contain additional supporting files.*

## Installation and Setup

### Prerequisites

- Python 3.10 or later (Python 3.13.1 was used during development).
- Git.
- Internet connection for downloading the embedding model during initial setup.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/semantic-search-engine.git
cd semantic-search-engine
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Run the Application

```powershell
streamlit run app.py
```

The application will open in your browser, typically at:

```text
http://localhost:8501
```

## How to Use

1. Start the Streamlit application.
2. Upload one or more TXT documents.
3. Allow the application to process and index the documents.
4. Enter a search query.
5. View the most relevant retrieved documents.
6. Examine similarity scores and document content using the diagnostics section.

## Retrieval Methods

### 1. Semantic Search

Uses Sentence Transformers to convert documents and queries into embeddings.

FAISS performs vector similarity search to retrieve semantically relevant documents.

### 2. BM25 Keyword Search

Uses the BM25 ranking algorithm to retrieve documents based on keyword relevance.

### 3. Hybrid Search

Combines semantic retrieval and keyword retrieval to benefit from both approaches.

### 4. Reciprocal Rank Fusion (RRF)

Combines rankings from different retrieval methods using:

\[
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
\]

Where:

- \(d\) = Document.
- \(R\) = Retrieval systems.
- \(k\) = Ranking constant (60 in this implementation).
- \(rank_r(d)\) = Rank of the document in a retrieval system.

### 5. Query Expansion

Expands the original query with related terms using a predefined synonym dictionary.

The original query is used for semantic retrieval, while the expanded query is used for BM25 retrieval.

## Evaluation

The project includes retrieval evaluation scripts that compare predicted documents against expected documents.

**Evaluation metric:** Top-1 Accuracy

\[
Accuracy = \frac{\text{Correct Predictions}}{\text{Total Queries}} \times 100
\]

Initial evaluation results on the three-query sample dataset:

| Retrieval Method | Top-1 Accuracy |
|---|---:|
| FAISS Semantic Search | 66.67% |
| Hybrid Search | 66.67% |
| Hybrid Search + Query Expansion | 100% |

The final result is based on a small experimental dataset of three queries. It demonstrates the implementation, not guaranteed real-world retrieval performance.

## Running Tests

Run the complete test suite:

```powershell
pytest -v
```

**Latest test result:** 37 passed.

## Learning Outcomes

Through this project, I gained practical experience with:

- Text preprocessing and tokenization.
- Token-based document chunking.
- Dense vector representations and embeddings.
- Cosine similarity and vector mathematics.
- FAISS vector indexing and retrieval.
- BM25 keyword search.
- Hybrid information retrieval.
- Reciprocal Rank Fusion.
- Query expansion.
- Retrieval evaluation and automated testing.
- Building an interactive application using Streamlit.

## Future Applications

The concepts implemented in this project provide a foundation for:

- Retrieval-Augmented Generation (RAG).
- Document Question Answering Systems.
- Enterprise Knowledge Search.
- AI-powered Research Assistants.
- Personal Knowledge Management Systems.



*Built as a hands-on learning project to understand semantic search and information retrieval concepts used in modern AI and RAG systems.*
