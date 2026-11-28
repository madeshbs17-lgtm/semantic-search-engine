# Semantic Search Engine

A document-based semantic search application built using Python, Sentence Transformers, ChromaDB, and Streamlit.

## Features

- Upload multiple text documents.
- Split documents into overlapping text chunks.
- Generate embeddings using Sentence Transformers.
- Store embeddings in ChromaDB.
- Perform semantic search using natural-language queries.
- Retrieve Top-K relevant chunks.
- Filter search results by document source.
- Display cosine similarity scores.

## Tech Stack

- Python
- Streamlit
- Sentence Transformers
- ChromaDB
- NumPy

## Architecture

1. Document Upload
2. Text Chunking
3. Embedding Generation
4. Vector Storage
5. Semantic Search
6. Top-K Retrieval
7. Metadata Filtering
8. Streamlit Interface

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd semantic-search-engine
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Embedding Model

`all-MiniLM-L6-v2`

## Future Improvements

- PDF document support.
- Improved chunking strategies.
- Hybrid search.
- RAG-based question answering.
- Persistent document management.

## Author

MADESH B