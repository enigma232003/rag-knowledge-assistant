# Production RAG Knowledge Assistant 🤖📚

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0%2B-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade Retrieval-Augmented Generation (RAG) assistant designed for document ingestion, semantic chunking, vector similarity search, citation verification, and automated RAG Triad evaluation.

---

## 🌟 Key Features

- **Document Ingestion & Chunking**: Recursive semantic text chunking with configurable overlap.
- **Vector Search Engine**: High-performance TF-IDF & Cosine Similarity vector store with ChromaDB abstraction interface.
- **Source Citation Verification**: Every answer generated includes exact document references, chunk IDs, and snippet text.
- **RAG Triad Evaluation**: Built-in automated evaluator calculating **Faithfulness**, **Answer Relevance**, and **Citation Precision**.
- **RESTful API**: Clean FastAPI backend endpoints with OpenAPI/Swagger documentation.
- **Containerized Deployment**: Ready for production deployment using Docker & Docker Compose.

---

## 🏗️ Architecture Overview

```mermaid
graph TD
    A[User / Client Request] --> B[FastAPI REST API /api/v1]
    B --> C{Action}
    C -->|POST /ingest| D[Document Chunker]
    D --> E[Vector Store Indexing]
    C -->|POST /query| F[Vector Similarity Search]
    E --> F
    F --> G[Context Synthesizer & Citation Builder]
    G --> H[Response Generator]
    C -->|POST /evaluate| I[RAG Triad Evaluator]
    H --> I
    I --> J[JSON Evaluation Report]
```

---

## 🚀 Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/enigma232003/rag-knowledge-assistant.git
cd rag-knowledge-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration

Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

### 3. Run Locally

```bash
uvicorn app.main:app --reload --port 8000
```
Interactive API documentation will be available at `http://localhost:8000/docs`.

---

## 📖 API Usage Examples

### Document Ingestion (`POST /api/v1/ingest`)

```bash
curl -X POST "http://localhost:8000/api/v1/ingest" \
     -H "Content-Type: application/json" \
     -d '{
       "doc_name": "rag_architecture.md",
       "content": "Retrieval-Augmented Generation (RAG) enhances LLM outputs by fetching relevant context chunks from external vector stores prior to inference."
     }'
```

### Querying with Citations (`POST /api/v1/query`)

```bash
curl -X POST "http://localhost:8000/api/v1/query" \
     -H "Content-Type: application/json" \
     -d '{
       "question": "What is Retrieval-Augmented Generation?",
       "top_k": 3
     }'
```

### Evaluation (`POST /api/v1/evaluate`)

```bash
curl -X POST "http://localhost:8000/api/v1/evaluate" \
     -H "Content-Type: application/json" \
     -d '{ ... query_response_json ... }'
```

---

## 🧪 Running Automated Tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker Deployment

```bash
docker-compose up --build -d
```

---

## 🛡️ License

Distributed under the MIT License. See `LICENSE` for details.
