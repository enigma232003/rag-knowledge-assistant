import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services.chunker import DocumentChunker
from app.services.vector_store import VectorStore
from app.services.rag_engine import RAGEngine
from app.schemas.rag import QueryRequest

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_document_chunker():
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
    text = "Artificial Intelligence is transforming software development. Machine learning models extract patterns from high-dimensional data.\n\nRetrieval Augmented Generation combines vector search with generative language models."
    chunks = chunker.split_text(text, doc_name="ai_overview.txt")
    assert len(chunks) >= 2
    assert chunks[0].doc_name == "ai_overview.txt"

def test_vector_store_search():
    vs = VectorStore()
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    chunks = chunker.split_text("Python is a high-level programming language used widely in Machine Learning and Data Science.", doc_name="python_guide.txt")
    vs.add_chunks(chunks)
    
    results = vs.search("programming language machine learning", top_k=1)
    assert len(results) == 1
    assert results[0].doc_name == "python_guide.txt"
    assert results[0].relevance_score > 0.0

def test_rag_end_to_end_api():
    ingest_payload = {
        "doc_name": "ai_architecture.md",
        "content": "RAG architectures use vector databases like ChromaDB or FAISS to retrieve relevant context chunks before querying LLMs. This mitigates hallucination and enables verifiable source citations."
    }
    ingest_res = client.post("/api/v1/ingest", json=ingest_payload)
    assert ingest_res.status_code == 200
    assert ingest_res.json()["status"] == "success"

    query_payload = {"question": "How does RAG mitigate hallucination?", "top_k": 2}
    query_res = client.post("/api/v1/query", json=query_payload)
    assert query_res.status_code == 200
    res_json = query_res.json()
    assert "hallucination" in res_json["answer"].lower() or len(res_json["citations"]) > 0

    eval_res = client.post("/api/v1/evaluate", json=res_json)
    assert eval_res.status_code == 200
    assert eval_res.json()["overall_score"] >= 0.0
