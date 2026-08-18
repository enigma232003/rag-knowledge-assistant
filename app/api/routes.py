from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from app.schemas.rag import IngestRequest, IngestResponse, QueryRequest, QueryResponse, EvaluationMetrics
from app.services.rag_engine import RAGEngine
from app.services.evaluator import RAGEvaluator

router = APIRouter()
rag_engine = RAGEngine()

@router.post("/ingest", response_model=IngestResponse)
def ingest_text_document(request: IngestRequest):
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")
    
    chunks_created = rag_engine.ingest_document(request.doc_name, request.content)
    return IngestResponse(
        status="success",
        doc_name=request.doc_name,
        chunks_created=chunks_created,
        message=f"Successfully indexed {chunks_created} document chunks."
    )

@router.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    return rag_engine.generate_answer(request)

@router.post("/evaluate", response_model=EvaluationMetrics)
def evaluate_rag(response: QueryResponse):
    return RAGEvaluator.evaluate_response(response)
