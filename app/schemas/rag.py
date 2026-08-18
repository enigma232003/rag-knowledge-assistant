from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class DocumentChunk(BaseModel):
    chunk_id: str
    doc_name: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class IngestRequest(BaseModel):
    doc_name: str
    content: str
    metadata: Optional[Dict[str, Any]] = None

class IngestResponse(BaseModel):
    status: str
    doc_name: str
    chunks_created: int
    message: str

class Citation(BaseModel):
    doc_name: str
    chunk_id: str
    snippet: str
    relevance_score: float

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3

class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: List[Citation]
    retrieval_time_ms: float
    generation_time_ms: float

class EvaluationMetrics(BaseModel):
    faithfulness_score: float
    relevance_score: float
    citation_precision: float
    overall_score: float
    details: Dict[str, Any]
