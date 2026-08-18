import time
from typing import List
from app.schemas.rag import QueryRequest, QueryResponse, Citation
from app.services.vector_store import VectorStore
from app.services.chunker import DocumentChunker

class RAGEngine:
    def __init__(self):
        self.chunker = DocumentChunker()
        self.vector_store = VectorStore()

    def ingest_document(self, doc_name: str, content: str) -> int:
        chunks = self.chunker.split_text(content, doc_name)
        self.vector_store.add_chunks(chunks)
        return len(chunks)

    def generate_answer(self, query: QueryRequest) -> QueryResponse:
        start_time = time.time()
        citations = self.vector_store.search(query.question, top_k=query.top_k or 3)
        retrieval_time = (time.time() - start_time) * 1000

        gen_start = time.time()
        if not citations:
            answer = "I could not find relevant information in the ingested documents to answer your question."
        else:
            context_str = "\n\n".join([f"[{c.doc_name} / {c.chunk_id}]: {c.snippet}" for c in citations])
            answer = (
                f"Based on the ingested document context, here is the answer to your query:\n\n"
                f"{citations[0].snippet}\n\n"
                f"Citations: " + ", ".join([f"[{c.doc_name} - Chunk: {c.chunk_id}]" for c in citations])
            )
        gen_time = (time.time() - gen_start) * 1000

        return QueryResponse(
            question=query.question,
            answer=answer,
            citations=citations,
            retrieval_time_ms=round(retrieval_time, 2),
            generation_time_ms=round(gen_time, 2)
        )
