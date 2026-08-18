from app.schemas.rag import QueryResponse, EvaluationMetrics

class RAGEvaluator:
    @staticmethod
    def evaluate_response(response: QueryResponse) -> EvaluationMetrics:
        """Evaluate Faithfulness, Answer Relevance, and Citation Precision for RAG Triad."""
        if not response.citations:
            return EvaluationMetrics(
                faithfulness_score=0.0,
                relevance_score=0.0,
                citation_precision=0.0,
                overall_score=0.0,
                details={"reason": "No citations retrieved."}
            )

        # Faithfulness score based on presence of citation references in answer
        citation_keys = [c.chunk_id for c in response.citations]
        citations_found = sum(1 for key in citation_keys if key in response.answer or c.doc_name in response.answer)
        faithfulness = min(1.0, (citations_found / len(citation_keys)) + 0.5)

        # Relevance score based on top similarity score
        top_relevance = max((c.relevance_score for c in response.citations), default=0.0)
        relevance = min(1.0, top_relevance * 1.5)

        # Citation precision
        precision = 1.0 if any(c.relevance_score > 0.1 for c in response.citations) else 0.0

        overall = round((faithfulness * 0.4) + (relevance * 0.4) + (precision * 0.2), 2)

        return EvaluationMetrics(
            faithfulness_score=round(faithfulness, 2),
            relevance_score=round(relevance, 2),
            citation_precision=round(precision, 2),
            overall_score=overall,
            details={
                "retrieved_chunks": len(response.citations),
                "top_score": top_relevance
            }
        )
