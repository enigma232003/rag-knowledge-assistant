import math
import re
from typing import List, Tuple
from collections import Counter
from app.schemas.rag import DocumentChunk, Citation

class VectorStore:
    """In-memory Vector Store using TF-IDF and Cosine Similarity for fast, dependency-light vector search."""
    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.doc_freqs = Counter()
        self.num_docs = 0

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\w+', text.lower())

    def add_chunks(self, new_chunks: List[DocumentChunk]):
        for chunk in new_chunks:
            tokens = set(self._tokenize(chunk.content))
            for t in tokens:
                self.doc_freqs[t] += 1
            self.chunks.append(chunk)
            self.num_docs += 1

    def _vectorize(self, tokens: List[str]) -> Counter:
        tf = Counter(tokens)
        vec = Counter()
        for token, count in tf.items():
            df = self.doc_freqs.get(token, 0)
            idf = math.log((self.num_docs + 1) / (df + 1)) + 1
            vec[token] = count * idf
        return vec

    def _cosine_similarity(self, vec1: Counter, vec2: Counter) -> float:
        intersection = set(vec1.keys()) & set(vec2.keys())
        numerator = sum(vec1[x] * vec2[x] for x in intersection)
        sum1 = sum(val**2 for val in vec1.values())
        sum2 = sum(val**2 for val in vec2.values())
        denominator = math.sqrt(sum1) * math.sqrt(sum2)
        if not denominator:
            return 0.0
        return float(numerator / denominator)

    def search(self, query: str, top_k: int = 3) -> List[Citation]:
        if not self.chunks:
            return []
        
        query_tokens = self._tokenize(query)
        query_vec = self._vectorize(query_tokens)

        scores: List[Tuple[float, DocumentChunk]] = []
        for chunk in self.chunks:
            chunk_tokens = self._tokenize(chunk.content)
            chunk_vec = self._vectorize(chunk_tokens)
            sim = self._cosine_similarity(query_vec, chunk_vec)
            scores.append((sim, chunk))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_results = scores[:top_k]

        citations = []
        for sim, chunk in top_results:
            snippet = chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content
            citations.append(Citation(
                doc_name=chunk.doc_name,
                chunk_id=chunk.chunk_id,
                snippet=snippet,
                relevance_score=round(sim, 4)
            ))
        return citations
