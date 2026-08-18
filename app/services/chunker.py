import re
import uuid
from typing import List
from app.schemas.rag import DocumentChunk

class DocumentChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str, doc_name: str) -> List[DocumentChunk]:
        """Split text into overlapping chunks recursively using paragraph and sentence boundaries."""
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""
        chunk_idx = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current_chunk) + len(para) <= self.chunk_size:
                current_chunk += ("\n\n" if current_chunk else "") + para
            else:
                if current_chunk:
                    chunk_id = f"{doc_name}_chunk_{chunk_idx}_{uuid.uuid4().hex[:6]}"
                    chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        doc_name=doc_name,
                        content=current_chunk,
                        metadata={"chunk_index": chunk_idx, "char_length": len(current_chunk)}
                    ))
                    chunk_idx += 1
                    # Retain overlap from end of current chunk
                    current_chunk = current_chunk[-self.chunk_overlap:] + "\n\n" + para
                else:
                    # Single paragraph exceeds chunk size, split by sentences
                    sentences = re.split(r'(?<=[.!?]) +', para)
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) <= self.chunk_size:
                            current_chunk += (" " if current_chunk else "") + sentence
                        else:
                            if current_chunk:
                                chunk_id = f"{doc_name}_chunk_{chunk_idx}_{uuid.uuid4().hex[:6]}"
                                chunks.append(DocumentChunk(
                                    chunk_id=chunk_id,
                                    doc_name=doc_name,
                                    content=current_chunk,
                                    metadata={"chunk_index": chunk_idx, "char_length": len(current_chunk)}
                                ))
                                chunk_idx += 1
                            current_chunk = sentence

        if current_chunk.strip():
            chunk_id = f"{doc_name}_chunk_{chunk_idx}_{uuid.uuid4().hex[:6]}"
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                doc_name=doc_name,
                content=current_chunk,
                metadata={"chunk_index": chunk_idx, "char_length": len(current_chunk)}
            ))

        return chunks
