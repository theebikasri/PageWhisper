"""
Document-aware FAISS vector store for PageWhisper.

Uses `faiss.IndexFlatIP` over L2-normalized vectors (= exact cosine similarity),
supports incremental document ingestion and instant document deletion without
re-embedding remaining documents, and provides balanced multi-document retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set

import faiss
import numpy as np

from utils.chunking import TextChunk
from utils.config import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K, get_logger

logger = get_logger("pagewhisper.vectordb")


@dataclass
class SearchResult:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float


class VectorDatabase:
    """
    In-memory FAISS vector index backed by per-document chunk and embedding
    storage so documents can be added or deleted dynamically with zero
    redundant embedding API calls.
    """

    def __init__(self):
        self.index: Optional[faiss.IndexFlatIP] = None
        self.dimension: Optional[int] = None
        self.chunks: List[TextChunk] = []

        # Per-document stores enable O(N) instant FAISS rebuild on delete
        self._doc_chunks: Dict[str, List[TextChunk]] = {}
        self._doc_embeddings: Dict[str, np.ndarray] = {}

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def document_ids(self) -> List[str]:
        return list(self._doc_chunks.keys())

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    @staticmethod
    def _normalize_matrix(embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return np.ascontiguousarray(arr / norms, dtype=np.float32)

    def _rebuild_index(self) -> None:
        """Rebuild FAISS IndexFlatIP from all currently stored document matrices."""
        all_chunks: List[TextChunk] = []
        matrices: List[np.ndarray] = []

        for doc_id, chunks in self._doc_chunks.items():
            emb = self._doc_embeddings.get(doc_id)
            if chunks and emb is not None and len(chunks) == emb.shape[0]:
                all_chunks.extend(chunks)
                matrices.append(emb)

        if not matrices:
            self.index = None
            self.dimension = None
            self.chunks = []
            return

        combined = np.ascontiguousarray(np.vstack(matrices), dtype=np.float32)
        dim = combined.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(combined)

        self.index = index
        self.dimension = dim
        self.chunks = all_chunks
        logger.info(
            "FAISS index ready: %d chunk(s) across %d document(s) (dim=%d).",
            len(self.chunks),
            len(self._doc_chunks),
            dim,
        )

    def add_document(
        self,
        doc_id: str,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> None:
        """Add or replace a single document's chunks and embeddings in the index."""
        if not chunks:
            return
        matrix = self._normalize_matrix(embeddings)
        if matrix.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({matrix.shape[0]})."
            )
        if self.dimension is not None and matrix.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {matrix.shape[1]}."
            )

        self._doc_chunks[doc_id] = list(chunks)
        self._doc_embeddings[doc_id] = matrix
        self._rebuild_index()

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document from the store and rebuild FAISS immediately."""
        if doc_id not in self._doc_chunks:
            return False
        self._doc_chunks.pop(doc_id, None)
        self._doc_embeddings.pop(doc_id, None)
        self._rebuild_index()
        return True

    def clear(self) -> None:
        """Reset all stored documents and the FAISS index."""
        self._doc_chunks.clear()
        self._doc_embeddings.clear()
        self.index = None
        self.dimension = None
        self.chunks = []

    def get_document_chunks(self, doc_id: str) -> List[TextChunk]:
        """Return all stored chunks for a given document in original order."""
        return list(self._doc_chunks.get(doc_id, []))

    def build_index(self, embeddings: np.ndarray, chunks: Sequence[TextChunk]) -> None:
        """
        Backward-compatible batch builder: clears existing state and indexes
        all provided chunks grouped by doc_id.
        """
        self.clear()
        if not chunks:
            return

        matrix = self._normalize_matrix(embeddings)
        if matrix.shape[0] != len(chunks):
            raise ValueError("Embeddings and chunks must have the same length.")

        grouped_indices: Dict[str, List[int]] = {}
        for i, ch in enumerate(chunks):
            key = ch.doc_id if isinstance(ch, TextChunk) else "default"
            grouped_indices.setdefault(key, []).append(i)

        for doc_id, idxs in grouped_indices.items():
            doc_chunks = [
                chunks[i]
                if isinstance(chunks[i], TextChunk)
                else TextChunk(
                    chunk_id=f"{doc_id}:p1:c{i}",
                    doc_id=doc_id,
                    filename="Document",
                    page_number=1,
                    chunk_index=i,
                    text=str(chunks[i]),
                )
                for i in idxs
            ]
            self._doc_chunks[doc_id] = doc_chunks
            self._doc_embeddings[doc_id] = matrix[idxs]

        self._rebuild_index()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = DEFAULT_TOP_K,
        doc_ids: Optional[Iterable[str]] = None,
        min_score: float = DEFAULT_MIN_SIMILARITY,
    ) -> List[SearchResult]:
        """
        Search for the top-k most semantically relevant chunks.
        Optionally filter by a subset of `doc_ids`.
        """
        if not self.is_ready or self.index is None:
            return []

        allowed_docs: Optional[Set[str]] = set(doc_ids) if doc_ids is not None else None
        if allowed_docs is not None and not allowed_docs:
            return []

        query_vec = self._normalize_matrix(query_embedding)
        total = len(self.chunks)

        # Fetch extra candidates when filtering by doc_ids so we still get top_k matches
        fetch_k = total if allowed_docs is not None else min(max(top_k, 1), total)
        scores, indices = self.index.search(query_vec, fetch_k)

        results: List[SearchResult] = []
        fallback_results: List[SearchResult] = []

        for score_val, idx in zip(scores[0], indices[0]):
            # Guard against FAISS returning -1 padding indices
            if idx < 0 or idx >= total:
                continue
            chunk = self.chunks[int(idx)]
            if allowed_docs is not None and chunk.doc_id not in allowed_docs:
                continue

            sr = SearchResult(chunk=chunk, score=float(score_val))
            fallback_results.append(sr)
            if sr.score >= min_score:
                results.append(sr)
                if len(results) >= top_k:
                    break

        if results:
            return results
        # If nothing crossed min_score, still return top candidates if modestly positive
        return [r for r in fallback_results[: min(top_k, 3)] if r.score > 0.1]

    def search_balanced_multi_doc(
        self,
        query_embedding: np.ndarray,
        doc_ids: Sequence[str],
        per_doc_k: int = 3,
        min_score: float = 0.15,
    ) -> List[SearchResult]:
        """
        Retrieve top passages per document so multi-PDF comparisons represent
        every selected document fairly rather than being dominated by one PDF.
        """
        combined: List[SearchResult] = []
        for doc_id in doc_ids:
            doc_hits = self.search(
                query_embedding=query_embedding,
                top_k=per_doc_k,
                doc_ids=[doc_id],
                min_score=min_score,
            )
            combined.extend(doc_hits)

        combined.sort(key=lambda r: r.score, reverse=True)
        return combined
