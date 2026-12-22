"""
Gemini Embedding client for PageWhisper using the current `google-genai` SDK.

Uses `gemini-embedding-001` with task-specific retrieval embeddings
(`RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for user queries),
batching, transient-error retries, and L2 normalization for cosine search.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence

import numpy as np
from google import genai
from google.genai import types

from utils.config import (
    APIKeyMissingError,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    GeminiAPIError,
    QuotaExceededError,
    classify_gemini_error,
    get_logger,
    load_api_key,
)

logger = get_logger("pagewhisper.embeddings")


class EmbeddingModel:
    """
    Generates normalized dense vector embeddings via Google's
    `gemini-embedding-001` model.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = EMBEDDING_MODEL,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        max_retries: int = 3,
    ):
        self.api_key = api_key if api_key is not None else load_api_key()
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self.max_retries = max(1, max_retries)
        self._client: Optional[genai.Client] = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise APIKeyMissingError(
                "No Gemini API key found. Add `GEMINI_API_KEY=...` to your `.env` file "
                "and restart PageWhisper.",
                technical_detail="GEMINI_API_KEY is missing or empty.",
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize 2D float32 array so inner product equals cosine similarity."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 0 else arr
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def _embed_batch(
        self,
        texts: Sequence[str],
        task_type: str,
        title: Optional[str] = None,
    ) -> List[List[float]]:
        client = self._get_client()
        config_kwargs = {"task_type": task_type}
        if title and task_type == "RETRIEVAL_DOCUMENT":
            config_kwargs["title"] = title
        config = types.EmbedContentConfig(**config_kwargs)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.model_name,
                    contents=list(texts),
                    config=config,
                )
                embeddings = response.embeddings or []
                if len(embeddings) != len(texts):
                    raise GeminiAPIError(
                        "Embedding service returned an unexpected number of vectors.",
                        technical_detail=(
                            f"Expected {len(texts)} embeddings, received {len(embeddings)}."
                        ),
                    )
                return [list(item.values) for item in embeddings]
            except Exception as exc:
                classified = classify_gemini_error(exc, operation="embedding generation")
                last_err = classified
                is_retryable = isinstance(classified, QuotaExceededError) or (
                    getattr(exc, "code", None) in (429, 500, 502, 503, 504)
                )
                if is_retryable and attempt < self.max_retries:
                    delay = min(2.0 ** attempt, 8.0)
                    logger.warning(
                        "Retryable embedding error (attempt %d/%d, retrying in %.1fs): %s",
                        attempt,
                        self.max_retries,
                        delay,
                        classified.technical_detail,
                    )
                    time.sleep(delay)
                    continue

                logger.error("Embedding generation failed: %s", classified.technical_detail)
                raise classified from exc

        assert last_err is not None
        raise last_err

    def create_embeddings(
        self,
        texts: Sequence[str],
        title: Optional[str] = None,
    ) -> np.ndarray:
        """
        Embed document chunks in batches using `RETRIEVAL_DOCUMENT` task type.
        Returns a 2D L2-normalized float32 numpy array of shape (N, D).
        """
        cleaned_texts = [t.strip() for t in texts if t and t.strip()]
        if not cleaned_texts:
            return np.empty((0, 0), dtype=np.float32)

        all_vectors: List[List[float]] = []
        for start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]
            batch_vectors = self._embed_batch(
                batch,
                task_type="RETRIEVAL_DOCUMENT",
                title=title,
            )
            all_vectors.extend(batch_vectors)

        matrix = np.asarray(all_vectors, dtype=np.float32)
        return self._l2_normalize(matrix)

    def create_query_embedding(self, query: str) -> np.ndarray:
        """
        Embed a user search query using `RETRIEVAL_QUERY` task type.
        Returns a 1D L2-normalized float32 numpy vector of shape (D,).
        """
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        vectors = self._embed_batch([cleaned], task_type="RETRIEVAL_QUERY")
        vec = np.asarray(vectors[0], dtype=np.float32)
        return self._l2_normalize(vec)

    def check_availability(self) -> tuple[bool, str]:
        """Verify that the configured embedding model is accessible."""
        try:
            client = self._get_client()
            model_info = client.models.get(model=self.model_name)
            return True, getattr(model_info, "name", self.model_name)
        except Exception as exc:
            classified = classify_gemini_error(exc, operation="embedding model verification")
            logger.error("Embedding model check failed: %s", classified.technical_detail)
            return False, classified.user_message
