"""Sentence Transformers embedding service."""
from __future__ import annotations
import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class EmbeddingService:
    """Lazy-load a Sentence Transformer and return normalized float32 vectors."""
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Sentence Transformers missing. Install with "
                    "`python -m pip install sentence-transformers`."
                ) from exc
            self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("At least one text is required.")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Embedding inputs must be non-empty strings.")
        self._load_model()
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=len(texts) > 16
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError("Unexpected embedding shape returned by model.")
        if not np.isfinite(vectors).all():
            raise RuntimeError("Embedding contains NaN or infinite values.")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
            raise RuntimeError("Embedding vectors are not L2-normalized.")
        return np.ascontiguousarray(vectors, dtype=np.float32)
