"""Persistent FAISS exact cosine-similarity index."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from src.documents import FAQDocument, document_fingerprint, documents_to_dicts

class FaissVectorStore:
    INDEX_FILENAME = "faq.index"
    METADATA_FILENAME = "metadata.json"

    def __init__(self, index, documents: list[FAQDocument], fingerprint: str):
        self.index = index
        self.documents = documents
        self.fingerprint = fingerprint

    @staticmethod
    def _faiss():
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "FAISS missing. Install with `python -m pip install faiss-cpu`."
            ) from exc
        return faiss

    @classmethod
    def build(cls, documents: list[FAQDocument], embeddings: np.ndarray):
        if not documents:
            raise ValueError("Cannot index an empty document collection.")
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            raise ValueError("Embedding count must match document count.")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain NaN or infinite values.")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
            raise ValueError("Document vectors must be L2-normalized.")
        faiss = cls._faiss()
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(int(vectors.shape[1])))
        ids = np.asarray([d.vector_id for d in documents], dtype=np.int64)
        index.add_with_ids(np.ascontiguousarray(vectors), ids)
        return cls(index, documents, document_fingerprint(documents))

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.index.ntotal == 0:
            return []
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.ndim != 2 or query.shape[0] != 1:
            raise ValueError("Query must contain exactly one vector.")
        if query.shape[1] != self.index.d:
            raise ValueError("Query dimension does not match index dimension.")
        if not np.isfinite(query).all():
            raise ValueError("Query vector contains non-finite values.")
        if not np.isclose(np.linalg.norm(query[0]), 1.0, atol=1e-3):
            raise ValueError("Query vector must be L2-normalized.")
        scores, ids = self.index.search(
            np.ascontiguousarray(query), min(top_k, int(self.index.ntotal))
        )
        by_id = {d.vector_id: d for d in self.documents}
        results = []
        for score, vector_id in zip(scores[0], ids[0]):
            if vector_id < 0:
                continue
            doc = by_id.get(int(vector_id))
            if doc is None:
                raise RuntimeError(f"FAISS returned unknown vector ID: {vector_id}")
            results.append({"score": float(score), "document": doc})
        return results

    def save(self, directory: str | Path) -> None:
        faiss = self._faiss()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / self.INDEX_FILENAME))
        metadata = {
            "schema_version": 1,
            "metric": "inner_product_on_l2_normalized_vectors",
            "dimension": int(self.index.d),
            "count": int(self.index.ntotal),
            "fingerprint": self.fingerprint,
            "documents": documents_to_dicts(self.documents),
        }
        (directory / self.METADATA_FILENAME).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path):
        faiss = cls._faiss()
        directory = Path(directory)
        index_path = directory / cls.INDEX_FILENAME
        metadata_path = directory / cls.METADATA_FILENAME
        if not index_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Both {cls.INDEX_FILENAME} and {cls.METADATA_FILENAME} are required."
            )
        index = faiss.read_index(str(index_path))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1:
            raise ValueError("Unsupported index metadata schema.")
        documents = [FAQDocument(**item) for item in metadata["documents"]]
        fingerprint = document_fingerprint(documents)
        if fingerprint != metadata.get("fingerprint"):
            raise ValueError("Index metadata fingerprint mismatch.")
        if int(index.ntotal) != int(metadata.get("count", -1)):
            raise ValueError("FAISS index count does not match metadata.")
        if int(index.d) != int(metadata.get("dimension", -1)):
            raise ValueError("FAISS index dimension does not match metadata.")
        if len(documents) != int(index.ntotal):
            raise ValueError("Document metadata count does not match FAISS index.")
        return cls(index, documents, fingerprint)
