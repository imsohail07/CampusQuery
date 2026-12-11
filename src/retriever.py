"""High-level semantic FAQ retriever."""
import time
from pathlib import Path
from typing import Any
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingService
from src.vector_store import FaissVectorStore

class FAQRetriever:
    def __init__(self, store: FaissVectorStore, embedding_service: EmbeddingService):
        self.store = store
        self.embedding_service = embedding_service

    @classmethod
    def from_saved_index(cls, directory: str | Path,
                         model_name: str = DEFAULT_EMBEDDING_MODEL):
        return cls(FaissVectorStore.load(directory), EmbeddingService(model_name))

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        question = question.strip() if isinstance(question, str) else ""
        if not question:
            raise ValueError("Question cannot be empty.")

        embedding_start = time.perf_counter()
        query_vector = self.embedding_service.encode([question])[0]
        embedding_time = time.perf_counter() - embedding_start

        search_start = time.perf_counter()
        results = self.store.search(query_vector, top_k=top_k)
        search_time = time.perf_counter() - search_start

        print(
            f"[PERF] embedding={embedding_time:.3f}s "
            f"faiss={search_time:.3f}s",
            flush=True,
        )
        return results
