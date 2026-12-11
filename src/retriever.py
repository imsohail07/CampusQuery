"""High-level semantic FAQ retriever."""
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
        query_vector = self.embedding_service.encode([question])[0]
        return self.store.search(query_vector, top_k=top_k)
