"""Application orchestration for retrieval and grounded answer generation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from src.answer_generator import FALLBACK_ANSWER, GeneratedAnswer

@dataclass(frozen=True)
class ChatbotResponse:
    answer: str
    source_records: tuple[dict[str, Any], ...]
    answerable: bool
    retrieval_scores: tuple[float, ...]

class RAGChatbot:
    def __init__(self, retriever: Any, answer_generator: Any, top_k: int = 5,
                 min_similarity: float = 0.30) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1.")
        self.retriever, self.answer_generator = retriever, answer_generator
        self.top_k, self.min_similarity = top_k, min_similarity

    def ask(self, question: str) -> ChatbotResponse:
        if not question or not question.strip():
            raise ValueError("Please enter a question.")
        results = self.retriever.retrieve(question.strip(), top_k=self.top_k)
        if not results:
            return ChatbotResponse(FALLBACK_ANSWER, (), False, ())
        filtered = [item for item in results if float(item["score"]) >= self.min_similarity]
        if not filtered:
            return ChatbotResponse(FALLBACK_ANSWER, (), False,
                                   tuple(float(item["score"]) for item in results))
        generated: GeneratedAnswer = self.answer_generator.generate(question.strip(), filtered)
        if not generated.answerable:
            return ChatbotResponse(FALLBACK_ANSWER, (), False,
                                   tuple(float(item["score"]) for item in filtered))
        by_id = {str(item["document"].record_id): item for item in filtered}
        if not generated.source_ids or not set(generated.source_ids).issubset(by_id):
            return ChatbotResponse(FALLBACK_ANSWER, (), False, ())
        sources = tuple({"record_id": sid, "category": str(by_id[sid]["document"].category),
                         "question": str(by_id[sid]["document"].question),
                         "answer": str(by_id[sid]["document"].answer),
                         "similarity": float(by_id[sid]["score"])} for sid in generated.source_ids)
        return ChatbotResponse(generated.answer, sources, True,
                               tuple(float(item["score"]) for item in filtered))
