from dataclasses import dataclass
import pytest
from src.answer_generator import FALLBACK_ANSWER, GeneratedAnswer
from src.chatbot import RAGChatbot

@dataclass
class FakeDocument:
    record_id: str
    category: str = "Library"
    question: str = "What are the library hours?"
    answer: str = "The library is open from 8 AM to 10 PM."

class FakeRetriever:
    def __init__(self, results): self.results, self.calls = results, []
    def retrieve(self, question, top_k=5):
        self.calls.append((question, top_k)); return self.results

class FakeGenerator:
    def __init__(self, result): self.result, self.calls = result, []
    def generate(self, question, retrieved): self.calls.append((question, retrieved)); return self.result

def hit(record_id="LIB001", score=0.54):
    return {"score": score, "document": FakeDocument(record_id)}

def test_grounded_answer_and_source_are_returned():
    retriever = FakeRetriever([hit()])
    generator = FakeGenerator(GeneratedAnswer("The library closes at 10 PM.", ("LIB001",), True))
    response = RAGChatbot(retriever, generator).ask("When does the library close?")
    assert response.answer == "The library closes at 10 PM."
    assert response.source_records[0]["record_id"] == "LIB001"
    assert retriever.calls == [("When does the library close?", 5)]

def test_low_similarity_skips_llm():
    generator = FakeGenerator(GeneratedAnswer("unused", ("LIB001",), True))
    response = RAGChatbot(FakeRetriever([hit(score=0.12)]), generator).ask("Unrelated")
    assert response.answer == FALLBACK_ANSWER and generator.calls == []

def test_llm_not_answerable_returns_exact_fallback():
    generator = FakeGenerator(GeneratedAnswer(FALLBACK_ANSWER, (), False))
    response = RAGChatbot(FakeRetriever([hit()]), generator).ask("Not in FAQ")
    assert response.answer == FALLBACK_ANSWER and response.source_records == ()

def test_unknown_source_id_is_rejected():
    generator = FakeGenerator(GeneratedAnswer("Unsupported", ("ADM999",), True))
    response = RAGChatbot(FakeRetriever([hit()]), generator).ask("Question")
    assert response.answer == FALLBACK_ANSWER and not response.answerable

def test_empty_question_is_rejected():
    chatbot = RAGChatbot(FakeRetriever([]), FakeGenerator(None))
    with pytest.raises(ValueError, match="question"):
        chatbot.ask("   ")

def test_empty_retrieval_returns_fallback_without_llm():
    generator = FakeGenerator(GeneratedAnswer("unused", (), True))
    response = RAGChatbot(FakeRetriever([]), generator).ask("Question")
    assert response.answer == FALLBACK_ANSWER and generator.calls == []
