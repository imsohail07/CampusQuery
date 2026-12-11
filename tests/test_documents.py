import pandas as pd
import pytest
from src.documents import prepare_documents, document_fingerprint

def frame():
    return pd.DataFrame([{
        "record_id": "FAQ001", "category": "Library",
        "question": "What are the library hours?",
        "answer": "The library opens at 8 AM.", "keywords": "library; hours"
    }])

def test_document_preserves_source_and_content():
    docs = prepare_documents(frame())
    assert len(docs) == 1
    assert docs[0].vector_id == 0
    assert docs[0].record_id == "FAQ001"
    assert "Question: What are the library hours?" in docs[0].page_content
    assert "Answer: The library opens at 8 AM." in docs[0].page_content

def test_empty_frame_rejected():
    with pytest.raises(ValueError, match="empty dataset"):
        prepare_documents(frame().iloc[:0])

def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="Duplicate record_id"):
        prepare_documents(pd.concat([frame(), frame()], ignore_index=True))

def test_fingerprint_is_deterministic():
    docs = prepare_documents(frame())
    assert document_fingerprint(docs) == document_fingerprint(docs)
