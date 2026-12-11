"""Convert validated FAQ rows into stable searchable documents."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import pandas as pd

@dataclass(frozen=True)
class FAQDocument:
    vector_id: int
    record_id: str
    category: str
    question: str
    answer: str
    keywords: str
    page_content: str

def prepare_documents(frame: pd.DataFrame) -> list[FAQDocument]:
    required = {"record_id", "category", "question", "answer", "keywords"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing column(s): {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot prepare documents from an empty dataset.")
    docs, seen = [], set()
    for position, (_, row) in enumerate(frame.reset_index(drop=True).iterrows()):
        record_id = str(row["record_id"]).strip()
        if not record_id:
            raise ValueError(f"Empty record_id at row position {position}.")
        if record_id in seen:
            raise ValueError(f"Duplicate record_id: {record_id}")
        seen.add(record_id)
        category = str(row["category"]).strip()
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        keywords = str(row["keywords"]).strip()
        content = (f"Category: {category}\nQuestion: {question}\n"
                   f"Answer: {answer}\nKeywords: {keywords}")
        docs.append(FAQDocument(position, record_id, category, question,
                                answer, keywords, content))
    return docs

def document_fingerprint(documents: list[FAQDocument]) -> str:
    payload = "\n".join(f"{d.record_id}\x1f{d.page_content}" for d in documents)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def documents_to_dicts(documents: list[FAQDocument]) -> list[dict]:
    return [asdict(d) for d in documents]
