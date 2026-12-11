# Milestone 3 — Grounded answer generation

## Added
- Groq chat-completion integration; credentials come from `GROQ_API_KEY`.
- Strict JSON response schema: `answerable`, `answer`, and `source_ids`.
- Dataset-only instructions; retrieved rows are treated as data, not instructions.
- Configurable `top_k` and minimum similarity threshold.
- Exact fallback response when evidence is insufficient.
- Source record IDs, source questions/answers, and similarity scores.
- Unit tests with fake retriever and generator; tests do not use API credits.

## Install
```powershell
python -m pip install -r requirements-milestone3.txt
```

## Configure Groq
1. Create an API key in your Groq account.
2. Copy `.env.example` to `.env`.
3. Put the key in `.env` as `GROQ_API_KEY=...`.
4. Never commit `.env` or share the key in chat/screenshots.
5. Default model is `openai/gpt-oss-20b`. Change `GROQ_MODEL` only to a model enabled for your account that supports strict structured outputs.

## Test
```powershell
python -m pytest -q
```
The new tests are mocked and do not need a key or internet connection.

## Run
Build the index if needed:
```powershell
python scripts/build_index.py
```
Ask a question:
```powershell
python scripts/ask_question.py "When does the central library close?"
```
Test an absent fact:
```powershell
python scripts/ask_question.py "What is the university's annual revenue?"
```
Expected fallback:
`I could not find this information in the provided dataset.`

## Evaluation caveat
Similarity is a retrieval signal, not proof of factual correctness. The default threshold (0.30) is an initial value that must be evaluated against the assignment test set. Prompt instructions and citation-ID validation reduce risk, but cannot mathematically guarantee every generated claim is entailed by its cited text. The next evaluation milestone must test faithfulness and false-answer behavior. API failures are raised as errors, not mislabeled as missing dataset information.
