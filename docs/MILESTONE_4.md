# Milestone 4 — Streamlit application

## What was added

- `app.py`: Streamlit interface around the existing `RAGChatbot`, `FAQRetriever`,
  `GroqAnswerGenerator`, validated CSV loader, and saved FAISS index.
- `requirements.txt`: consolidated project dependencies, including Streamlit.
- `.streamlit/config.toml`: restrained light theme configuration.

## Pages

1. **Chat** — session-persistent chat history, suggested questions, clear-chat action,
   grounded response display, and expandable source evidence with FAQ ID, category,
   original question, original answer, and similarity score.
2. **Dataset** — dataset summary, category distribution, validation indicators,
   category filter, record browser, and CSV download.
3. **Evaluation** — eight live end-to-end smoke cases (five canonical dataset questions
   and three deliberately out-of-dataset questions). Reports expected/actual
   answerability, citation checks, latency, response text, and downloadable CSV.
4. **About** — architecture, technology stack, synthetic-data notice, and grounding
   limitations.

## Run locally (Windows PowerShell)

Activate the existing virtual environment, then from the repository root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep `.env` in the project root:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-20b
```

Do not commit `.env`. If you change the API key or model while Streamlit is running,
stop the app and restart it.

The application expects the saved index at `artifacts/faiss_index`. If it is missing,
build it once:

```powershell
python scripts/build_index.py
```

## Verification

Run the existing unit tests:

```powershell
python -m pytest -q
```

The app reuses the existing RAG implementation; it does not duplicate retrieval or
answer-generation logic. The evaluation page makes eight live model requests when
the user explicitly starts it. This is a small smoke evaluation, not a comprehensive
benchmark or an automatic semantic-faithfulness judge.

## Dataset notice

The included Northstar Institute of Technology FAQ dataset is synthetic. The app
displays this notice and must not be presented as a real institution's official
information service.
