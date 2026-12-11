# CampusQuery AI 🎓

**A Dataset-Grounded Retrieval-Augmented Generation (RAG) Chatbot**

CampusQuery AI is a Retrieval-Augmented Generation (RAG) application that answers university-related questions using a predefined FAQ dataset. It combines semantic search with a Large Language Model (LLM) to generate concise, context-grounded responses with supporting source records.

The application is built using Python, Sentence Transformers, FAISS, Groq and Streamlit.

**Live Demo:** https://campus-query.streamlit.app/  
**GitHub Repository:** https://github.com/imsohail07/CampusQuery

> **Dataset Disclaimer:** Northstar Institute of Technology is fictional. All institutional information, including policies, fees, contacts, dates and services, is synthetic and was created exclusively for this project.

---

## Features

- **Dataset-Grounded Answers:** Generates responses using only the supplied FAQ dataset.
- **Semantic Search:** Retrieves relevant FAQ records using Sentence Transformers embeddings.
- **Vector Similarity Search:** Uses FAISS for efficient retrieval of relevant records.
- **LLM-Based Generation:** Uses the Groq API to generate structured, context-aware answers.
- **Source Citations:** Displays supporting FAQ records, categories and similarity scores.
- **Fallback Handling:** Returns a predefined response when the dataset does not contain sufficient information.
- **Dataset Explorer:** Provides dataset statistics, category distribution, filtering and CSV download.
- **Evaluation Dashboard:** Runs end-to-end checks for answerability and source citation behaviour.
- **Chat History:** Maintains conversation history during the Streamlit session.
- **Cloud Deployment:** Deployed using Streamlit Community Cloud.

## Application Preview

Open the [Live Application](https://campus-query.streamlit.app/) to explore the chatbot, dataset overview, evaluation dashboard and project information.

## Architecture

```text
                 User Question
                       |
                       v
             Sentence Transformers
              all-MiniLM-L6-v2
                       |
                       v
                Query Embedding
                       |
                       v
                 FAISS Index
                       |
                       v
              Top-K Relevant FAQs
                       |
                       v
             Similarity Threshold
                       |
                       v
                 Groq LLM API
              Structured Generation
                       |
                       v
             Citation ID Validation
                       |
                       v
             Grounded Answer / Fallback
                       |
                       v
               Streamlit Interface
```

### RAG Workflow

1. The user submits a natural-language question.
2. Sentence Transformers converts the question into a normalized embedding vector.
3. FAISS retrieves the most relevant FAQ records using vector similarity.
4. Retrieved records are filtered using a minimum similarity threshold.
5. The Groq LLM receives the question and retrieved context.
6. The model generates a structured response containing an answerability flag, answer and source record IDs.
7. The application validates the returned source IDs against the retrieved records.
8. The application displays the answer with its supporting evidence or returns the predefined fallback.

**Fallback response:**

`I could not find this information in the provided dataset.`

The chatbot does not intentionally use external knowledge to answer questions. A valid citation confirms that a record was retrieved, but does not independently prove that every generated statement is entailed by that record.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Embedding Model | Sentence Transformers |
| Pretrained Model | all-MiniLM-L6-v2 |
| Vector Database / Search | FAISS |
| LLM Provider | Groq API |
| Environment Configuration | python-dotenv |
| Testing | Pytest |
| Deployment | Streamlit Community Cloud |

## Dataset

The project uses a synthetic university FAQ dataset:

| Property | Details |
|---|---|
| Dataset File | `data/college_faq.csv` |
| Total Records | 100 |
| Categories | 10 |
| Format | CSV |
| Content | University-related questions and answers |
| Dataset Type | Synthetic |

The dataset covers topics such as admissions, academics, examinations, fees, scholarships, library services and campus facilities.

For detailed information about the dataset, schema, provenance, validation rules and limitations, see [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).

## Repository Structure

```text
CampusQuery/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── data/
│   └── college_faq.csv
│
├── artifacts/
│   └── faiss_index/
│       ├── faq.index
│       └── metadata.json
│
├── docs/
│   ├── DATASET_CARD.md
│   └── DEPLOYMENT.md
│
├── scripts/
│   ├── ask_question.py
│   ├── build_index.py
│   └── pre_deploy_check.py
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── documents.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── answer_generator.py
│   └── chatbot.py
│
└── tests/
    ├── __init__.py
    ├── test_data_loader.py
    ├── test_retriever.py
    ├── test_chatbot.py
    └── ...
```

*The structure above describes the main project components; individual test files may vary as the project evolves.*

## Getting Started

### Prerequisites

- Python 3.11 recommended
- Git
- Groq API key
- Internet connection for downloading the embedding model and accessing the Groq API

### 1. Clone the repository

```bash
git clone https://github.com/imsohail07/CampusQuery.git
cd CampusQuery
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Obtain your API key from the [Groq Console](https://console.groq.com/).

**Important:** Never commit `.env` or expose your API key in source code, screenshots or public repositories.

### 5. Build the FAISS index (if missing or outdated)

```bash
python scripts/build_index.py
```

The index is generated using the dataset and the configured embedding model.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## Running the Chatbot from the CLI

You can also submit questions without opening the Streamlit interface:

```bash
python scripts/ask_question.py "When does the central library close?"
```

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

The tests cover dataset validation, retrieval behaviour and chatbot response handling.

The application also provides an Evaluation page for end-to-end checks of answerability and source citation behaviour.

The evaluation dashboard is a smoke test, not a comprehensive benchmark of factual accuracy or hallucination resistance.

## Deployment

CampusQuery AI is deployed using **Streamlit Community Cloud**.

The deployment uses:

- GitHub repository integration
- Streamlit Community Cloud hosting
- Streamlit Secrets for API credentials
- Committed FAISS index artifacts
- The included dataset and application dependencies

For deployment instructions, secret configuration, verification and maintenance procedures, see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

**Live Demo:** https://campus-query.streamlit.app/

## Limitations

- The application can only answer questions supported by its supplied dataset.
- The included FAQ corpus is synthetic and does not represent a real university.
- Answer generation depends on the availability and limits of the Groq API.
- Initial application startup can take longer because the embedding model must be loaded.
- Free cloud hosting may introduce cold starts and variable response times.
- Similarity scores are retrieval indicators, not guarantees of factual correctness.
- The evaluation dashboard provides limited smoke testing rather than a complete RAG evaluation benchmark.

## Future Improvements

- Expand the dataset and evaluate retrieval quality on a larger corpus.
- Introduce a more comprehensive RAG evaluation framework.
- Improve latency monitoring and response-time optimization.
- Explore hybrid retrieval using keyword and semantic search.
- Add support for additional structured dataset formats.
- Improve observability, error handling and deployment monitoring.

## Author

**Mohammed Sohail Shirazi**

B.Tech Computer Science and Engineering  
Data Engineering for AI

- GitHub: https://github.com/imsohail07
- LinkedIn: https://www.linkedin.com/in/sohailshirazi/
- Portfolio: https://msshirazi-port.vercel.app/

---

*Built as an AI/ML project exploring semantic retrieval, vector search, grounded LLM generation and interactive application development.*
