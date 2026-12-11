# CampusQuery AI

A dataset-grounded Retrieval-Augmented Generation (RAG) chatbot for a fictional university FAQ corpus.

> **Dataset disclaimer:** Northstar Institute of Technology and all policies, contacts, dates, and service details in the included dataset are fictional and were created for this project.

## Project status
Milestone 1 — dataset and project foundation.

## Repository layout
```text
CampusQuery-AI/
├── data/
│   └── college_faq.csv
├── docs/
│   └── DATASET_CARD.md
├── src/
│   ├── __init__.py
│   └── data_loader.py
└── tests/
    ├── __init__.py
    └── test_data_loader.py
```

## Dataset
The starter corpus contains 100 curated records across 10 categories. See [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) for provenance, schema, quality rules, and limitations.

## Set up locally
Python 3.11 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:
```bash
source .venv/bin/activate
```

Install the Milestone 1 dependencies:
```bash
python -m pip install pandas pytest
```

## Validate the dataset
From the repository root:
```bash
python -c "from src.data_loader import load_faq_dataset, dataset_summary; df=load_faq_dataset('data/college_faq.csv'); print(dataset_summary(df))"
```

Run tests:
```bash
python -m pytest -q
```

## Current scope
This milestone establishes the source dataset, schema, data provenance, deterministic cleaning, validation, and tests. Embeddings, FAISS retrieval, LLM integration, Streamlit UI, and end-to-end evaluation will be implemented in subsequent milestones.
