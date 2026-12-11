# Milestone 2 — Embeddings and FAISS Retrieval

## Included
- One searchable document per FAQ record, retaining the source `record_id`.
- Sentence Transformers model: `sentence-transformers/all-MiniLM-L6-v2`.
- L2-normalized float32 embeddings.
- FAISS `IndexIDMap2(IndexFlatIP)` for exact inner-product search.
- Normalized inner product is cosine similarity.
- Persisted FAISS index and JSON metadata with content fingerprint.
- Top-k retrieval with score and original FAQ document.

## Install
Run from the repository root in the activated virtual environment:

```powershell
python -m pip install -r requirements-milestone2.txt
```

The first model run downloads model files and may take time.

## Build
```powershell
python scripts/build_index.py
```

Expected local artifacts:
```text
artifacts/
└── faiss_index/
    ├── faq.index
    └── metadata.json
```

Do not commit generated artifacts until the final repository strategy is decided. The source CSV and build script remain the reproducible source of truth.

## Tests
```powershell
python -m pytest tests/test_data_loader.py tests/test_documents.py -q
```

## Compatibility caution
If pip reports a NumPy/FAISS binary compatibility error, do not randomly downgrade packages. Capture the full error and run:

```powershell
python -c "import sys, numpy; print(sys.version); print('numpy', numpy.__version__)"
python -m pip show faiss-cpu sentence-transformers numpy
```

## Score interpretation
The returned score is cosine similarity for this normalized-vector index. It is a ranking signal, not a calibrated probability or confidence percentage. A refusal threshold will be chosen only after evaluation on representative in-domain and out-of-domain questions.

## Scope boundary
This milestone implements retrieval only. It does not yet call an LLM or implement the final grounded-answer/refusal behavior.
