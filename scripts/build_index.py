"""Build the persistent FAISS index from the source FAQ CSV."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_faq_dataset, dataset_summary
from src.documents import prepare_documents
from src.embeddings import EmbeddingService
from src.vector_store import FaissVectorStore

def main():
    parser = argparse.ArgumentParser(description="Build CampusQuery FAISS index.")
    parser.add_argument("--data", default="data/college_faq.csv")
    parser.add_argument("--output", default="artifacts/faiss_index")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    frame = load_faq_dataset(args.data)
    print("Dataset:", dataset_summary(frame))
    documents = prepare_documents(frame)
    print(f"Prepared {len(documents)} documents.")
    embedder = EmbeddingService(args.model)
    vectors = embedder.encode([doc.page_content for doc in documents])
    print("Embedding matrix shape:", vectors.shape)
    store = FaissVectorStore.build(documents, vectors)
    store.save(args.output)
    print(f"Saved {store.index.ntotal} vectors to {args.output}")

if __name__ == "__main__":
    main()
