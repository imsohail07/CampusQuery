"""Pre-deployment checks for CampusQuery AI."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    ROOT / "app.py",
    ROOT / "requirements.txt",
    ROOT / ".streamlit" / "config.toml",
    ROOT / "data" / "college_faq.csv",
    ROOT / "artifacts" / "faiss_index" / "faq.index",
    ROOT / "artifacts" / "faiss_index" / "metadata.json",
    ROOT / "src" / "answer_generator.py",
    ROOT / "src" / "chatbot.py",
    ROOT / "src" / "retriever.py",
]

def main() -> int:
    missing = [path for path in REQUIRED if not path.is_file()]
    secret_files = [
        ROOT / ".env",
        ROOT / ".streamlit" / "secrets.toml",
    ]
    print("CampusQuery AI deployment preflight")
    for path in REQUIRED:
        print(f"[{'OK' if path.is_file() else 'MISSING'}] {path.relative_to(ROOT)}")
    for path in secret_files:
        if path.exists():
            print(f"[LOCAL SECRET] {path.relative_to(ROOT)} exists; verify it is git-ignored.")
    if missing:
        print(f"\nPreflight failed: {len(missing)} required file(s) missing.")
        return 1
    print("\nPreflight passed. This checks required files only; run tests and a live smoke test too.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
