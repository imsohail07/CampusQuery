"""Validated loading and cleaning for the CampusQuery FAQ dataset."""
from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

REQUIRED_COLUMNS = ("record_id", "category", "question", "answer", "keywords")
TEXT_COLUMNS = ("record_id", "category", "question", "answer", "keywords")


class DatasetValidationError(ValueError):
    """Raised when the dataset cannot safely be used by the RAG pipeline."""


def _clean_text(value: object) -> str:
    """Convert a cell to trimmed, single-spaced text; nulls become empty strings."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def load_faq_dataset(path: str | Path) -> pd.DataFrame:
    """Load, normalize, and validate a UTF-8 CSV FAQ dataset.

    Exact duplicate rows are removed. Duplicate record IDs and missing required
    values are treated as errors rather than silently discarded.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix.lower() != ".csv":
        raise DatasetValidationError("Milestone 1 expects a .csv dataset.")

    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DatasetValidationError(f"Could not parse CSV dataset: {exc}") from exc

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing_columns)
        )

    frame = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].map(_clean_text)

    # Remove fully duplicated records while retaining the first occurrence.
    frame = frame.drop_duplicates(subset=list(REQUIRED_COLUMNS), keep="first")

    empty_required = [
        column for column in ("record_id", "category", "question", "answer")
        if (frame[column] == "").any()
    ]
    if empty_required:
        raise DatasetValidationError(
            "Empty value(s) found in required field(s): " + ", ".join(empty_required)
        )

    duplicate_ids = frame.loc[
        frame["record_id"].duplicated(keep=False), "record_id"
    ].unique().tolist()
    if duplicate_ids:
        raise DatasetValidationError(
            "record_id values must be unique. Duplicate ID(s): "
            + ", ".join(duplicate_ids)
        )

    if frame.empty:
        raise DatasetValidationError("Dataset contains no usable FAQ records.")

    # Stable ordering makes index construction and test output reproducible.
    return frame.reset_index(drop=True)


def dataset_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Return basic dataset-quality metadata for logs and the UI."""
    return {
        "record_count": int(len(frame)),
        "category_count": int(frame["category"].nunique()),
        "categories": sorted(frame["category"].unique().tolist()),
        "missing_required_values": int(
            frame[["record_id", "category", "question", "answer"]]
            .eq("")
            .sum()
            .sum()
        ),
        "duplicate_record_ids": int(frame["record_id"].duplicated().sum()),
    }
