from pathlib import Path
import pandas as pd
import pytest

from src.data_loader import (
    DatasetValidationError,
    dataset_summary,
    load_faq_dataset,
)


DATASET = Path(__file__).parents[1] / "data" / "college_faq.csv"


def test_supplied_dataset_loads_and_has_expected_scale():
    frame = load_faq_dataset(DATASET)
    assert len(frame) == 100
    assert frame["record_id"].is_unique
    assert (frame["question"].str.len() > 0).all()
    assert (frame["answer"].str.len() > 0).all()


def test_dataset_has_ten_categories():
    frame = load_faq_dataset(DATASET)
    summary = dataset_summary(frame)
    assert summary["category_count"] == 10
    assert summary["missing_required_values"] == 0
    assert summary["duplicate_record_ids"] == 0


def test_duplicate_full_rows_are_removed(tmp_path):
    source = pd.read_csv(DATASET, dtype=str)
    duplicated = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    path = tmp_path / "duplicate.csv"
    duplicated.to_csv(path, index=False)
    frame = load_faq_dataset(path)
    assert len(frame) == 100


def test_duplicate_ids_with_different_content_are_rejected(tmp_path):
    source = pd.read_csv(DATASET, dtype=str)
    source.loc[1, "record_id"] = source.loc[0, "record_id"]
    path = tmp_path / "duplicate_ids.csv"
    source.to_csv(path, index=False)
    with pytest.raises(DatasetValidationError, match="record_id values must be unique"):
        load_faq_dataset(path)


def test_missing_answer_is_rejected(tmp_path):
    source = pd.read_csv(DATASET, dtype=str)
    source.loc[0, "answer"] = ""
    path = tmp_path / "missing_answer.csv"
    source.to_csv(path, index=False)
    with pytest.raises(DatasetValidationError, match="Empty value"):
        load_faq_dataset(path)


def test_missing_column_is_rejected(tmp_path):
    source = pd.read_csv(DATASET, dtype=str).drop(columns=["keywords"])
    path = tmp_path / "missing_column.csv"
    source.to_csv(path, index=False)
    with pytest.raises(DatasetValidationError, match="Missing required column"):
        load_faq_dataset(path)
