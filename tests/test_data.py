"""Label mapping, cleaning, deduplication and split tests."""
import json

import pandas as pd
import pytest

from conftest import RAW_CSV, SPLIT_DIR, require
from src.data import (DISPLAY_NAMES, LABEL_IDS, check_splits, clean_text, deduplicate, label_name,
                      load_raw_csv, make_splits)


# ---------- label mapping ----------

def test_label_mapping_matches_dataset_classes():
    assert LABEL_IDS == ("hate_speech", "offensive_language", "neither")
    assert [label_name(i) for i in range(3)] == list(LABEL_IDS)


def test_neither_is_displayed_as_neutral_other():
    assert DISPLAY_NAMES["neither"] == "Neutral/Other"
    assert set(DISPLAY_NAMES) == set(LABEL_IDS)


@pytest.mark.parametrize("bad", [-1, 3, 99])
def test_invalid_label_id_rejected(bad):
    with pytest.raises(ValueError):
        label_name(bad)


def test_distilbert_config_uses_same_order():
    from conftest import BERT_DIR
    require(BERT_DIR / "config.json", "DistilBERT config")
    id2label = json.loads((BERT_DIR / "config.json").read_text())["id2label"]
    assert id2label == {"0": "Hate Speech", "1": "Offensive Language", "2": "Neither"}


# ---------- cleaning ----------

@pytest.mark.parametrize("raw, expected", [
    ("Hello WORLD", "hello world"),
    ("@someone hi", "<user> hi"),
    ("see http://t.co/abc now", "see <url> now"),
    ("www.example.com", "<url>"),
    ("Tom &amp; Jerry", "tom & jerry"),
    ("  lots   of\n\nspace ", "lots of space"),
    ("I am a Muslim woman", "i am a muslim woman"),   # identity terms are kept
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


# ---------- loading and deduplication ----------

def test_load_raw_csv_validates_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["a"], "label": [0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required column"):
        load_raw_csv(bad)


def test_load_raw_csv_drops_invalid_rows(tmp_path):
    path = tmp_path / "raw.csv"
    pd.DataFrame({"tweet": ["ok", "   ", "bad label", "fine"], "class": [0, 1, 7, 2]}).to_csv(path, index=False)
    df = load_raw_csv(path)
    assert df["text"].tolist() == ["ok", "fine"]
    assert set(df["label"]) <= {0, 1, 2}


def test_load_raw_csv_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_csv(tmp_path / "nope.csv")


def test_deduplicate_removes_duplicates_and_conflicts():
    df = pd.DataFrame({
        "text": ["Hello @a", "hello @b",          # same after cleaning, same label -> keep one
                 "Bad word", "bad   WORD",        # same after cleaning, different labels -> drop both
                 "unique"],
        "label": [2, 2, 0, 1, 1],
    })
    out = deduplicate(df)
    assert out["text"].tolist() == ["hello <user>", "unique"]
    assert not out["text"].duplicated().any()


# ---------- splits ----------

def _toy(n=400):
    labels = [0] * 40 + [1] * 300 + [2] * 60
    return pd.DataFrame({"text": [f"post number {i}" for i in range(n)], "label": labels})


def test_splits_are_disjoint_complete_and_stratified():
    df = _toy()
    s = make_splits(df)
    assert {k: len(v) for k, v in s.items()} == {"train": 280, "val": 60, "test": 60}
    texts = [set(v["text"]) for v in s.values()]
    assert texts[0].isdisjoint(texts[1]) and texts[0].isdisjoint(texts[2]) and texts[1].isdisjoint(texts[2])
    assert set().union(*texts) == set(df["text"])
    full = df["label"].value_counts(normalize=True)
    for d in s.values():
        assert (d["label"].value_counts(normalize=True) - full).abs().max() < 0.02


def test_splits_are_deterministic():
    a, b = make_splits(_toy()), make_splits(_toy())
    for k in a:
        assert a[k].equals(b[k])


def test_check_splits_detects_overlap():
    s = {"train": pd.DataFrame({"text": ["x", "y"]}), "test": pd.DataFrame({"text": ["y"]})}
    with pytest.raises(ValueError, match="both train and test"):
        check_splits(s)


def test_pipeline_reproduces_saved_splits(tmp_path):
    """Running the pipeline on the Kaggle CSV regenerates the Part 1 split files byte for byte."""
    require(RAW_CSV, "Kaggle train.csv")
    require(SPLIT_DIR / "split_metadata.json", "Split metadata")
    from src.data import save_splits
    meta = save_splits(make_splits(deduplicate(load_raw_csv(RAW_CSV))), tmp_path)
    expected = json.loads((SPLIT_DIR / "split_metadata.json").read_text())
    assert meta["sha256_prefix"] == expected["sha256_prefix"]
    assert meta["class_counts"] == expected["class_counts"]


def test_saved_splits_have_no_overlap(test_split):
    from src.data import load_splits
    check_splits(load_splits(SPLIT_DIR))
