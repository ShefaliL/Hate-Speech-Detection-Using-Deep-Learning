"""Dataset loading, label mapping, text cleaning, deduplication and splitting.

This module is the single source of truth for preprocessing. It reproduces the
Part 1 notebook exactly, so running it on the Kaggle ``train.csv`` regenerates
byte-identical split files (checked by ``tests/test_data.py``).

Usage:
    python -m src.data --input train.csv --output-dir data/splits
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Label ids follow the original dataset's ``class`` column.
LABEL_IDS: tuple[str, ...] = ("hate_speech", "offensive_language", "neither")
# Human-readable names. "neither" is shown as Neutral/Other: it only means the
# annotators did not mark the post as hateful or offensive, not that it is safe.
DISPLAY_NAMES: dict[str, str] = {
    "hate_speech": "Hate Speech",
    "offensive_language": "Offensive Language",
    "neither": "Neutral/Other",
}
NUM_CLASSES = len(LABEL_IDS)

REQUIRED_COLUMNS = ("tweet", "class")
SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15


def label_name(label_id: int) -> str:
    """Return the label string (e.g. ``"hate_speech"``) for a class id 0, 1 or 2."""
    if label_id not in range(NUM_CLASSES):
        raise ValueError(f"Invalid class id {label_id!r}; expected 0, 1 or 2.")
    return LABEL_IDS[label_id]


def clean_text(text: str) -> str:
    """Normalise one post: decode HTML entities, lowercase, replace URLs and
    @usernames with placeholders, and collapse whitespace.

    Identity terms, punctuation and profanity are deliberately kept, because
    they carry the meaning the classifier needs.
    """
    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"@\w+", " <user> ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    """Load the Kaggle CSV and validate it.

    Returns a DataFrame with columns ``text`` (raw tweet) and ``label`` (0/1/2).
    Rows with a missing tweet, blank tweet or invalid class id are dropped and
    counted in the log.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Download train.csv from Kaggle (see README).")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required column(s) {missing}; found {list(df.columns)}.")
    if df.empty:
        raise ValueError(f"{path} contains no rows.")

    out = df[["tweet", "class"]].rename(columns={"tweet": "text", "class": "label"})
    n0 = len(out)
    out = out[out["label"].isin(range(NUM_CLASSES))].copy()
    out = out.dropna(subset=["text", "label"])
    out["text"] = out["text"].astype(str)
    out = out[out["text"].str.strip().ne("")].copy()
    out = out.reset_index(drop=True)
    if n0 - len(out):
        logger.warning("Dropped %d rows with missing/blank text or invalid labels", n0 - len(out))
    return out


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the text, then remove duplicates created by cleaning.

    Texts that appear with *different* labels are ambiguous, so every copy is
    removed. Remaining exact duplicates keep their first occurrence. This must
    run before splitting, so no text can end up in two splits.
    """
    out = df.copy()
    out["text"] = out["text"].apply(clean_text)
    n_labels = out.groupby("text")["label"].nunique()
    conflicting = n_labels[n_labels > 1].index
    out = out[~out["text"].isin(conflicting)].copy()
    before = len(out)
    out = out.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    logger.info("Removed %d texts with conflicting labels and %d duplicates; %d rows remain",
                len(conflicting), before - len(out), len(out))
    return out


def make_splits(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 train/validation/test split, exactly as in Part 1."""
    base = df[["text", "label"]].reset_index(drop=True)
    train, temp = train_test_split(base, test_size=VAL_RATIO + TEST_RATIO,
                                   stratify=base["label"], random_state=seed)
    val, test = train_test_split(temp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
                                 stratify=temp["label"], random_state=seed)
    splits = {name: d.reset_index(drop=True) for name, d in [("train", train), ("val", val), ("test", test)]}
    check_splits(splits)
    return splits


def check_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Raise if any text appears in more than one split."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(splits[a]["text"]) & set(splits[b]["text"])
            if overlap:
                raise ValueError(f"{len(overlap)} texts appear in both {a} and {b}.")


def file_hash(path: str | Path) -> str:
    """First 16 hex characters of the file's SHA-256 (as stored in split_metadata.json)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_splits(split_dir: str | Path, verify: bool = True) -> dict[str, pd.DataFrame]:
    """Load train/val/test CSVs, optionally verifying them against split_metadata.json."""
    split_dir = Path(split_dir)
    meta_path = split_dir / "split_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    splits = {}
    for name in ("train", "val", "test"):
        path = split_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing split file {path}. Unzip hate_speech_splits.zip (see README).")
        if verify and meta and file_hash(path) != meta["sha256_prefix"][name]:
            raise ValueError(f"{path} does not match the hash in {meta_path}; the split has changed.")
        # keep_default_na=False: a tweet such as "null" must stay text
        splits[name] = pd.read_csv(path, keep_default_na=False)
    return splits


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path, seed: int = SEED) -> dict:
    """Write the split CSVs and split_metadata.json (same format as Part 1)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(out_dir / f"{name}.csv", index=False)
    meta = {
        "seed": seed,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "method": "train_test_split stratified on label: 70% train, then 50/50 of remaining 30% into val/test",
        "label_mapping": {"0": "Hate Speech", "1": "Offensive Language", "2": "Neither"},
        "columns": ["text", "label"],
        "sizes": {n: len(d) for n, d in splits.items()},
        "class_counts": {n: {str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}
                         for n, d in splits.items()},
        "sha256_prefix": {n: file_hash(out_dir / f"{n}.csv") for n in splits},
    }
    (out_dir / "split_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, deduplicate and split the Kaggle dataset.")
    parser.add_argument("--input", default="train.csv", help="Path to the Kaggle CSV (tweet, class columns)")
    parser.add_argument("--output-dir", default="data/splits", help="Where to write train/val/test CSVs")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    splits = make_splits(deduplicate(load_raw_csv(args.input)), seed=args.seed)
    meta = save_splits(splits, args.output_dir, seed=args.seed)
    logger.info("Saved splits to %s: %s", args.output_dir, meta["sizes"])
    print(json.dumps(meta["sha256_prefix"], indent=2))


if __name__ == "__main__":
    main()
