"""Shared paths and fixtures. Tests that need the trained models or data are
skipped (not failed) when those files have not been downloaded."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW_CSV = ROOT / "train.csv"
SPLIT_DIR = ROOT / "artifacts" / "splits"
LSTM_DIR = ROOT / "artifacts" / "lstm"
BERT_ROOT = ROOT / "artifacts" / "distilbert"
BERT_DIR = BERT_ROOT / "best_model"


def require(path: Path, what: str) -> None:
    if not path.exists():
        pytest.skip(f"{what} not found at {path} (see README to download it)")


@pytest.fixture(scope="session")
def test_split():
    require(SPLIT_DIR / "test.csv", "Split files")
    from src.data import load_splits
    return load_splits(SPLIT_DIR)["test"]


@pytest.fixture(scope="session")
def lstm():
    require(LSTM_DIR / "best_lstm.pt", "LSTM artifacts")
    from src.inference import LSTMPredictor
    return LSTMPredictor(LSTM_DIR)


@pytest.fixture(scope="session")
def distilbert():
    require(BERT_DIR / "model.safetensors", "DistilBERT model")
    from src.inference import DistilBertPredictor
    return DistilBertPredictor(BERT_DIR)
