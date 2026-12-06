"""Load the trained models and classify text.

Both models expose the same interface and return the same ``Prediction``
structure, so the app (and anything else) can switch between them freely.

Usage:
    python -m src.inference --model distilbert "text to classify"
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from src.data import DISPLAY_NAMES, LABEL_IDS, clean_text
from src.models.lstm import LSTMClassifier, LSTMTokenizer

logger = logging.getLogger(__name__)

MAX_CHARS = 1000      # input limit from the project spec (1-1,000 characters)
MIN_LETTERS = 2       # reject input that is only numbers, symbols or emoji

DEFAULT_LSTM_DIR = Path("artifacts/lstm")
DEFAULT_BERT_DIR = Path("artifacts/distilbert/best_model")
MODEL_NAMES = ("lstm", "distilbert")


class InputError(ValueError):
    """The text cannot be classified (empty, too long, no words...). Message is user-facing."""


class ModelUnavailableError(RuntimeError):
    """The model's files are missing or could not be loaded. Message is user-facing."""


@dataclass
class Prediction:
    """One classification result."""
    label_id: int
    label: str                          # "hate_speech" | "offensive_language" | "neither"
    probabilities: dict[str, float]     # keyed by label, sums to 1
    model_name: str

    @property
    def display_label(self) -> str:
        return DISPLAY_NAMES[self.label]

    def to_dict(self) -> dict:
        return asdict(self)


def validate_text(text: object) -> str:
    """Return the text if it can be classified, otherwise raise ``InputError``."""
    if not isinstance(text, str):
        raise InputError("Please enter some text.")
    if not text.strip():
        raise InputError("The text box is empty. Please type or paste a post.")
    if len(text) > MAX_CHARS:
        raise InputError(f"The text is {len(text):,} characters long; the limit is {MAX_CHARS:,}. "
                         "Please shorten it.")
    if sum(c.isalpha() for c in text) < MIN_LETTERS:
        raise InputError("Please enter text that contains words, not only numbers, symbols or emoji.")
    return text


class Predictor:
    """Base class: validation, batching and turning probabilities into ``Prediction``s."""

    model_name = "base"

    def _probabilities(self, cleaned: list[str]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, texts: str | list[str], batch_size: int = 64) -> list[Prediction]:
        """Classify one string or a list of strings. Raises ``InputError`` for invalid text."""
        if isinstance(texts, str):
            texts = [texts]
        for t in texts:
            validate_text(t)
        cleaned = [clean_text(t) for t in texts]
        probs = np.concatenate([self._probabilities(cleaned[i:i + batch_size])
                                for i in range(0, len(cleaned), batch_size)])
        out = []
        for p in probs:
            k = int(p.argmax())
            out.append(Prediction(label_id=k, label=LABEL_IDS[k],
                                  probabilities={LABEL_IDS[i]: float(p[i]) for i in range(len(LABEL_IDS))},
                                  model_name=self.model_name))
        return out

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]


def _require(paths: list[Path], model: str) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise ModelUnavailableError(
            f"{model} model files not found: {', '.join(missing)}. "
            "Download the trained artifacts and unzip them into artifacts/ (see README).")


class LSTMPredictor(Predictor):
    """BiLSTM from Part 1, loaded from vocab.json, preprocess_config.json and best_lstm.pt."""

    model_name = "lstm"

    def __init__(self, artifact_dir: str | Path = DEFAULT_LSTM_DIR, device: str = "cpu"):
        d = Path(artifact_dir)
        files = [d / "vocab.json", d / "preprocess_config.json", d / "best_lstm.pt"]
        _require(files, "LSTM")
        t0 = time.perf_counter()
        try:
            itos = json.loads(files[0].read_text())["itos"]
            cfg = json.loads(files[1].read_text())
            ckpt = torch.load(files[2], map_location="cpu", weights_only=True)
            self.tokenizer = LSTMTokenizer(itos, cfg["token_pattern"], cfg["max_len"], cfg["pad_idx"], cfg["unk_idx"])
            self.model = LSTMClassifier(**ckpt["model_args"])
            self.model.load_state_dict(ckpt["model_state"])
        except Exception as e:
            logger.exception("Failed to load LSTM from %s", d)
            raise ModelUnavailableError(f"LSTM model files in {d} could not be loaded ({type(e).__name__}).") from e
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        logger.info("Loaded LSTM from %s in %.2fs", d, time.perf_counter() - t0)

    def _probabilities(self, cleaned: list[str]) -> np.ndarray:
        ids, lengths = self.tokenizer.encode_batch(cleaned)
        with torch.no_grad():
            logits = self.model(ids.to(self.device), lengths.to(self.device))
        return torch.softmax(logits, dim=1).cpu().numpy()


class DistilBertPredictor(Predictor):
    """Fine-tuned DistilBERT from Part 2, loaded from its ``best_model/`` folder."""

    model_name = "distilbert"

    def __init__(self, model_dir: str | Path = DEFAULT_BERT_DIR, device: str = "cpu"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        d = Path(model_dir)
        _require([d / "config.json", d / "model.safetensors", d / "tokenizer.json", d / "train_info.json"],
                 "DistilBERT")
        t0 = time.perf_counter()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(d)
            self.model = AutoModelForSequenceClassification.from_pretrained(d)
            self.max_len = json.loads((d / "train_info.json").read_text())["max_len"]
        except Exception as e:
            logger.exception("Failed to load DistilBERT from %s", d)
            raise ModelUnavailableError(f"DistilBERT files in {d} could not be loaded ({type(e).__name__}).") from e
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        logger.info("Loaded DistilBERT from %s in %.2fs", d, time.perf_counter() - t0)

    def _probabilities(self, cleaned: list[str]) -> np.ndarray:
        enc = self.tokenizer(cleaned, truncation=True, max_length=self.max_len,
                             padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        return torch.softmax(logits.float(), dim=1).cpu().numpy()


def load_predictor(name: str, lstm_dir: str | Path = DEFAULT_LSTM_DIR,
                   bert_dir: str | Path = DEFAULT_BERT_DIR, device: str = "cpu") -> Predictor:
    """Create the predictor for ``"lstm"`` or ``"distilbert"``."""
    if name == "lstm":
        return LSTMPredictor(lstm_dir, device)
    if name == "distilbert":
        return DistilBertPredictor(bert_dir, device)
    raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a post with a trained model.")
    parser.add_argument("text", help="Text to classify (1-1,000 characters)")
    parser.add_argument("--model", choices=MODEL_NAMES, default="distilbert")
    parser.add_argument("--lstm-dir", default=str(DEFAULT_LSTM_DIR))
    parser.add_argument("--bert-dir", default=str(DEFAULT_BERT_DIR))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        pred = load_predictor(args.model, args.lstm_dir, args.bert_dir).predict_one(args.text)
    except (InputError, ModelUnavailableError) as e:
        raise SystemExit(f"Error: {e}")
    print(json.dumps(pred.to_dict(), indent=2))


if __name__ == "__main__":
    main()
