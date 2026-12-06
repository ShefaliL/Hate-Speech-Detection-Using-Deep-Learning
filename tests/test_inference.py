"""Preprocessing consistency, prediction output and error-handling tests."""
import pandas as pd
import pytest

from conftest import BERT_ROOT, LSTM_DIR
from src.data import LABEL_IDS, clean_text
from src.inference import (MAX_CHARS, InputError, LSTMPredictor, DistilBertPredictor, ModelUnavailableError,
                           validate_text)

PROB_COLS = ["prob_hate_speech", "prob_offensive_language", "prob_neither"]


# ---------- input validation ----------

@pytest.mark.parametrize("bad", ["", "   ", "\n\t", "12345 !!!", "😂😂😂", "a" * (MAX_CHARS + 1), None, 42])
def test_invalid_input_rejected(bad):
    with pytest.raises(InputError):
        validate_text(bad)


@pytest.mark.parametrize("ok", ["hi", "a" * MAX_CHARS, "great game 😂🔥", "Tom &amp; Jerry"])
def test_valid_input_accepted(ok):
    assert validate_text(ok) == ok


# ---------- missing model files ----------

def test_missing_lstm_files(tmp_path):
    with pytest.raises(ModelUnavailableError, match="not found"):
        LSTMPredictor(tmp_path)


def test_missing_distilbert_files(tmp_path):
    with pytest.raises(ModelUnavailableError, match="not found"):
        DistilBertPredictor(tmp_path)


def test_corrupt_lstm_checkpoint(tmp_path):
    if not (LSTM_DIR / "vocab.json").exists():
        pytest.skip("LSTM artifacts not downloaded")
    for name in ["vocab.json", "preprocess_config.json"]:
        (tmp_path / name).write_text((LSTM_DIR / name).read_text())
    (tmp_path / "best_lstm.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ModelUnavailableError, match="could not be loaded"):
        LSTMPredictor(tmp_path)


# ---------- preprocessing consistency ----------

def test_split_text_is_already_clean(test_split):
    """Inference cleans input again; that must not change the (already clean) training text."""
    changed = sum(clean_text(t) != t for t in test_split["text"])
    assert changed == 0


# ---------- prediction output ----------

@pytest.mark.parametrize("model", ["lstm", "distilbert"])
def test_prediction_shape_and_probabilities(model, request):
    predictor = request.getfixturevalue(model)
    preds = predictor.predict(["have a nice day", "you are a stupid idiot", "@user check http://x.co"])
    assert len(preds) == 3
    for p in preds:
        assert p.model_name == model
        assert p.label_id in (0, 1, 2) and p.label == LABEL_IDS[p.label_id]
        assert set(p.probabilities) == set(LABEL_IDS)
        assert all(0.0 <= v <= 1.0 for v in p.probabilities.values())
        assert sum(p.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert p.probabilities[p.label] == max(p.probabilities.values())


@pytest.mark.parametrize("model", ["lstm", "distilbert"])
def test_predict_rejects_invalid_input(model, request):
    with pytest.raises(InputError):
        request.getfixturevalue(model).predict(["fine text", ""])


@pytest.mark.parametrize("model", ["lstm", "distilbert"])
def test_batch_matches_single(model, request):
    predictor = request.getfixturevalue(model)
    texts = ["have a nice day", "that movie was terrible", "shut up idiot"]
    batch = predictor.predict(texts)
    for t, b in zip(texts, batch):
        assert predictor.predict_one(t).label == b.label


def test_lstm_reproduces_saved_test_predictions(lstm):
    """The packaged LSTM gives the same answers as the evaluated Part 1 model on every test tweet."""
    df = pd.read_csv(LSTM_DIR / "lstm_test_predictions.csv", keep_default_na=False)
    preds = lstm.predict(df["text"].tolist())
    assert [p.label_id for p in preds] == df["lstm_pred"].tolist()
    if set(PROB_COLS) <= set(df.columns):
        got = [[p.probabilities[l] for l in LABEL_IDS] for p in preds]
        assert pd.DataFrame(got).values == pytest.approx(df[PROB_COLS].values, abs=1e-4)


def test_distilbert_reproduces_saved_test_predictions(distilbert):
    """Same check for DistilBERT on the first 300 test tweets (the full set is slow on CPU)."""
    df = pd.read_csv(BERT_ROOT / "distilbert_test_predictions.csv", keep_default_na=False).head(300)
    preds = distilbert.predict(df["text"].tolist())
    assert [p.label_id for p in preds] == df["distilbert_pred"].tolist()
    got = [[p.probabilities[l] for l in LABEL_IDS] for p in preds]
    assert pd.DataFrame(got).values == pytest.approx(df[PROB_COLS].values, abs=1e-4)
