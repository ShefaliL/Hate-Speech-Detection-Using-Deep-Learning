"""The Gradio callback handles valid input, bad input and missing models without crashing."""
from pathlib import Path

import pytest

from conftest import BERT_DIR, LSTM_DIR

gr = pytest.importorskip("gradio")
from app import MODEL_CHOICES, NOTICE, ModelCache, build_app, make_classifier  # noqa: E402

DISTILBERT, LSTM = list(MODEL_CHOICES)


@pytest.fixture(scope="module")
def classify():
    return make_classifier(ModelCache(LSTM_DIR, BERT_DIR))


@pytest.mark.parametrize("bad", ["", "   ", "!!!", "a" * 1001])
def test_bad_input_gives_message_not_crash(classify, bad):
    scores, msg = classify(bad, LSTM)
    assert scores is None and msg.startswith("⚠️")


def test_unknown_model_choice(classify):
    scores, msg = classify("hello there", "GPT")
    assert scores is None and "choose a model" in msg


@pytest.mark.parametrize("choice", [DISTILBERT, LSTM])
def test_valid_prediction(classify, choice):
    model_file = BERT_DIR / "model.safetensors" if "DistilBERT" in choice else LSTM_DIR / "best_lstm.pt"
    if not model_file.exists():
        pytest.skip("model artifacts not downloaded")
    scores, msg = classify("Have a wonderful day, I hope your exam goes well!", choice)
    assert set(scores) == {"Hate Speech", "Offensive Language", "Neutral/Other"}
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)
    assert NOTICE in msg


def test_missing_model_files_give_message(tmp_path):
    classify = make_classifier(ModelCache(tmp_path / "lstm", tmp_path / "bert"))
    for choice in MODEL_CHOICES:
        scores, msg = classify("Have a nice day", choice)
        assert scores is None and msg.startswith("❌") and "not found" in msg


def test_app_builds_and_shows_notice(tmp_path):
    demo = build_app(ModelCache(Path(tmp_path), Path(tmp_path)))
    assert isinstance(demo, gr.Blocks)
    assert NOTICE == ("Research demo only. Predictions can be inaccurate or biased; "
                      "do not use for automated moderation.")
