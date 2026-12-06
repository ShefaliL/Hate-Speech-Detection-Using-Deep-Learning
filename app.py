"""Gradio demo: classify a post with the LSTM or the fine-tuned DistilBERT.

Usage:
    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # also create a temporary public link

Research demo only. Predictions can be inaccurate or biased; do not use for
automated moderation.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import gradio as gr

from src.data import DISPLAY_NAMES, LABEL_IDS
from src.inference import (DEFAULT_BERT_DIR, DEFAULT_LSTM_DIR, InputError, MAX_CHARS, ModelUnavailableError,
                           Predictor, load_predictor)

logger = logging.getLogger("app")

# Hugging Face Spaces sets SPACE_ID. On Spaces both models run on CPU (DistilBERT
# takes ~60 ms per post): ZeroGPU limits how many GPU runs visitors without a
# Hugging Face account get, so using the GPU would lock them out after a few clicks.
ON_SPACES = os.environ.get("SPACE_ID") is not None

try:  # the `spaces` package only exists on Hugging Face
    import spaces

    @spaces.GPU(duration=5)
    def _zerogpu_startup_check() -> None:
        """ZeroGPU refuses to start an app without at least one @spaces.GPU function.
        This one is never called: predictions run on CPU so visitors use no GPU quota."""
except ImportError:
    pass

NOTICE = ("Research demo only. Predictions can be inaccurate or biased; "
          "do not use for automated moderation.")

MODEL_CHOICES = {"DistilBERT (fine-tuned transformer)": "distilbert", "LSTM (BiLSTM baseline)": "lstm"}

LABEL_HELP = f"""
**What the labels mean** (as defined by the dataset's annotators):
- **{DISPLAY_NAMES['hate_speech']}**: language that expresses hatred towards, or is meant to demean, a group
  defined by identity (e.g. race, religion, sexual orientation).
- **{DISPLAY_NAMES['offensive_language']}**: profane, vulgar or insulting language that the annotators did not judge to be hate speech.
- **{DISPLAY_NAMES['neither']}**: neither of the above. This does **not** mean the post is safe in every context.
"""

LIMITATIONS = """
### Limitations and bias
- Trained on about 24,500 English tweets from 2017, labelled by crowd workers. Labels are subjective and noisy.
- The data is imbalanced (about 6% hate speech), and both models confuse hate speech with offensive language often:
  on the test set, roughly 2 in 3 "Hate Speech" predictions were wrong and about 40% of hate tweets were missed by both models.
- The models react to keywords. Neutral sentences that only mention some identity groups (for example "white")
  were labelled Hate Speech in our tests, and dialects such as African-American English may be over-flagged.
- Sarcasm, quotations, reclaimed terms and context (threads, authors) are not understood reliably.
- Probabilities are model scores, not calibrated certainty: many wrong predictions are made with over 90% confidence.

See the Part 3 notebook and README for the full evaluation.
"""


class ModelCache:
    """Loads each model on first use and keeps it in memory."""

    def __init__(self, lstm_dir: Path, bert_dir: Path, device: str = "cpu"):
        self.lstm_dir, self.bert_dir, self.device = Path(lstm_dir), Path(bert_dir), device
        self._models: dict[str, Predictor] = {}

    def get(self, name: str) -> Predictor:
        if name not in self._models:
            self._models[name] = load_predictor(name, self.lstm_dir, self.bert_dir, self.device)
        return self._models[name]

    def availability(self) -> dict[str, bool]:
        """Whether each model's files exist (without loading them)."""
        return {
            "lstm": (self.lstm_dir / "best_lstm.pt").is_file(),
            "distilbert": (self.bert_dir / "model.safetensors").is_file(),
        }


def make_classifier(cache: ModelCache):
    """Return the Gradio callback: (text, model choice) -> (probabilities, message)."""

    def classify(text: str, model_choice: str):
        model_name = MODEL_CHOICES.get(model_choice)
        if model_name is None:
            return None, "⚠️ Please choose a model."
        t0 = time.perf_counter()
        try:
            pred = cache.get(model_name).predict_one(text)
        except InputError as e:
            logger.info("Rejected input (%s, %d chars): %s", model_name, len(text or ""), e)
            return None, f"⚠️ {e}"
        except ModelUnavailableError as e:
            logger.error("Model unavailable (%s): %s", model_name, e)
            return None, f"❌ {e}"
        except Exception:
            logger.exception("Prediction failed (%s)", model_name)
            return None, "❌ Something went wrong while running the model. Check the server log for details."
        ms = (time.perf_counter() - t0) * 1000
        # Log metadata only, never the text itself
        logger.info("Predicted %s with %s (confidence %.3f, %d chars, %.0f ms)",
                    pred.label, model_name, pred.probabilities[pred.label], len(text), ms)
        scores = {DISPLAY_NAMES[l]: pred.probabilities[l] for l in LABEL_IDS}
        msg = (f"**{model_choice.split(' (')[0]}** predicts **{pred.display_label}** "
               f"with a score of {pred.probabilities[pred.label]:.1%}.\n\n*{NOTICE}*")
        return scores, msg

    return classify


def build_app(cache: ModelCache) -> gr.Blocks:
    """Create the Gradio interface."""
    classify = make_classifier(cache)
    avail = cache.availability()
    missing = [n for n, ok in avail.items() if not ok]
    status = ("✅ Both models found." if not missing else
              "⚠️ Model files not found for: " + ", ".join(missing) +
              ". Those models will show an error until the artifacts are downloaded (see README).")

    with gr.Blocks(title="Hate Speech & Offensive Language Classifier", theme=gr.themes.Default()) as demo:
        gr.Markdown("# Hate Speech & Offensive Language Classifier\n"
                    "Paste one English post and compare an LSTM with a fine-tuned DistilBERT.")
        gr.Markdown(f"> **{NOTICE}**")
        with gr.Row():
            with gr.Column(scale=3):
                # No max_length here on purpose: oversized input gets a clear error message instead
                text = gr.Textbox(label=f"Post to classify (1–{MAX_CHARS:,} characters)", lines=5,
                                  placeholder="Type or paste a post…")
                model = gr.Radio(list(MODEL_CHOICES), value=list(MODEL_CHOICES)[0], label="Model")
                with gr.Row():
                    clear = gr.ClearButton(value="Clear")
                    submit = gr.Button("Predict", variant="primary")
            with gr.Column(scale=2):
                probs = gr.Label(label="Class probabilities", num_top_classes=3)
                message = gr.Markdown()
        gr.Examples(
            examples=[["Have a wonderful day, I hope your exam goes well!", list(MODEL_CHOICES)[0]],
                      ["This traffic is absolutely ridiculous.", list(MODEL_CHOICES)[1]]],
            inputs=[text, model],
        )
        gr.Markdown(LABEL_HELP)
        gr.Markdown(LIMITATIONS)
        gr.Markdown(f"<sub>Model status: {status}</sub>")

        submit.click(classify, [text, model], [probs, message])
        text.submit(classify, [text, model], [probs, message])
        clear.add([text, probs, message])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Gradio demo.")
    parser.add_argument("--lstm-dir", default=str(DEFAULT_LSTM_DIR))
    parser.add_argument("--bert-dir", default=str(DEFAULT_BERT_DIR))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    # Hosts such as Hugging Face Spaces set these environment variables
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cache = ModelCache(Path(args.lstm_dir), Path(args.bert_dir), args.device)
    logger.info("Model files available: %s (device %s)", cache.availability(), args.device)
    if ON_SPACES:
        # Load both models at startup so the first visitor doesn't wait
        for name in ("lstm", "distilbert"):
            try:
                cache.get(name)
            except ModelUnavailableError as e:
                logger.error("Could not preload %s: %s", name, e)
    build_app(cache).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
