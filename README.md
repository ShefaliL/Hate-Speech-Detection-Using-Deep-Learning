Team Members - Shefali Luley, Mitaali Dayal

# Hate Speech Detection Using Deep Learning

A three-class text classifier for short English social-media posts (**Hate Speech**, **Offensive Language**, **Neutral/Other**), comparing a BiLSTM trained from scratch with a fine-tuned DistilBERT on the same held-out test set, plus a small Gradio demo.

> **Research demo only. Predictions can be inaccurate or biased; do not use for automated moderation.**

**Live demo:** <https://huggingface.co/spaces/dayalmitaali25/hate-speech-detection> (no account needed; may take about a minute to wake up if nobody has used it recently).

**Team:** Shefali Luley (Parts 1 and 4), Mitaali Dayal (Parts 2 and 3). Course project, Deep Learning, Fall 2026.

## Results (test set, 3,682 tweets)

| | BiLSTM | DistilBERT |
|---|---|---|
| Accuracy | 0.877 | **0.890** |
| **Macro F1** (primary metric) | 0.719 | **0.756** |
| Weighted F1 | 0.881 | **0.898** |
| Hate Speech F1 (precision / recall) | 0.388 (0.36 / 0.42) | **0.446** (0.37 / 0.56) |
| Offensive Language F1 | 0.926 | **0.934** |
| Neutral/Other F1 | 0.844 | **0.888** |
| Single-tweet latency, laptop CPU | **6.4 ms** | 64.5 ms |
| Parameters / size on disk | **1.7 M / 6.7 MB** | 67 M / 269 MB |

DistilBERT is better on every quality metric. The macro-F1 gain is +0.036 (95% bootstrap CI +0.017 to +0.055; McNemar p = 0.006). The LSTM is about 10× faster on a laptop CPU and 40× smaller.

Both models struggle with hate speech: about 2 in 3 "Hate Speech" predictions are wrong, and 40% of hate tweets are missed by both. They also show identity-term bias: neutral sentences such as *"i am a white person."* are labelled Hate Speech. See the [Part 3 notebook](Part3_Model_Evaluation_and_Comparison.ipynb) for the full analysis, and [`results/`](results/) for the charts and tables.

## Dataset

- **Source:** *Hate Speech and Offensive Language* dataset, from Davidson, T., Warmsley, D., Macy, M. & Weber, I. (2017), "Automated Hate Speech Detection and the Problem of Offensive Language", *Proceedings of ICWSM*. Original release: <https://github.com/t-davidson/hate-speech-and-offensive-language>; we used the Kaggle copy (`train.csv`, 24,783 tweets).
- **License:** the original repository is released under the **MIT License**.
- **Labels:** majority vote of CrowdFlower annotators. `class` 0 = hate speech (1,430 tweets, 5.8%), 1 = offensive language (19,190, 77.4%), 2 = neither (4,163, 16.8%).
- **After cleaning and deduplication:** 24,544 tweets, split 70/15/15 (17,180 / 3,682 / 3,682) with stratification and seed 42.
- **Limitations:** English Twitter posts from 2017 only. Labels are subjective and contain noise. The data is heavily imbalanced, and published work reports racial bias in this dataset: tweets in African-American English are more often labelled (and predicted) as offensive or hateful. "Neither" does not mean a post is safe.

## Repository layout

```
├── Part1_LSTM_Hate_Speech_Classification_Final.ipynb    # Part 1: data preparation + BiLSTM (Colab)
├── Part2_DistilBERT_Hate_Speech_Classification.ipynb    # Part 2: DistilBERT fine-tuning (Colab, T4 GPU)
├── Part3_Model_Evaluation_and_Comparison.ipynb          # Part 3: evaluation, error and bias analysis
├── Hate_Speech_Classification_Combined_1_to_4.ipynb     # Parts 1–4 in one Colab notebook, incl. Gradio demo
├── app.py                     # Gradio app (run locally)
├── src/
│   ├── data.py                # label mapping, cleaning, deduplication, splits
│   ├── models/lstm.py         # BiLSTM model + tokenizer
│   ├── inference.py           # load either model and predict
│   └── evaluate.py            # metrics.json, reports, confusion matrices
├── tests/                     # pytest suite (data, preprocessing, inference, app)
├── results/                   # metrics.json, confusion matrices, results/part3/ charts and tables
├── train.csv                  # raw Kaggle dataset
├── hate_speech_splits.zip     # train/val/test splits + split_metadata.json (hashes)
├── lstm_artifacts.zip         # LSTM checkpoint, vocabulary, test predictions
├── artifacts/                 # unpacked artifacts (git-ignored)
├── requirements.txt
├── DECISIONS.md               # design decisions and deviations from the spec
└── project_spec.md            # original project specification
```

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Get the trained models

The LSTM and the splits are in this repository. The DistilBERT model (268 MB) is too large for GitHub and is shared separately.

1. Download `distilbert_artifacts.zip` from the project's Google Drive folder: `<ADD SHARED LINK HERE>`.
2. Unpack everything into `artifacts/`:

```bash
mkdir -p artifacts
unzip -o lstm_artifacts.zip -d artifacts/lstm
unzip -o hate_speech_splits.zip -d artifacts/splits
unzip -o /path/to/distilbert_artifacts.zip -d artifacts/distilbert
```

Expected files: `artifacts/lstm/best_lstm.pt`, `artifacts/splits/test.csv` and `artifacts/distilbert/best_model/model.safetensors`.

## Usage

```bash
python app.py                                    # Gradio demo at http://127.0.0.1:7860
python app.py --share                            # also create a temporary public link

python -m src.inference --model lstm "some text to classify"     # one prediction as JSON
python -m src.evaluate --output-dir results                      # recompute metrics.json + confusion matrices
python -m src.data --input train.csv --output-dir data/splits    # regenerate the splits from the raw CSV

pytest                                           # run the test suite
```

To update the live demo after changing the code: `bash scripts/make_hf_space.sh`, then upload the `hf_space/` folder to the Space (see `DECISIONS.md` #15).

The app works with only one model present: the missing one shows an error message instead of crashing. Empty input, input with no words and input over 1,000 characters are rejected with a message.

### Re-training

Training was done in Google Colab (T4 GPU). Open the notebook, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*:

- **LSTM:** `Part1_...ipynb` (upload the Kaggle `train.csv` when asked).
- **DistilBERT:** `Part2_...ipynb` (upload `hate_speech_splits.zip`). About 3 minutes on a T4. Set `SMOKE_TEST = True` for a quick end-to-end check first.
- **Everything in one go:** `Hate_Speech_Classification_Combined_1_to_4.ipynb`.

Seeds are fixed (42). GPU runs can still vary slightly.

## Tests

`pytest` runs 55 tests covering what the spec requires:

- label mapping
- deduplication
- splits that don't overlap and are stratified
- the pipeline reproducing the saved split files byte for byte
- preprocessing consistency between training and inference
- prediction shape, with probabilities that sum to 1
- both packaged models reproducing their saved test predictions
- input validation
- missing or corrupt model files
- the app's error handling

Tests that need the downloaded artifacts are skipped, not failed, if those files are absent.

## Limitations and responsible use

- **Not a moderation tool.** Precision on Hate Speech is about 0.37, so most hate flags are wrong.
- **Keyword shortcuts and identity-term bias.** For example, both models label *"i hate racists, everyone deserves respect"* as Hate Speech, and neutral mentions of some identity groups get high hate scores.
- **No context.** Sarcasm, quotation, reclaimed slurs and conversational context are not understood reliably.
- **Probabilities are not calibrated.** 59–65% of errors are made with at least 90% confidence.
- **Single training run per model.** There was no hyperparameter search. See `DECISIONS.md` for the trade-offs.
