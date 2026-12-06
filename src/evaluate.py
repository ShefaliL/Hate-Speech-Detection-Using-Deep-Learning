"""Compute test-set metrics for both models from their saved prediction files.

Writes ``metrics.json`` (one ``ExperimentResult`` per model), a classification
report and a confusion-matrix image per model. The full analysis (bootstrap
intervals, calibration, error analysis, latency) is in the Part 3 notebook.

Usage:
    python -m src.evaluate --output-dir results
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.data import DISPLAY_NAMES, LABEL_IDS, SEED, file_hash

logger = logging.getLogger(__name__)

PROB_COLS = ["prob_hate_speech", "prob_offensive_language", "prob_neither"]


def experiment_result(model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
                      hyperparameters: dict, seed: int = SEED) -> dict:
    """Metrics for one model in the spec's ``ExperimentResult`` format."""
    labels = list(range(len(LABEL_IDS)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "model_name": model_name,
        "seed": seed,
        "hyperparameters": hyperparameters,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class_metrics": {
            LABEL_IDS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_confusion_matrix(cm: np.ndarray, title: str, path: Path) -> None:
    """Save a counts + row-normalised confusion matrix image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    names = [DISPLAY_NAMES[l] for l in LABEL_IDS]
    cmap = sns.light_palette("#1757ac", as_cmap=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, cbar=False, ax=axes[0], xticklabels=names,
                yticklabels=names, linewidths=2, linecolor="white")
    sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".2f", cmap=cmap, vmin=0, vmax=1,
                cbar=False, ax=axes[1], xticklabels=names, yticklabels=names, linewidths=2, linecolor="white")
    axes[0].set_title(f"{title}: counts")
    axes[1].set_title(f"{title}: row-normalised")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_predictions(path: Path, pred_col: str, test_csv: Path | None) -> pd.DataFrame:
    """Load a predictions CSV and check it lines up with the test split."""
    if not path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {path} (see README for the artifacts).")
    df = pd.read_csv(path, keep_default_na=False)
    for col in ["text", "label", pred_col]:
        if col not in df.columns:
            raise ValueError(f"{path} has no column {col!r}.")
    if test_csv is not None and test_csv.is_file():
        test = pd.read_csv(test_csv, keep_default_na=False)
        if df["text"].tolist() != test["text"].tolist() or df["label"].tolist() != test["label"].tolist():
            raise ValueError(f"{path} rows do not match {test_csv}.")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate both models on the held-out test set.")
    parser.add_argument("--lstm-dir", default="artifacts/lstm")
    parser.add_argument("--bert-dir", default="artifacts/distilbert")
    parser.add_argument("--split-dir", default="artifacts/splits")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lstm_dir, bert_dir, split_dir = Path(args.lstm_dir), Path(args.bert_dir), Path(args.split_dir)
    test_csv = split_dir / "test.csv"

    lstm_cfg = json.loads((lstm_dir / "preprocess_config.json").read_text())
    bert_info = json.loads((bert_dir / "best_model" / "train_info.json").read_text())
    models = [
        ("lstm", lstm_dir / "lstm_test_predictions.csv", "lstm_pred", lstm_cfg),
        ("distilbert", bert_dir / "distilbert_test_predictions.csv", "distilbert_pred",
         bert_info["hyperparameters"]),
    ]

    results, reports = [], []
    for name, path, col, hparams in models:
        df = load_predictions(path, col, test_csv)
        res = experiment_result(name, df["label"].to_numpy(), df[col].to_numpy(), hparams)
        results.append(res)
        reports.append(f"===== {name} =====\n" + classification_report(
            df["label"], df[col], labels=[0, 1, 2], target_names=[DISPLAY_NAMES[l] for l in LABEL_IDS], digits=3))
        save_confusion_matrix(np.array(res["confusion_matrix"]), name.upper() if name == "lstm" else "DistilBERT",
                              out / f"confusion_matrix_{name}.png")
        logger.info("%s: accuracy %.4f | macro F1 %.4f | weighted F1 %.4f",
                    name, res["accuracy"], res["macro_f1"], res["weighted_f1"])

    payload = {"test_split_sha256_prefix": file_hash(test_csv) if test_csv.is_file() else None,
               "results": results}
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    (out / "classification_reports.txt").write_text("\n".join(reports))
    logger.info("Wrote metrics.json, classification_reports.txt and confusion matrices to %s", out)


if __name__ == "__main__":
    main()
