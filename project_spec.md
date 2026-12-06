# Hate Speech Detection Using Deep Learning — Project Specification

## 1. Project Overview & Context

**The Problem:** Social media contains harmful language, but offensive wording is not always hate speech. Manual review is slow, and automated systems can confuse profanity, humor, and identity-directed attacks. This project studies the strengths and limitations of deep learning for classifying short English social-media posts.

**The Solution:** Build a **text-only, three-class classifier** and compare an LSTM neural network with a fine-tuned DistilBERT transformer on the same held-out test set. A small Gradio app will accept a pasted post and show the predicted label and class probabilities. Predictions are educational demonstrations, **not authoritative moderation decisions**.

**Target Audience/User:** Students, instructors, and researchers exploring NLP. A user enters one English text post, selects an available trained model, and reviews its prediction. No account is required.

**Success Criteria:** Both models train reproducibly, predict all three labels, and produce comparable evaluation reports (macro F1, per-class precision/recall/F1, confusion matrix). The demo handles valid text and invalid input without crashing. No minimum accuracy is promised before experimentation.

## 2. The Technology Stack

- **Core language:** Python 3.11.
- **ML and NLP:** PyTorch 2.5.x (LSTM and training loops); Transformers 4.46.x (DistilBERT tokenizer/model); scikit-learn 1.5.x (splitting and metrics); pandas 2.2.x; NumPy 1.26.x.
- **App and visualization:** Gradio 5.x; Matplotlib 3.9.x; Seaborn 0.13.x.
- **Development:** Jupyter/Google Colab for training, VS Code locally, Git/GitHub for version control. Use `requirements.txt` with tested exact versions and a README with setup commands; the versions above are intended targets and must be verified together in a clean environment before freezing dependencies.
- **Hardware/deployment:** Free Google Colab GPU when available (CPU fallback with reduced experiments). Run the Gradio app locally. No paid APIs, cloud database, always-on hosting, or specialized hardware required.
- **Model choice:** LSTM is a lightweight sequence-model baseline; DistilBERT is a smaller pretrained transformer. Both use PyTorch to reduce framework complexity.

## 3. Core Features & MVP (Minimum Viable Product)

**Phase 1 (The MVP):**
1. Load the public Kaggle *Hate Speech and Offensive Language* labeled CSV; document source, license/usage terms, label counts, and limitations. Map original labels consistently: `0 = hate_speech`, `1 = offensive_language`, `2 = neither` (display `neither` as **Neutral/Other**, not proof of harmlessness).
2. Remove duplicate posts **before splitting**; create stratified train/validation/test splits (70%/15%/15%, fixed seed 42). Fit LSTM vocabulary only on training data. Preserve the untouched test set until final evaluation.
3. Implement an LSTM classifier in PyTorch with tokenization, padded sequences, embeddings, and a three-logit output layer. Train with validation-based early stopping and save the best checkpoint.
4. Implement a command-line or notebook function `predict(text) -> {label, probabilities}` for one nonempty English text input.
5. Evaluate the LSTM on the held-out test set and save a classification report and confusion matrix.

**Phase 2 (Enhancements — only after MVP passes tests and is committed):**
1. Fine-tune `distilbert-base-uncased` on the **same splits**, with its own tokenizer and validation-based checkpoint selection.
2. Compare LSTM vs. DistilBERT using macro F1 as the primary metric, plus weighted F1, per-class precision/recall, confusion matrices, inference latency, and examples of misclassifications.
3. Build a minimal Gradio app with a text box, model selector, Predict button, predicted label, and class-probability display; show a caution that results may be wrong or biased.
4. Add an optional short analysis of class imbalance and errors on ambiguous language; do not promise reliable sarcasm detection.

**Out of Scope (Anti-Goals):** No voice/audio, image/video, multilingual detection, live social-media scraping, user accounts, database, cloud deployment, automatic content removal, user profiling, or claims of production-ready moderation. Do not add LLM APIs or extra models without approval.

## 4. Data Architecture & State Management

**Inputs:** A local UTF-8 CSV containing `tweet` and `class` columns (plus optional source IDs); at inference, one pasted English text string (1–1,000 characters). Training scripts accept explicit data and output paths, batch size, learning rate, epochs, and random seed.

**Outputs:** Predicted class (`hate_speech`, `offensive_language`, or `neither`), probabilities for each class, saved PyTorch model weights/tokenizer or vocabulary, evaluation metrics (`metrics.json`), and confusion-matrix images. Probabilities are model scores, not calibrated guarantees.

**Primary data structures (no database):**

| Structure | Fields |
|---|---|
| `PostRecord` | `text: str`, `label_id: int` (0/1/2), `split: train/val/test` |
| `Prediction` | `label_id: int`, `label: str`, `probabilities: dict[str, float]`, `model_name: str` |
| `ExperimentResult` | `model_name`, `seed`, `hyperparameters`, `macro_f1`, `weighted_f1`, `per_class_metrics`, `confusion_matrix` |

**Data flow:** CSV → validate/deduplicate → stratified splits → model-specific tokenization → train on training split → tune/early-stop on validation split → evaluate once on test split → save artifacts → load selected model in Gradio → return prediction. Use the same immutable split IDs for both models. Never train on test data or leak test text into vocabulary building.

**Repository layout:** `data/` (local, raw dataset excluded from Git), `src/data.py`, `src/models/lstm.py`, `src/train_lstm.py`, `src/train_bert.py`, `src/evaluate.py`, `src/inference.py`, `app.py`, `tests/`, `artifacts/` (generated files excluded from Git), `requirements.txt`, `README.md`, `project_spec.md`.

## 5. AI System Rules & Aesthetics (The "Vibe")

**Code style and architecture:** Use readable, modular Python with type hints and docstrings for public functions. Separate data loading, preprocessing, model definition, training, evaluation, and UI. Use configuration constants/CLI arguments rather than hidden hard-coded paths. Prefer simple functions over unnecessary abstractions. Avoid duplicating preprocessing between training and inference.

**Rules for AI coding agents:** Read this specification before coding. Implement one phase and one testable component at a time. Explain any proposed dependency or architecture change and obtain approval before changing scope. Keep a brief `DECISIONS.md` record of decisions and alternatives. Do not invent metrics, dataset properties, or successful runs; report actual results only. Commit working milestones to Git. Never commit datasets, large checkpoints, tokens, or secrets.

**Error handling and testing:** Validate CSV columns, class IDs, empty data, file paths, missing model files, and input length. Show helpful UI errors for blank/oversized inputs. Log failures with timestamps and actionable messages; never silently substitute fake predictions. Add tests for label mapping, deduplication, split non-overlap, preprocessing consistency, and prediction output shape/probability sum. Set random seeds and record software versions; note that GPU runs may still vary slightly.

**UI/UX aesthetics:** Minimal, accessible, dark-mode-friendly Gradio layout with high-contrast text, one prominent input box, clear label descriptions, and a simple probability chart. Display a short notice: *“Research demo only. Predictions can be inaccurate or biased; do not use for automated moderation.”* Avoid displaying unnecessary harmful example posts by default.

**Ethics and constraints:** Preserve identity-related words when they are necessary to understand the text; do not blindly remove them as stopwords. Acknowledge annotation bias, minority-class performance, dialect effects, and the distinction between offensive and identity-directed hateful language. Use only legally accessible data and respect dataset usage terms. Never claim that the `neither` label means a post is safe in every context.
