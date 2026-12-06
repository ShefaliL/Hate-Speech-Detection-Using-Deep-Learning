#!/usr/bin/env bash
# Assemble the folder that is uploaded to the Hugging Face Space.
# Usage (from the repo root, after unpacking the artifacts into artifacts/):
#   bash scripts/make_hf_space.sh
#   hf upload dayalmitaali25/hate-speech-detection hf_space . --repo-type=space
set -euo pipefail

OUT=hf_space
rm -rf "$OUT"
mkdir -p "$OUT/src/models" "$OUT/artifacts/lstm" "$OUT/artifacts/distilbert/best_model"

for f in artifacts/lstm/best_lstm.pt artifacts/lstm/vocab.json artifacts/lstm/preprocess_config.json \
         artifacts/distilbert/best_model/config.json artifacts/distilbert/best_model/model.safetensors \
         artifacts/distilbert/best_model/tokenizer.json artifacts/distilbert/best_model/tokenizer_config.json \
         artifacts/distilbert/best_model/train_info.json; do
  [ -f "$f" ] || { echo "Missing $f - unpack the artifacts first (see README)." >&2; exit 1; }
  cp "$f" "$OUT/$f"
done

cp app.py "$OUT/"
cp src/__init__.py src/data.py src/inference.py "$OUT/src/"
cp src/models/__init__.py src/models/lstm.py "$OUT/src/models/"

# Gradio itself is installed by the Space (sdk_version below); training/test tools are not needed.
# ZeroGPU only supports PyTorch 2.8-2.13, so the Space uses newer versions than requirements.txt.
# This combination also passes the full test suite (see DECISIONS.md).
cat > "$OUT/requirements.txt" <<'EOF'
torch==2.9.1
transformers==4.57.6
scikit-learn==1.5.2
pandas==2.2.3
numpy==1.26.4
EOF

cat > "$OUT/README.md" <<'EOF'
---
title: Hate Speech Detection
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: LSTM vs DistilBERT classifier - hate speech, offensive lang
---

# Hate Speech & Offensive Language Classifier

**Research demo only. Predictions can be inaccurate or biased; do not use for automated moderation.**

Classifies one English post as **Hate Speech**, **Offensive Language** or **Neutral/Other** with either a
BiLSTM trained from scratch or a fine-tuned DistilBERT. Both were trained on the *Hate Speech and Offensive
Language* dataset (Davidson et al., 2017, MIT License).

Test-set macro F1: DistilBERT 0.756, LSTM 0.719. Both models often confuse hate speech with offensive
language and show identity-term bias; see the limitations section in the app.

Course project (Deep Learning, Fall 2026) by Shefali Luley and Mitaali Dayal.
Code: https://github.com/ShefaliL/Hate-Speech-Detection-Using-Deep-Learning
EOF

echo "Built $OUT/:"
du -sh "$OUT"
find "$OUT" -type f | sort
