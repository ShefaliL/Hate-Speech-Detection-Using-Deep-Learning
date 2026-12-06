"""BiLSTM classifier and its tokenizer (identical to the Part 1 notebook)."""
from __future__ import annotations

import re

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

PAD, UNK = "<pad>", "<unk>"


class LSTMClassifier(nn.Module):
    """Embedding -> 2-layer bidirectional LSTM -> small MLP head with 3 logits.

    Padding is skipped with ``pack_padded_sequence``. The sentence vector is the
    final forward and backward hidden states of the top layer, concatenated.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128,
                 num_layers: int = 2, num_classes: int = 3, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.classifier(self.dropout(h))


class LSTMTokenizer:
    """Regex tokenizer + training-split vocabulary, loaded from the saved artifacts."""

    def __init__(self, itos: list[str], token_pattern: str, max_len: int, pad_idx: int, unk_idx: int):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.pattern = re.compile(token_pattern)
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.unk_idx = unk_idx

    def tokenize(self, cleaned_text: str) -> list[str]:
        """Split already-cleaned text into tokens (keeps <user>, <url>, ! and ?)."""
        return self.pattern.findall(cleaned_text)

    def encode(self, cleaned_text: str) -> tuple[list[int], int]:
        """Return (padded token ids, true length >= 1) for one cleaned text."""
        ids = [self.stoi.get(t, self.unk_idx) for t in self.tokenize(cleaned_text)][: self.max_len]
        length = max(len(ids), 1)
        return ids + [self.pad_idx] * (self.max_len - len(ids)), length

    def encode_batch(self, cleaned_texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode several cleaned texts into (ids, lengths) tensors."""
        encoded = [self.encode(t) for t in cleaned_texts]
        ids = torch.tensor([e[0] for e in encoded], dtype=torch.long)
        lengths = torch.tensor([e[1] for e in encoded], dtype=torch.long)
        return ids, lengths
