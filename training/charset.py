"""Shared numeric dictionary and decoding helpers for Stage 1 training & ONNX export.

Enforces the strict numeric character set required by the lab OCR specification:
    0123456789.,-
No alphabetic characters or arbitrary punctuation can ever be encoded or emitted.
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

# Exact allowed character dictionary (13 characters)
ALLOWED_CHARS: str = "0123456789.,-"
ALLOWED_CHAR_SET: frozenset[str] = frozenset(ALLOWED_CHARS)

# CTC index convention: 0 = blank, 1..13 = ALLOWED_CHARS
CTC_BLANK_IDX: int = 0
IDX_TO_CHAR: dict[int, str] = {i + 1: ch for i, ch in enumerate(ALLOWED_CHARS)}
CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(ALLOWED_CHARS)}
NUM_CTC_CLASSES: int = len(ALLOWED_CHARS) + 1  # 14


def sanitize_numeric_label(text: str) -> str:
    """Strip whitespace and filter text strictly to ALLOWED_CHARS."""
    cleaned = text.strip().replace(" ", "")
    return "".join(ch for ch in cleaned if ch in ALLOWED_CHAR_SET)


def validate_numeric_label(text: str) -> bool:
    """Return True iff text is non-empty and every character belongs to ALLOWED_CHARS."""
    if not text:
        return False
    return all(ch in ALLOWED_CHAR_SET for ch in text)


def encode_ctc_label(text: str) -> list[int]:
    """Encode a validated numeric string into CTC class indices (1..13)."""
    cleaned = sanitize_numeric_label(text)
    if not cleaned:
        raise ValueError(f"Label contains no valid numeric characters: {text!r}")
    return [CHAR_TO_IDX[ch] for ch in cleaned]


def decode_ctc_greedy(probs: np.ndarray) -> tuple[str, float, list[float]]:
    """Greedy CTC decoding from softmax probabilities of shape (T, C).

    Returns:
        (decoded_text, overall_confidence, per_char_confidences)
    where overall_confidence uses the minimum character confidence so that any
    single uncertain digit reliably triggers Active Learning (< 0.95).
    """
    if probs.ndim != 2 or probs.shape[1] != NUM_CTC_CLASSES:
        raise ValueError(
            f"Expected probs shape (T, {NUM_CTC_CLASSES}), got {probs.shape}"
        )

    pred_indices = np.argmax(probs, axis=1)
    pred_scores = np.max(probs, axis=1)

    chars: list[str] = []
    char_confs: list[float] = []

    prev_idx = CTC_BLANK_IDX
    run_scores: list[float] = []

    def _flush_run(idx: int, scores: list[float]) -> None:
        if idx != CTC_BLANK_IDX and scores:
            chars.append(IDX_TO_CHAR[idx])
            # Take peak probability within a repeated character run
            char_confs.append(float(max(scores)))

    for idx, score in zip(pred_indices.tolist(), pred_scores.tolist()):
        if idx == prev_idx:
            if idx != CTC_BLANK_IDX:
                run_scores.append(score)
        else:
            _flush_run(prev_idx, run_scores)
            prev_idx = idx
            run_scores = [score] if idx != CTC_BLANK_IDX else []
    _flush_run(prev_idx, run_scores)

    text = "".join(chars)
    if not char_confs:
        return "", 0.0, []

    overall_conf = float(min(char_confs))
    return text, overall_conf, char_confs


def build_parseq_allowed_mask(
    charset_str: Sequence[str],
    eos_idx: int = 0,
) -> np.ndarray:
    """Build a boolean allow-mask for PARSeq logits: [eos, *charset_str].

    PARSeq decoder outputs logits of size len(charset_str) + 1 where index 0 is <eos>
    and indices 1..N map to charset_str[0..N-1].
    """
    vocab_size = len(charset_str) + 1
    mask = np.zeros(vocab_size, dtype=bool)
    mask[eos_idx] = True
    for i, ch in enumerate(charset_str):
        token_idx = i + 1 if i + 1 != eos_idx else i
        if ch in ALLOWED_CHAR_SET and token_idx < vocab_size:
            mask[token_idx] = True
    return mask
