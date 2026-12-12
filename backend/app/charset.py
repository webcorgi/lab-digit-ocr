"""Strict numeric output dictionary (`0123456789.,-`) and ONNX logit decoders.

Defense-in-depth:
    Even if an exported ONNX model already restricts or masks its output space,
    these decoders enforce `ALLOWED_CHARS` mathematically at softmax/argmax time so
    non-numeric characters can never leak into Excel output.
"""

from __future__ import annotations

import re
import numpy as np

ALLOWED_CHARS: str = "0123456789.,-"
ALLOWED_CHAR_SET: frozenset[str] = frozenset(ALLOWED_CHARS)
CTC_BLANK_IDX: int = 0
IDX_TO_CHAR: dict[int, str] = {i + 1: ch for i, ch in enumerate(ALLOWED_CHARS)}
NUM_CTC_CLASSES: int = len(ALLOWED_CHARS) + 1  # 14

# Valid numeric syntax: optional leading '-', digits (optionally comma-grouped), optional single decimal part
_NUMERIC_PATTERN = re.compile(r"^-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def sanitize_numeric_text(text: str) -> str:
    """Keep only characters strictly in `0123456789.,-`."""
    return "".join(ch for ch in text.strip() if ch in ALLOWED_CHAR_SET)


def is_valid_numeric_text(text: str) -> bool:
    """Return True iff text is non-empty and contains only `0123456789.,-`."""
    return bool(text) and all(ch in ALLOWED_CHAR_SET for ch in text)


def parse_numeric_value(text: str) -> int | float | None:
    """Parse a recognized numeric string into int/float if syntactically valid.

    Returns None for malformed strings such as '12..3', '--4', or '-' so the UI
    and Excel sheet can flag them for review.
    """
    cleaned = text.strip()
    if not cleaned or not _NUMERIC_PATTERN.match(cleaned):
        return None
    normalized = cleaned.replace(",", "")
    try:
        if "." in normalized:
            return float(normalized)
        return int(normalized)
    except ValueError:
        return None


def decode_crnn_ctc(logits: np.ndarray) -> tuple[str, float, list[float]]:
    """Greedy CTC decoding from raw logits of shape (T, 14).

    Overall confidence is the minimum per-character confidence so even a single
    ambiguous digit triggers the `< 0.95` Active Learning review flag.
    """
    if logits.ndim != 2 or logits.shape[1] != NUM_CTC_CLASSES:
        raise ValueError(f"Expected CRNN logits shape (T, {NUM_CTC_CLASSES}), got {logits.shape}")

    probs = softmax(logits.astype(np.float32), axis=-1)
    pred_indices = np.argmax(probs, axis=1)
    pred_scores = np.max(probs, axis=1)

    chars: list[str] = []
    char_confs: list[float] = []
    prev_idx = CTC_BLANK_IDX
    run_scores: list[float] = []

    def _flush(idx: int, scores: list[float]) -> None:
        if idx != CTC_BLANK_IDX and scores:
            chars.append(IDX_TO_CHAR[idx])
            char_confs.append(float(max(scores)))

    for idx, score in zip(pred_indices.tolist(), pred_scores.tolist()):
        if idx == prev_idx:
            if idx != CTC_BLANK_IDX:
                run_scores.append(score)
        else:
            _flush(prev_idx, run_scores)
            prev_idx = idx
            run_scores = [score] if idx != CTC_BLANK_IDX else []
    _flush(prev_idx, run_scores)

    text = "".join(chars)
    if not char_confs:
        return "", 0.0, []
    return text, float(min(char_confs)), char_confs


def decode_parseq(
    logits: np.ndarray,
    charset_str: str,
    eos_idx: int = 0,
) -> tuple[str, float, list[float]]:
    """Decode PARSeq logits (T, V) with runtime dictionary enforcement for `0123456789.,-`."""
    if logits.ndim != 2:
        raise ValueError(f"Expected PARSeq logits shape (T, V), got {logits.shape}")

    vocab_size = logits.shape[1]
    masked = np.full_like(logits, fill_value=-1e9, dtype=np.float32)

    if 0 <= eos_idx < vocab_size:
        masked[:, eos_idx] = logits[:, eos_idx]

    idx_to_char: dict[int, str] = {}
    for i, ch in enumerate(charset_str):
        token_idx = i + 1 if i + 1 != eos_idx else i
        if ch in ALLOWED_CHAR_SET and token_idx < vocab_size:
            masked[:, token_idx] = logits[:, token_idx]
            idx_to_char[token_idx] = ch

    probs = softmax(masked, axis=-1)
    pred_ids = np.argmax(probs, axis=-1).tolist()
    pred_scores = np.max(probs, axis=-1).tolist()

    chars: list[str] = []
    char_confs: list[float] = []
    for idx, score in zip(pred_ids, pred_scores):
        if idx == eos_idx:
            break
        ch = idx_to_char.get(idx)
        if ch:
            chars.append(ch)
            char_confs.append(float(score))

    text = "".join(chars)
    if not char_confs:
        return "", 0.0, []
    return text, float(min(char_confs)), char_confs
