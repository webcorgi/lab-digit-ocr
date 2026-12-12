"""Tests for strict numeric charset (`0123456789.,-`) and CTC/PARSeq decoders."""

from __future__ import annotations

import numpy as np

from app.charset import (
    ALLOWED_CHAR_SET,
    ALLOWED_CHARS,
    decode_crnn_ctc,
    decode_parseq,
    is_valid_numeric_text,
    parse_numeric_value,
    sanitize_numeric_text,
)
from tests.conftest import make_ctc_logits_for_text


def test_allowed_chars_exact():
    assert ALLOWED_CHARS == "0123456789.,-"
    assert sanitize_numeric_text(" -1,234.56 kg ") == "-1,234.56"
    assert is_valid_numeric_text("-0.05")
    assert not is_valid_numeric_text("12O4")  # letter 'O' rejected


def test_parse_numeric_value():
    assert parse_numeric_value("42") == 42
    assert parse_numeric_value("-1,234.50") == -1234.5
    assert parse_numeric_value("0.0025") == 0.0025
    assert parse_numeric_value("12..3") is None
    assert parse_numeric_value("--5") is None
    assert parse_numeric_value("") is None


def test_decode_crnn_ctc_high_and_low_confidence():
    high_logits = make_ctc_logits_for_text("1,024.5", peak_logit=10.0)[0]
    text, conf, char_confs = decode_crnn_ctc(high_logits)
    assert text == "1,024.5"
    assert conf > 0.99
    assert len(char_confs) == len("1,024.5")
    assert all(ch in ALLOWED_CHAR_SET for ch in text)

    # Low-confidence peak (should trigger < 0.95 review)
    low_logits = make_ctc_logits_for_text("-0.5", peak_logit=0.5)[0]
    low_text, low_conf, _ = decode_crnn_ctc(low_logits)
    assert low_text == "-0.5"
    assert low_conf < 0.95


def test_decode_parseq_blocks_letters_strictly():
    charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,-"
    vocab_size = len(charset) + 1  # index 0 = <eos>
    logits = np.full((6, vocab_size), -2.0, dtype=np.float32)

    # Give letter 'O' an enormous logit (+50), while digit '0' has +5 -> decoder MUST pick '0'
    idx_letter_O = charset.index("O") + 1
    idx_digit_0 = charset.index("0") + 1
    idx_dot = charset.index(".") + 1
    idx_digit_5 = charset.index("5") + 1

    logits[0, idx_letter_O] = 50.0
    logits[0, idx_digit_0] = 5.0
    logits[1, idx_dot] = 8.0
    logits[2, idx_digit_5] = 8.0
    logits[3, 0] = 9.0  # <eos>

    text, conf, _ = decode_parseq(logits, charset_str=charset, eos_idx=0)
    assert text == "0.5"
    assert all(ch in ALLOWED_CHAR_SET for ch in text)
    assert conf > 0.95
