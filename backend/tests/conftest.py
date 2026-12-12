"""Pytest fixtures including a pure-Python valid ONNX model builder (no PyTorch/onnx required)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw
import pytest


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    parts = [
        b"".join(_field_varint(1, d) for d in arr_f32.shape),
        _field_varint(2, 1),  # TensorProto.FLOAT = 1
        _field_str(8, name),
        _field_bytes(9, arr_f32.tobytes()),
    ]
    return b"".join(parts)


def _value_info_proto(name: str, shape: list[int]) -> bytes:
    dims = b"".join(_field_bytes(1, _field_varint(1, d)) for d in shape)
    tensor_type = _field_varint(1, 1) + _field_bytes(2, dims)  # FLOAT + shape
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def write_constant_onnx_model(
    path: Path,
    input_name: str,
    input_shape: list[int],
    output_name: str,
    output_array: np.ndarray,
) -> Path:
    """Serialize a valid ONNX opset-17 Identity graph executable by onnxruntime (CPU)."""
    const_name = f"{output_name}_const"
    node = (
        _field_str(1, const_name)
        + _field_str(2, output_name)
        + _field_str(3, "identity_out")
        + _field_str(4, "Identity")
    )
    graph = (
        _field_bytes(1, node)
        + _field_str(2, "test_graph")
        + _field_bytes(5, _tensor_proto(const_name, output_array))
        + _field_bytes(11, _value_info_proto(input_name, input_shape))
        + _field_bytes(12, _value_info_proto(output_name, list(output_array.shape)))
    )
    opset = _field_varint(2, 17)  # default domain "", version 17
    model = _field_varint(1, 8) + _field_bytes(7, graph) + _field_bytes(8, opset)  # ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model)
    return path


def make_ctc_logits_for_text(text: str, timesteps: int = 32, peak_logit: float = 9.0) -> np.ndarray:
    """Create deterministic (1, T, 14) CTC logits that decode to `text` with known confidence."""
    allowed = "0123456789.,-"
    char_to_idx = {ch: i + 1 for i, ch in enumerate(allowed)}
    logits = np.full((1, timesteps, 14), fill_value=-4.0, dtype=np.float32)
    logits[:, :, 0] = peak_logit  # blank by default

    t = 1
    for ch in text:
        if t >= timesteps:
            break
        cls_idx = char_to_idx[ch]
        logits[0, t, 0] = -4.0
        logits[0, t, cls_idx] = peak_logit
        t += 2  # leave a blank step between characters to allow repeated digits like "11"
    return logits


def create_ruled_table_image(rows: int = 2, cols: int = 2) -> bytes:
    """Create a clean ruled 2x2 lab datasheet PNG with dark ink strokes inside each cell."""
    w, h = 480, 260
    img = Image.new("RGB", (w, h), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)

    mx, my = 40, 30
    cw = (w - 2 * mx) // cols
    ch = (h - 2 * my) // rows

    for r in range(rows + 1):
        y = my + r * ch
        draw.line([(mx, y), (mx + cols * cw, y)], fill=(40, 40, 40), width=3)
    for c in range(cols + 1):
        x = mx + c * cw
        draw.line([(x, my), (x, my + rows * ch)], fill=(40, 40, 40), width=3)

    for r in range(rows):
        for c in range(cols):
            cx = mx + c * cw + 35
            cy = my + r * ch + 28
            draw.rectangle([cx, cy, cx + 60, cy + 28], outline=(20, 20, 20), width=4)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def temp_onnx_models_dir(tmp_path: Path) -> Path:
    """Create valid ONNX recognizer (high conf) + YOLO11 detector in a temp model dir."""
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # High-confidence CRNN CTC recognizer emitting "-12.45" (~99.9% confidence)
    rec_logits = make_ctc_logits_for_text("-12.45", timesteps=32, peak_logit=9.0)
    write_constant_onnx_model(
        path=model_dir / "recognizer.onnx",
        input_name="image",
        input_shape=[1, 1, 32, 128],
        output_name="logits",
        output_array=rec_logits,
    )

    # YOLO11 detector returning 2 cells at row 0: (col 0) and (col 1) in 640x640 letterbox coords
    # Shape: (1, 5, 2) -> [cx, cy, w, h, conf]
    det_out = np.array(
        [
            [
                [180.0, 450.0],  # cx
                [260.0, 265.0],  # cy
                [120.0, 120.0],  # w
                [60.0, 60.0],    # h
                [0.92, 0.88],    # score
            ]
        ],
        dtype=np.float32,
    )
    write_constant_onnx_model(
        path=model_dir / "detector.onnx",
        input_name="images",
        input_shape=[1, 3, 640, 640],
        output_name="output0",
        output_array=det_out,
    )

    meta = {
        "detector": {
            "filename": "detector.onnx",
            "architecture": "yolo11n",
            "input_size": [640, 640],
            "classes": ["number_cell"],
            "conf_threshold": 0.35,
            "iou_threshold": 0.45,
        },
        "recognizer": {
            "filename": "recognizer.onnx",
            "architecture": "crnn_ctc",
            "allowed_chars": "0123456789.,-",
            "charset": "0123456789.,-",
            "blank_idx": 0,
            "num_classes": 14,
            "input_name": "image",
            "output_name": "logits",
            "input_size": [32, 128],
            "input_channels": 1,
            "confidence_threshold": 0.95,
        },
    }
    (model_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model_dir
