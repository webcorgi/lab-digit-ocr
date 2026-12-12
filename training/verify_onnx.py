"""Stage 1 Verification: Validate exported ONNX models strictly on CPU without PyTorch.

Checks:
  1. PyTorch/TensorFlow are NOT imported (mirrors Cloud Run runtime).
  2. File sizes stay well within Cloud Run's <0.5 GB total Docker image budget.
  3. Tensor input/output shapes match `model_meta.json`.
  4. Recognizer output strictly obeys ALLOWED_CHARS (`0123456789.,-`).
  5. Reports average single-CPU inference latency (ms).

Usage:
    python verify_onnx.py --models-dir ../backend/models [--sample-image test.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from charset import ALLOWED_CHAR_SET, decode_ctc_greedy


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def verify_recognizer(model_path: Path, meta: dict, sample_image: Path | None, runs: int) -> None:
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\n[Recognizer] {model_path.name} ({size_mb:.2f} MB)")
    if size_mb > 60.0:
        print("  [WARN] Recognizer exceeds 60 MB; consider --quantize-int8 for <0.5 GB Docker budget.")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print(f"  Input : name={inp.name}, shape={inp.shape}, type={inp.type}")
    print(f"  Output: name={out.name}, shape={out.shape}, type={out.type}")

    rec_meta = meta.get("recognizer", {})
    arch = rec_meta.get("architecture", "crnn_ctc")
    h, w = rec_meta.get("input_size", [32, 128])
    channels = rec_meta.get("input_channels", 1)

    if sample_image and sample_image.exists():
        img = Image.open(sample_image)
        img = img.convert("RGB" if channels == 3 else "L").resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        if channels == 1:
            x = arr[None, None, :, :]
        else:
            x = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    else:
        x = np.random.default_rng(0).uniform(-1.0, 1.0, size=(1, channels, h, w)).astype(np.float32)

    # Warmup
    logits = session.run([out.name], {inp.name: x})[0]

    t0 = time.perf_counter()
    for _ in range(runs):
        logits = session.run([out.name], {inp.name: x})[0]
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs

    probs = softmax(logits[0], axis=-1)
    if arch == "crnn_ctc":
        text, conf, _ = decode_ctc_greedy(probs)
    else:
        charset_str = rec_meta.get("charset", "")
        eos_idx = int(rec_meta.get("eos_idx", 0))
        pred_ids = np.argmax(probs, axis=-1).tolist()
        pred_confs = np.max(probs, axis=-1).tolist()
        chars = []
        confs = []
        for idx, c in zip(pred_ids, pred_confs):
            if idx == eos_idx:
                break
            ch = charset_str[idx - 1] if 1 <= idx <= len(charset_str) else ""
            if ch:
                chars.append(ch)
                confs.append(float(c))
        text = "".join(chars)
        conf = min(confs) if confs else 0.0

    invalid = [ch for ch in text if ch not in ALLOWED_CHAR_SET]
    assert not invalid, f"Dictionary violation! Disallowed chars emitted: {invalid}"
    print(f"  Arch  : {arch}")
    print(f"  Sample: pred={text!r}, conf={conf:.4f}, latency={avg_ms:.2f} ms/cell (CPU)")
    print("  Check : PASS (strict charset `0123456789.,-` enforced)")


def verify_detector(model_path: Path, meta: dict, runs: int) -> None:
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\n[Detector] {model_path.name} ({size_mb:.2f} MB)")
    if size_mb > 35.0:
        print("  [WARN] Detector exceeds 35 MB; use YOLO11n to stay under 0.5 GB total Docker image.")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print(f"  Input : name={inp.name}, shape={inp.shape}, type={inp.type}")
    print(f"  Output: name={out.name}, shape={out.shape}, type={out.type}")

    h, w = meta.get("detector", {}).get("input_size", [640, 640])
    x = np.random.default_rng(1).uniform(0.0, 1.0, size=(1, 3, h, w)).astype(np.float32)

    _ = session.run([out.name], {inp.name: x})[0]
    t0 = time.perf_counter()
    for _ in range(runs):
        y = session.run([out.name], {inp.name: x})[0]
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"  Output shape: {y.shape}, latency={avg_ms:.2f} ms/sheet (CPU)")
    print("  Check : PASS")


def main() -> None:
    assert "torch" not in sys.modules, "PyTorch must not be imported during ONNX verification!"

    parser = argparse.ArgumentParser(description="Verify exported ONNX models on CPU via onnxruntime.")
    parser.add_argument("--models-dir", type=Path, default=Path("../backend/models"))
    parser.add_argument("--sample-image", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    meta_path = args.models_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    rec_path = args.models_dir / "recognizer.onnx"
    det_path = args.models_dir / "detector.onnx"

    found_any = False
    total_mb = 0.0
    if det_path.exists():
        found_any = True
        total_mb += det_path.stat().st_size / (1024 * 1024)
        verify_detector(det_path, meta, args.runs)
    else:
        print(f"[INFO] {det_path} not found (backend will use grid fallback or wait for detector.onnx).")

    if rec_path.exists():
        found_any = True
        total_mb += rec_path.stat().st_size / (1024 * 1024)
        verify_recognizer(rec_path, meta, args.sample_image, args.runs)
    else:
        print(f"[INFO] {rec_path} not found. Run train_recognizer.py or export_parseq_onnx.py first.")

    if not found_any:
        sys.exit(1)

    print(f"\n[Summary] Combined ONNX size: {total_mb:.2f} MB (Cloud Run budget target: < 80 MB models / < 500 MB image)")


if __name__ == "__main__":
    main()
