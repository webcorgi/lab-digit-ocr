"""Active Learning Feedback Merger (100~200 sample re-training loop).

Consumes feedback bundles exported from the Stage 2 backend or Stage 3 frontend
(JSON / JSONL containing base64 cropped cell PNGs + human-verified labels),
validates labels strictly against `0123456789.,-`, deduplicates by image hash,
and merges them into `training/data/active_learning/` ready for re-training.

Usage:
    python active_learning_merge.py \
        --input ../backend/active_learning_data/feedback.jsonl \
        --out-dir data/active_learning
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

from charset import sanitize_numeric_label, validate_numeric_label

RETRAIN_MIN_SAMPLES = 100
RETRAIN_TARGET_SAMPLES = 200


def _iter_records(input_path: Path) -> list[dict]:
    if input_path.is_dir():
        records: list[dict] = []
        for p in sorted(input_path.glob("*.json*")):
            records.extend(_iter_records(p))
        return records

    raw = input_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if input_path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict) and "samples" in parsed:
        return list(parsed["samples"])
    return [parsed]


def _decode_b64_image(data_uri_or_b64: str) -> bytes:
    if "," in data_uri_or_b64 and data_uri_or_b64.startswith("data:"):
        data_uri_or_b64 = data_uri_or_b64.split(",", 1)[1]
    return base64.b64decode(data_uri_or_b64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Active Learning error samples for re-training.")
    parser.add_argument("--input", type=Path, required=True, help="Feedback .json, .jsonl, or directory")
    parser.add_argument("--out-dir", type=Path, default=Path("data/active_learning"))
    args = parser.parse_args()

    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "labels.csv"

    existing: dict[str, str] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[row["filename"]] = row["label"]

    records = _iter_records(args.input)
    added = 0
    skipped = 0

    for rec in records:
        corrected = sanitize_numeric_label(str(rec.get("corrected_text", "")))
        crop_b64 = rec.get("crop_base64") or ""
        if not validate_numeric_label(corrected) or not crop_b64:
            skipped += 1
            continue

        img_bytes = _decode_b64_image(crop_b64)
        digest = hashlib.sha256(img_bytes).hexdigest()[:16]
        fname = f"al_{digest}.png"
        (img_dir / fname).write_bytes(img_bytes)

        if fname not in existing:
            added += 1
        existing[fname] = corrected

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for fname, label in sorted(existing.items()):
            writer.writerow([fname, label])

    total = len(existing)
    print(f"[Active Learning] Added: {added}, Skipped: {skipped}, Total accumulated: {total}")
    if total >= RETRAIN_MIN_SAMPLES:
        print(
            f"\n[READY] {total} samples accumulated (>= {RETRAIN_MIN_SAMPLES}; ideal {RETRAIN_MIN_SAMPLES}~{RETRAIN_TARGET_SAMPLES}).\n"
            "Run re-training and swap only the ONNX file:\n"
            "  python train_recognizer.py --data-dir data/synthetic/recognizer "
            f"--active-learning-dir {args.out_dir} --al-weight 3 --export-dir ../backend/models\n"
            "  python verify_onnx.py --models-dir ../backend/models\n"
            "  # Then deploy updated backend/models/recognizer.onnx via Cloud Run:\n"
            "  cd ../backend && ./deploy/cloud-run-deploy.sh <PROJECT_ID> <REGION>"
        )
    else:
        remain = RETRAIN_MIN_SAMPLES - total
        print(f"[INFO] Collect ~{remain} more corrected samples to reach the {RETRAIN_MIN_SAMPLES}~{RETRAIN_TARGET_SAMPLES} re-training batch.")


if __name__ == "__main__":
    main()
