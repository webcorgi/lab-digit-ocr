"""Stage 1A: Train YOLO11n Lab Table Numeric Cell Detector and export to ONNX.

Usage:
    python train_detector.py \
        --data data/synthetic/detector/dataset.yaml \
        --epochs 40 \
        --imgsz 640 \
        --export-dir ../backend/models

Output:
    <export-dir>/detector.onnx   (~10 MB, CPU-ready ONNX opset 17)
    Updates <export-dir>/model_meta.json with detector metadata.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from ultralytics import YOLO


def update_model_meta(export_dir: Path, imgsz: int, conf_threshold: float) -> None:
    meta_path = export_dir / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {}

    meta["detector"] = {
        "filename": "detector.onnx",
        "architecture": "yolo11n",
        "input_size": [imgsz, imgsz],
        "classes": ["number_cell"],
        "conf_threshold": conf_threshold,
        "iou_threshold": 0.45,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11n number-cell detector and export ONNX.")
    parser.add_argument("--data", type=Path, required=True, help="Path to YOLO dataset.yaml")
    parser.add_argument("--base-weights", type=str, default="yolo11n.pt", help="Pretrained YOLO11n checkpoint")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="", help="'' for auto, '0' for GPU, 'cpu' for CPU")
    parser.add_argument("--project", type=Path, default=Path("runs/detector"))
    parser.add_argument("--name", type=str, default="lab_cells_yolo11n")
    parser.add_argument("--conf-threshold", type=float, default=0.35)
    parser.add_argument("--export-dir", type=Path, default=Path("../backend/models"))
    args = parser.parse_args()

    model = YOLO(args.base_weights)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project=str(args.project),
        name=args.name,
        single_cls=True,
        exist_ok=True,
        hsv_h=0.0,
        hsv_s=0.1,
        hsv_v=0.25,
        degrees=3.0,
        translate=0.05,
        scale=0.15,
        fliplr=0.0,  # Never flip digits horizontally!
        flipud=0.0,  # Never flip digits vertically!
        mosaic=0.0,  # Keep table structure intact
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights at {best_pt}")

    best_model = YOLO(str(best_pt))
    onnx_exported = Path(
        best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            simplify=True,
            dynamic=False,
        )
    )

    args.export_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = args.export_dir / "detector.onnx"
    shutil.copy2(onnx_exported, target_onnx)

    size_mb = target_onnx.stat().st_size / (1024 * 1024)
    update_model_meta(args.export_dir, args.imgsz, args.conf_threshold)

    print(f"[OK] Exported YOLO11n detector ONNX -> {target_onnx} ({size_mb:.2f} MB)")
    if size_mb > 30.0:
        print("[WARN] detector.onnx exceeds 30 MB; verify Cloud Run <0.5 GB total image budget.")


if __name__ == "__main__":
    main()
