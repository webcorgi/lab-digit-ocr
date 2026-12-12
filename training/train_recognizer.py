"""Stage 1B: Train Ultra-Lightweight DigitCRNN Recognizer and export to ONNX.

Output dictionary is strictly fixed to 14 classes:
    0 = CTC blank, 1..13 = "0123456789.,-"

Supports Active Learning re-training:
    Pass `--active-learning-dir data/active_learning` to merge human-corrected
    low-confidence samples (100~200+ samples) with oversampling (`--al-weight 3`).

Usage:
    python train_recognizer.py \
        --data-dir data/synthetic/recognizer \
        --epochs 25 \
        --export-dir ../backend/models
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from charset import (
    ALLOWED_CHARS,
    CTC_BLANK_IDX,
    NUM_CTC_CLASSES,
    decode_ctc_greedy,
    encode_ctc_label,
    sanitize_numeric_label,
)
from models.digit_crnn import DigitCRNN


def preprocess_image_pil(img: Image.Image, width: int = 128, height: int = 32) -> np.ndarray:
    """Convert PIL image to normalized float32 tensor of shape (1, H, W) in [-1, 1]."""
    gray = img.convert("L")
    # Aspect-ratio preserving pad to avoid distorting thin digits like '1' or '.'
    orig_w, orig_h = gray.size
    scale = min(width / max(orig_w, 1), height / max(orig_h, 1))
    new_w = max(1, min(width, int(round(orig_w * scale))))
    new_h = max(1, min(height, int(round(orig_h * scale))))
    resized = gray.resize((new_w, new_h), Image.Resampling.BILINEAR)

    bg_median = int(np.median(np.asarray(resized)))
    canvas = Image.new("L", (width, height), color=bg_median)
    offset_y = (height - new_h) // 2
    canvas.paste(resized, (0, offset_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[None, :, :]


class NumericCellDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, str]],
        width: int = 128,
        height: int = 32,
        augment: bool = False,
    ) -> None:
        self.samples = samples
        self.width = width
        self.height = height
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            angle = random.uniform(-3.0, 3.0)
            bg = int(np.median(np.asarray(img)))
            img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=bg)
        if random.random() < 0.4:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.35))
        if random.random() < 0.4:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.2:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.7)))
        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as im:
            gray = im.convert("L")
            if self.augment:
                gray = self._augment(gray)
            tensor = torch.from_numpy(preprocess_image_pil(gray, self.width, self.height))
        encoded = torch.tensor(encode_ctc_label(label), dtype=torch.long)
        return tensor, encoded, label


def collate_ctc(batch: list[tuple[torch.Tensor, torch.Tensor, str]]):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.cat([b[1] for b in batch], dim=0)
    target_lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    labels = [b[2] for b in batch]
    return images, targets, target_lengths, labels


def load_csv_samples(csv_path: Path, image_dir: Path) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = sanitize_numeric_label(row["label"])
            img_path = image_dir / row["filename"]
            if cleaned and img_path.exists():
                rows.append((img_path, cleaned))
    return rows


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    exact_matches = 0
    total_samples = 0
    total_edits = 0
    total_chars = 0

    for images, _, _, labels in loader:
        images = images.to(device)
        logits = model(images)  # (B, T, C)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        for prob, gt in zip(probs, labels):
            pred, _, _ = decode_ctc_greedy(prob)
            if pred == gt:
                exact_matches += 1
            total_samples += 1
            total_edits += edit_distance(pred, gt)
            total_chars += max(1, len(gt))

    seq_acc = exact_matches / max(1, total_samples)
    cer = total_edits / max(1, total_chars)
    return seq_acc, cer


def export_onnx(
    model: nn.Module,
    export_dir: Path,
    width: int,
    height: int,
    quantize_int8: bool,
    metrics: dict,
) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "recognizer.onnx"
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 1, height, width)

    import inspect
    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        **export_kwargs,
    )

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_fp32 = export_dir / "recognizer_fp32.onnx"
        onnx_path.replace(tmp_fp32)
        quantize_dynamic(
            model_input=str(tmp_fp32),
            model_output=str(onnx_path),
            weight_type=QuantType.QUInt8,
        )
        tmp_fp32.unlink(missing_ok=True)

    meta_path = export_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["recognizer"] = {
        "filename": "recognizer.onnx",
        "architecture": "crnn_ctc",
        "allowed_chars": ALLOWED_CHARS,
        "charset": ALLOWED_CHARS,
        "blank_idx": CTC_BLANK_IDX,
        "num_classes": NUM_CTC_CLASSES,
        "input_name": "image",
        "output_name": "logits",
        "input_size": [height, width],
        "input_channels": 1,
        "quantized_int8": quantize_int8,
        "confidence_threshold": 0.95,
        "metrics": metrics,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DigitCRNN and export CPU-ready ONNX.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dir containing images/, train.csv, val.csv")
    parser.add_argument("--active-learning-dir", type=Path, default=None, help="Optional Active Learning dir")
    parser.add_argument("--al-weight", type=int, default=3, help="Oversampling factor for Active Learning samples")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--resume", type=Path, default=None, help="Optional .pt checkpoint to fine-tune from")
    parser.add_argument("--quantize-int8", action="store_true", help="Apply dynamic INT8 quantization to ONNX")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recognizer"))
    parser.add_argument("--export-dir", type=Path, default=Path("../backend/models"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train Recognizer] Device: {device}, Allowed charset: {ALLOWED_CHARS!r} ({NUM_CTC_CLASSES} classes)")

    train_samples = load_csv_samples(args.data_dir / "train.csv", args.data_dir / "images")
    val_samples = load_csv_samples(args.data_dir / "val.csv", args.data_dir / "images")

    if args.active_learning_dir and (args.active_learning_dir / "labels.csv").exists():
        al_samples = load_csv_samples(
            args.active_learning_dir / "labels.csv",
            args.active_learning_dir / "images",
        )
        if al_samples:
            print(f"[Active Learning] Merging {len(al_samples)} corrected samples (weight x{args.al_weight})")
            train_samples.extend(al_samples * max(1, args.al_weight))

    if not train_samples or not val_samples:
        raise RuntimeError(f"No valid training/validation samples found in {args.data_dir}")

    train_ds = NumericCellDataset(train_samples, args.width, args.height, augment=True)
    val_ds = NumericCellDataset(val_samples, args.width, args.height, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_ctc)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_ctc)

    model = DigitCRNN(num_classes=NUM_CTC_CLASSES).to(device)
    if args.resume and args.resume.exists():
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
        print(f"[Resume] Loaded checkpoint: {args.resume}")

    criterion = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    best_cer = 1.0
    best_ckpt = args.checkpoint_dir / "best_digit_crnn.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets, target_lengths, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad()
            logits = model(images)  # (B, T, C)
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # (T, B, C)
            input_lengths = torch.full(
                size=(images.size(0),),
                fill_value=logits.size(1),
                dtype=torch.long,
                device=device,
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.item())

        scheduler.step()
        val_acc, val_cer = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_seq_acc={val_acc:.4f} | val_cer={val_cer:.4f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            best_cer = val_cer
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=True))
    onnx_path = export_onnx(
        model=model,
        export_dir=args.export_dir,
        width=args.width,
        height=args.height,
        quantize_int8=args.quantize_int8,
        metrics={"val_seq_acc": round(best_acc, 4), "val_cer": round(best_cer, 4)},
    )
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Exported DigitCRNN ONNX -> {onnx_path} ({size_mb:.2f} MB) | best_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
