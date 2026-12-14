"""Train & Export Lab-Specialized DigitCRNN (`0123456789.,-`) for High-Precision Consensus & Ensemble.

Architecture:
    DigitCRNN (0.75M params, ~3.0 MB FP32 ONNX) — completely independent inductive bias
    (Depthwise-Separable CNN + 2-layer BiGRU + CTC) from ViT/Transformer PARSeq-Tiny.
    Ideal both for high-purity 2-architecture Active Learning bootstrapping AND optional
    sub-1s CPU tie-breaking ensemble alongside PARSeq-Tiny.
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import random
import tarfile
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from charset import (
    ALLOWED_CHARS,
    CTC_BLANK_IDX,
    NUM_CTC_CLASSES,
    decode_ctc_greedy,
    encode_ctc_label,
    sanitize_numeric_label,
)
from finetune_parseq import _augment_crop, _make_synthetic_printed_sample
from models.digit_crnn import DigitCRNN


def pil_to_crnn_tensor(img: Image.Image, target_h: int = 32, target_w: int = 128) -> torch.Tensor:
    """Aspect-preserving grayscale resize to height=32, centered on paper-white canvas (1, 32, 128)."""
    gray = img.convert("L")
    w, h = gray.size
    if h <= 0 or w <= 0:
        return torch.ones((1, target_h, target_w), dtype=torch.float32)
    scale = target_h / float(h)
    new_w = max(4, min(target_w, int(round(w * scale))))
    resized = gray.resize((new_w, target_h), Image.Resampling.BICUBIC)
    bg = int(np.percentile(np.asarray(resized, dtype=np.float32), 90))
    canvas = Image.new("L", (target_w, target_h), color=max(200, min(255, bg)))
    ox = (target_w - new_w) // 2
    canvas.paste(resized, (ox, 0))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr[None, :, :])


class LabCRNNDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        crops_wh_dir: Path | None = None,
        crops_raw_dir: Path | None = None,
        wh_bytes: dict[str, bytes] | None = None,
        raw_bytes: dict[str, bytes] | None = None,
        augment: bool = True,
        synth_ratio: float = 0.08,
    ) -> None:
        self.samples = samples
        self.crops_wh_dir = crops_wh_dir
        self.crops_raw_dir = crops_raw_dir
        self.wh_bytes = wh_bytes
        self.raw_bytes = raw_bytes
        self.augment = augment
        self.synth_ratio = synth_ratio if augment else 0.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        if self.synth_ratio > 0.0 and random.random() < self.synth_ratio:
            im, label = _make_synthetic_printed_sample()
            im = _augment_crop(im)
            return pil_to_crnn_tensor(im), label

        rec = self.samples[idx]
        cid = rec["id"]
        label = rec["label"]
        use_raw = self.augment and random.random() < 0.45
        if self.wh_bytes is not None:
            buf = (self.raw_bytes.get(cid) if (use_raw and self.raw_bytes) else None) or self.wh_bytes[cid]
            with Image.open(io.BytesIO(buf)) as im:
                rgb = im.convert("RGB")
        else:
            assert self.crops_wh_dir is not None
            p = ((self.crops_raw_dir or self.crops_wh_dir) if use_raw else self.crops_wh_dir) / f"{cid}.png"
            if not p.exists():
                p = self.crops_wh_dir / f"{cid}.png"
            with Image.open(p) as im:
                rgb = im.convert("RGB")
        if self.augment:
            rgb = _augment_crop(rgb)
        return pil_to_crnn_tensor(rgb), label


def collate_crnn(batch: list[tuple[torch.Tensor, str]]):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[1] for b in batch]
    targets_list = [encode_ctc_label(lbl) for lbl in labels]
    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets = torch.tensor([idx for t in targets_list for idx in t], dtype=torch.long)
    return imgs, targets, target_lengths, labels


@torch.no_grad()
def evaluate_crnn(model: nn.Module, val_loader: DataLoader) -> tuple[float, float, list[tuple[str, str]]]:
    model.eval()
    exact_ok = 0
    total = 0
    char_ok = 0
    char_tot = 0
    errors: list[tuple[str, str]] = []
    for imgs, _, _, labels in val_loader:
        logits = model(imgs)  # (B, 32, 14)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        for p, gt in zip(probs, labels):
            pred, _, _ = decode_ctc_greedy(p)
            if "," in pred and "." not in pred:
                ps = pred.split(",")
                if len(ps) == 2 and ps[0].lstrip("-").isdigit() and ps[1].isdigit() and len(ps[1]) in (1, 2):
                    pred = f"{ps[0]}.{ps[1]}"
            total += 1
            if pred == gt:
                exact_ok += 1
            else:
                errors.append((gt, pred))
            m_len = max(len(gt), len(pred))
            char_tot += m_len
            char_ok += sum(1 for a, b in zip(gt, pred) if a == b)
    return (100.0 * exact_ok / max(1, total)), (100.0 * char_ok / max(1, char_tot)), errors


def export_crnn_onnx(model: nn.Module, out_path: Path) -> None:
    import inspect

    model.eval()
    dummy = torch.randn(1, 1, 32, 128, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(out_path), **export_kwargs)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[CRNN Export] Saved {out_path} ({mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lab-specialized DigitCRNN on verified handwriting crops.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--crops-tar", type=Path, default=None)
    parser.add_argument("--crops-wh-dir", type=Path, default=None)
    parser.add_argument("--crops-raw-dir", type=Path, default=None)
    parser.add_argument("--out-ckpt", type=Path, required=True)
    parser.add_argument("--export-onnx", type=Path, default=None)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--hard-weight", type=int, default=2)
    parser.add_argument("--synth-ratio", type=float, default=0.08)
    parser.add_argument("--include-val-in-train", action="store_true")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for r in raw_rows:
        lbl = sanitize_numeric_label(str(r.get("label", "")))
        if not lbl or len(lbl) > 10:
            continue
        r["label"] = lbl
        if r.get("split") == "val":
            val_rows.append(r)
            if args.include_val_in_train:
                reps = args.hard_weight if r.get("is_hard") else 1
                train_rows.extend([r] * reps)
        else:
            reps = args.hard_weight if r.get("is_hard") else 1
            train_rows.extend([r] * reps)

    wh_bytes: dict[str, bytes] | None = None
    raw_bytes: dict[str, bytes] | None = None
    if args.crops_tar is not None:
        needed = {r["id"] for r in train_rows} | {r["id"] for r in val_rows}
        wh_bytes, raw_bytes = {}, {}
        t_ld = time.perf_counter()
        raw_tar = args.crops_tar.read_bytes()
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                cid = Path(m.name).stem
                if cid not in needed:
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                if m.name.startswith("crops/"):
                    wh_bytes[cid] = fobj.read()
                elif m.name.startswith("crops_raw/"):
                    raw_bytes[cid] = fobj.read()
        train_rows = [r for r in train_rows if r["id"] in wh_bytes]
        val_rows = [r for r in val_rows if r["id"] in wh_bytes]
        print(f"[CRNN] Loaded {len(wh_bytes)} wh + {len(raw_bytes)} raw in {time.perf_counter()-t_ld:.1f}s | train={len(train_rows)} val={len(val_rows)}")
    else:
        assert args.crops_wh_dir is not None
        train_rows = [r for r in train_rows if (args.crops_wh_dir / f"{r['id']}.png").exists()]
        val_rows = [r for r in val_rows if (args.crops_wh_dir / f"{r['id']}.png").exists()]
        print(f"[CRNN] Using fast local dir {args.crops_wh_dir} | train={len(train_rows)} val={len(val_rows)}")

    train_ds = LabCRNNDataset(train_rows, args.crops_wh_dir, args.crops_raw_dir, wh_bytes, raw_bytes, augment=True, synth_ratio=args.synth_ratio)
    val_ds = LabCRNNDataset(val_rows, args.crops_wh_dir, args.crops_raw_dir, wh_bytes, raw_bytes, augment=False, synth_ratio=0.0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_crnn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_crnn, num_workers=0)

    model = DigitCRNN(num_classes=NUM_CTC_CLASSES, rnn_hidden=128, dropout=0.15)
    if args.init_ckpt and args.init_ckpt.exists():
        sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=True)
        print(f"[CRNN] Warm-started from {args.init_ckpt}")

    ctc_loss = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(10, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    best_acc = -1.0
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        loss_sum = 0.0
        nb = 0
        for imgs, targets, target_lengths, _ in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(imgs)  # (B, 32, 14)
            log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T, B, C)
            input_lengths = torch.full((imgs.shape[0],), log_probs.shape[0], dtype=torch.long)
            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            nb += 1

        if ep == 1 or ep % 3 == 0 or ep == args.epochs:
            val_acc, val_cacc, val_errs = evaluate_crnn(model, val_loader)
            print(f"[CRNN Ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,nb):.4f} | Val Exact={val_acc:.2f}% | Char={val_cacc:.2f}% | errs={len(val_errs)} ({time.perf_counter()-t_ep:.1f}s)")
            if val_acc >= best_acc or args.include_val_in_train:
                best_acc = max(best_acc, val_acc)
                torch.save({"state_dict": model.state_dict(), "val_acc": val_acc, "epoch": ep}, args.out_ckpt)
        else:
            print(f"[CRNN Ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,nb):.4f} ({time.perf_counter()-t_ep:.1f}s)")

    if args.export_onnx is not None:
        sd = torch.load(args.out_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd["state_dict"])
        export_crnn_onnx(model, args.export_onnx)
    print(f"[CRNN DONE] Best Val Exact Match: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
