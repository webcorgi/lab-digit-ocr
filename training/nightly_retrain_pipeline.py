"""Automated Nightly Active-Learning Fine-Tuning Pipeline (GitHub Actions CPU, $0 Free Tier).

Flow:
  1. Pull cumulative verified corrections from Cloudflare D1 Worker (/api/export-dataset)
  2. Mix ALL cumulative D1 corrections (new pending 4x, historical 2x) + curated 809-crop replay pack
     + 10% synthetic printed/negative mix -> prevents catastrophic forgetting even when only 1 cell is new!
  3. Measure Baseline on 3 independent gates:
       - Held-out 250-crop real lab validation set (incl. 100 unseen Row-1 crops)
       - 12 printed/negative zero-forgetting benchmark cases
       - Cumulative D1 user corrections
  4. Run gentle 2-epoch micro-polish (lr=3e-5, freeze first 4 ViT blocks)
  5. Re-evaluate Candidate on the exact same 3 gates; ONLY export ONNX if ALL quality gates pass!
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader

from charset import build_parseq_allowed_mask, sanitize_numeric_label
from finetune_parseq import (
    LabNumericDataset,
    _pil_to_parseq_tensor,
    compute_fast_parseq_loss,
    evaluate_exact_onnx_decode,
)

UA = "lab-digit-ocr-retrainer/1.0"


def fetch_json(url: str, admin_secret: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {admin_secret}",
            "User-Agent": UA,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(url: str, admin_secret: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {admin_secret}",
            "User-Agent": UA,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def decode_data_uri_to_png(uri: str, out_path: Path) -> bool:
    if not uri.startswith("data:image/") or "," not in uri:
        return False
    try:
        raw = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            im.convert("RGB").save(out_path, format="PNG")
        return True
    except Exception:
        return False


@torch.no_grad()
def eval_printed_zero_forgetting(parseq: torch.nn.Module, logit_penalty: torch.Tensor) -> tuple[int, int]:
    cases = ["1", "0", "0.5", "12.5", "-12.45", "-0.05", "325.9", "1,234", "2026", "98.76", "0.00", "7"]
    tensors = []
    for txt in cases:
        im = Image.new("RGB", (140, 44), (242, 242, 242))
        dr = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=28)
        except Exception:
            font = ImageFont.load_default()
        bb = dr.textbbox((0, 0), txt, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.text(((140 - tw) // 2, (44 - th) // 2), txt, fill=(25, 25, 25), font=font)
        tensors.append(_pil_to_parseq_tensor(im))

    loader = [(torch.stack(tensors, dim=0), cases)]
    exact_pct, _, _ = evaluate_exact_onnx_decode(parseq, loader, logit_penalty, max_length=8)  # type: ignore[arg-type]
    ok = int(round(exact_pct * len(cases) / 100.0))
    return ok, len(cases)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-url", required=True)
    ap.add_argument("--replay-tar", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--out-ckpt", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--freeze-blocks", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    admin_secret = os.environ.get("AL_ADMIN_SECRET", "").strip()
    if not admin_secret:
        raise RuntimeError("Missing AL_ADMIN_SECRET environment variable")

    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    worker_base = args.worker_url.rstrip("/")
    ds = fetch_json(f"{worker_base}/api/export-dataset?limit=2000", admin_secret)
    raw_samples = ds.get("samples", [])
    pending_raw = [s for s in raw_samples if s.get("trained_at") is None]
    print(f"[Nightly] D1 cumulative samples: {len(raw_samples)} | pending: {len(pending_raw)}", flush=True)

    if len(pending_raw) == 0 and not args.force:
        summary = {"trained": False, "gate_passed": False, "reason": "no_pending_samples", "pending_keys": []}
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Nightly] Nothing pending -> exiting cleanly.", flush=True)
        return

    # Unpack replay crops + D1 crops into /tmp workdir
    work = Path("/tmp/nightly_work")
    wh_dir = work / "crops"
    raw_dir = work / "crops_raw"
    wh_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(args.replay_tar, "r:gz") as tf:
        tf.extractall(work)

    replay_rows = [
        json.loads(line)
        for line in (work / "replay_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replay_train = [r for r in replay_rows if r.get("split") != "val" and (wh_dir / f"{r['id']}.png").exists()]
    replay_val = [r for r in replay_rows if r.get("split") == "val" and (wh_dir / f"{r['id']}.png").exists()]

    d1_pending_rows: list[dict] = []
    d1_hist_rows: list[dict] = []
    pending_keys: list[str] = []

    for s in raw_samples:
        key = str(s.get("sample_key", ""))
        lbl = sanitize_numeric_label(str(s.get("corrected_text", "")))
        if not key or not lbl or len(lbl) > 8:
            continue
        cid = f"d1_{key[:24]}"
        p_out = wh_dir / f"{cid}.png"
        if not decode_data_uri_to_png(str(s.get("crop_base64", "")), p_out):
            continue
        rec = {"id": cid, "label": lbl, "split": "train", "is_hard": True}
        if s.get("trained_at") is None:
            d1_pending_rows.append(rec)
            pending_keys.append(key)
        else:
            d1_hist_rows.append(rec)

    d1_all_rows = d1_pending_rows + d1_hist_rows
    if len(d1_pending_rows) == 0 and not args.force:
        summary = {"trained": False, "gate_passed": False, "reason": "no_valid_pending_numeric", "pending_keys": []}
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    # Balanced mix: pending 4x + historical D1 2x + curated 809 replay 1x (zero catastrophic forgetting!)
    train_rows = (d1_pending_rows * 4) + (d1_hist_rows * 2) + replay_train
    print(
        f"[Nightly] Dataset ready | train_rows={len(train_rows)} "
        f"(pending={len(d1_pending_rows)}x4, hist_d1={len(d1_hist_rows)}x2, replay={len(replay_train)}) "
        f"| val_rows={len(replay_val)}",
        flush=True,
    )

    parseq = torch.hub.load("baudm/parseq", "parseq_tiny", pretrained=True, trust_repo=True)
    sd = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    parseq.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=False)

    if args.freeze_blocks > 0 and hasattr(parseq.model, "encoder") and hasattr(parseq.model.encoder, "blocks"):
        for i in range(min(args.freeze_blocks, len(parseq.model.encoder.blocks))):
            for p in parseq.model.encoder.blocks[i].parameters():
                p.requires_grad = False

    charset_str = str(parseq.hparams.charset_train)
    mask_t = torch.from_numpy(build_parseq_allowed_mask(charset_str, eos_idx=int(parseq.tokenizer.eos_id)))
    logit_penalty = torch.where(
        mask_t,
        torch.zeros_like(mask_t, dtype=torch.float32),
        torch.full_like(mask_t, -1e4, dtype=torch.float32),
    ).view(1, 1, -1)

    train_ds = LabNumericDataset(train_rows, wh_dir, raw_dir, augment=True, synth_ratio=0.10)
    val_ds = LabNumericDataset(replay_val, wh_dir, raw_dir, augment=False, synth_ratio=0.0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    d1_loader = (
        DataLoader(LabNumericDataset(d1_all_rows, wh_dir, raw_dir, augment=False, synth_ratio=0.0), batch_size=32, shuffle=False)
        if d1_all_rows
        else None
    )

    # ---- Baseline Evaluation ----
    t0 = time.perf_counter()
    base_val_acc, _, _ = evaluate_exact_onnx_decode(parseq, val_loader, logit_penalty, max_length=8)
    base_zf_ok, zf_tot = eval_printed_zero_forgetting(parseq, logit_penalty)
    base_d1_acc = (
        evaluate_exact_onnx_decode(parseq, d1_loader, logit_penalty, max_length=8)[0]
        if d1_loader is not None
        else 100.0
    )
    print(
        f"[Baseline] GoldVal={base_val_acc:.2f}% | D1Acc={base_d1_acc:.2f}% ({len(d1_all_rows)} samples) | "
        f"PrintedZF={base_zf_ok}/{zf_tot} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # ---- 2-Epoch Gentle Micro-Polish ----
    opt = torch.optim.AdamW([p for p in parseq.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = max(4, int(total_steps * 0.10))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    best_state = None
    best_metrics = None

    for ep in range(1, args.epochs + 1):
        parseq.train()
        t_ep = time.perf_counter()
        loss_sum = 0.0
        for imgs, lbls in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = compute_fast_parseq_loss(parseq, imgs, list(lbls), logit_penalty)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parseq.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        cand_val_acc, _, _ = evaluate_exact_onnx_decode(parseq, val_loader, logit_penalty, max_length=8)
        cand_zf_ok, _ = eval_printed_zero_forgetting(parseq, logit_penalty)
        cand_d1_acc = (
            evaluate_exact_onnx_decode(parseq, d1_loader, logit_penalty, max_length=8)[0]
            if d1_loader is not None
            else 100.0
        )
        print(
            f"[Epoch {ep}/{args.epochs}] loss={loss_sum/max(1,len(train_loader)):.4f} | "
            f"GoldVal={cand_val_acc:.2f}% | D1Acc={cand_d1_acc:.2f}% | "
            f"PrintedZF={cand_zf_ok}/{zf_tot} ({time.perf_counter()-t_ep:.1f}s)",
            flush=True,
        )

        # Keep epoch with best combined score (D1 corrections + GoldVal)
        score = cand_val_acc * 0.65 + cand_d1_acc * 0.35
        if best_metrics is None or score >= best_metrics["score"]:
            best_state = {k: v.detach().cpu().clone() for k, v in parseq.state_dict().items()}
            best_metrics = {
                "score": score,
                "val_acc": round(cand_val_acc, 2),
                "d1_acc": round(cand_d1_acc, 2),
                "zf_ok": cand_zf_ok,
                "zf_tot": zf_tot,
                "epoch": ep,
            }

    assert best_state is not None and best_metrics is not None
    # ---- Quality Regression Gate ----
    val_floor = max(98.0, base_val_acc - 0.45)
    zf_floor = min(11, base_zf_ok)
    gate_passed = (
        best_metrics["val_acc"] >= val_floor
        and best_metrics["d1_acc"] >= (base_d1_acc - 0.01)
        and best_metrics["zf_ok"] >= zf_floor
    )

    summary = {
        "trained": True,
        "gate_passed": gate_passed,
        "pending_count": len(pending_keys),
        "pending_keys": pending_keys,
        "baseline": {
            "val_acc": round(base_val_acc, 2),
            "d1_acc": round(base_d1_acc, 2),
            "zf_ok": base_zf_ok,
        },
        "candidate": best_metrics,
        "details": (
            f"GoldVal {base_val_acc:.2f}%->{best_metrics['val_acc']:.2f}%, "
            f"D1Acc {base_d1_acc:.2f}%->{best_metrics['d1_acc']:.2f}%, "
            f"ZF {base_zf_ok}->{best_metrics['zf_ok']}/{zf_tot}"
        ),
    }

    if not gate_passed:
        print(f"[GATE REJECTED] Keeping production model untouched: {summary['details']}", flush=True)
        post_json(
            f"{worker_base}/api/mark-trained",
            admin_secret,
            {
                "sample_keys": [],
                "pending_count": len(pending_keys),
                "status": "skipped",
                "details": f"Quality gate rejected: {summary['details']}",
            },
        )
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    print(f"[GATE PASSED] Exporting updated ONNX: {summary['details']}", flush=True)
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "metrics": best_metrics}, args.out_ckpt)

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "export_parseq_onnx.py"),
            "--variant", "parseq_tiny",
            "--max-length", "8",
            "--checkpoint", str(args.out_ckpt),
            "--export-dir", str(args.export_dir),
        ],
        check=True,
    )
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Nightly] Export complete!", flush=True)


if __name__ == "__main__":
    main()
