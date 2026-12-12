"""Stage 1B (Alternative): Export Pretrained/Fine-tuned PARSeq to Numeric-Restricted ONNX.

Why this wrapper matters:
    Standard PARSeq outputs 94+ ASCII characters (A-Z, a-z, punctuation).
    This script embeds a constant logit mask INSIDE the ONNX graph so every token
    outside `<eos>` and `0123456789.,-` receives `-1e4` before softmax.
    Result: The exported `recognizer.onnx` physically cannot confuse `0` with `O`
    or `1` with `l`/`I`, and runs purely on `onnxruntime` (CPU) with zero PyTorch!

Usage (Local GPU / Google Colab):
    python export_parseq_onnx.py \
        --variant parseq_tiny \
        --export-dir ../backend/models \
        --quantize-int8
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
import torch.nn as nn

from charset import ALLOWED_CHARS, build_parseq_allowed_mask


class NumericMaskedPARSeq(nn.Module):
    """Wraps PARSeq with an embedded dictionary restriction mask for `0123456789.,-`."""

    def __init__(self, parseq_model: nn.Module, allowed_mask: torch.Tensor) -> None:
        super().__init__()
        self.model = parseq_model
        # Mask shape: (1, 1, vocab_size); disallowed tokens get -1e4 logit penalty
        penalty = torch.where(allowed_mask, torch.zeros_like(allowed_mask, dtype=torch.float32), torch.full_like(allowed_mask, -1e4, dtype=torch.float32))
        self.register_buffer("logit_penalty", penalty.view(1, 1, -1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        logits = self.model(image)  # (B, max_label_length + 1, vocab_size)
        return logits + self.logit_penalty


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dictionary-restricted PARSeq to ONNX.")
    parser.add_argument(
        "--variant",
        choices=["parseq_tiny", "parseq"],
        default="parseq_tiny",
        help="parseq_tiny (~24MB FP32 / ~7MB INT8) is strongly recommended for <0.5GB Cloud Run",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional fine-tuned PARSeq .ckpt/.pt")
    parser.add_argument("--quantize-int8", action="store_true", help="Quantize ONNX weights to INT8 (~75% smaller)")
    parser.add_argument("--export-dir", type=Path, default=Path("../backend/models"))
    args = parser.parse_args()

    print(f"[PARSeq Export] Loading {args.variant} from torch.hub (baudm/parseq)...")
    parseq = torch.hub.load("baudm/parseq", args.variant, pretrained=True)
    if args.checkpoint and args.checkpoint.exists():
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        parseq.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
        print(f"[PARSeq Export] Loaded fine-tuned weights from {args.checkpoint}")

    parseq.eval()
    charset_str = parseq.hparams.charset_test
    img_h, img_w = parseq.hparams.img_size

    mask_np = build_parseq_allowed_mask(charset_str, eos_idx=0)
    allowed_count = int(mask_np.sum()) - 1  # excluding <eos>
    print(f"[PARSeq Export] Vocab size={len(mask_np)} -> Restricted to <eos> + {allowed_count} numeric tokens ({ALLOWED_CHARS})")

    wrapped = NumericMaskedPARSeq(parseq, torch.from_numpy(mask_np)).eval()
    args.export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.export_dir / "recognizer.onnx"

    dummy = torch.randn(1, 3, img_h, img_w)
    torch.onnx.export(
        wrapped,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    if args.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_fp32 = args.export_dir / "recognizer_fp32.onnx"
        onnx_path.replace(tmp_fp32)
        quantize_dynamic(
            model_input=str(tmp_fp32),
            model_output=str(onnx_path),
            weight_type=QuantType.QUInt8,
        )
        tmp_fp32.unlink(missing_ok=True)

    meta_path = args.export_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["recognizer"] = {
        "filename": "recognizer.onnx",
        "architecture": "parseq",
        "variant": args.variant,
        "allowed_chars": ALLOWED_CHARS,
        "charset": charset_str,
        "eos_idx": 0,
        "input_name": "image",
        "output_name": "logits",
        "input_size": [img_h, img_w],
        "input_channels": 3,
        "quantized_int8": args.quantize_int8,
        "confidence_threshold": 0.95,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Exported masked PARSeq ONNX -> {onnx_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
