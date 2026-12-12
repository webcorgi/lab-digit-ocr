"""Stage 1B (Alternative): Export Pretrained/Fine-tuned PARSeq to Numeric-Restricted ONNX.

Why this custom ONNX wrapper matters:
    1. Uses PARSeq's full `charset_train` (94 chars -> 95 logits) which includes ALL
       required numeric characters and punctuation (`0123456789.,-`).
    2. Injects the `-1e4` dictionary penalty INSIDE every autoregressive step AND
       iterative refinement pass so PARSeq's Transformer decoder never feeds letters
       like `O`, `l`, or `I` into subsequent decoding steps.
    3. Fixes `max_length` (default 16 chars) with static unrolling (no dynamic early
       `break`) so ONNX tracing never truncates output length prematurely.
    4. Runs purely on `onnxruntime` (CPUExecutionProvider) with zero PyTorch!

Usage (Local PC / Google Colab / Docker):
    python export_parseq_onnx.py \
        --variant parseq_tiny \
        --max-length 16 \
        --quantize-int8 \
        --export-dir ../backend/models
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path

import torch
import torch.nn as nn

from charset import ALLOWED_CHARS, build_parseq_allowed_mask


class NumericMaskedPARSeq(nn.Module):
    """ONNX-traceable PARSeq wrapper with embedded `0123456789.,-` logit masking."""

    def __init__(
        self,
        parseq_system: nn.Module,
        allowed_mask: torch.Tensor,
        max_length: int = 16,
    ) -> None:
        super().__init__()
        self.core = parseq_system.model
        self.eos_id: int = int(parseq_system.tokenizer.eos_id)
        self.bos_id: int = int(parseq_system.tokenizer.bos_id)
        self.pad_id: int = int(parseq_system.tokenizer.pad_id)
        self.max_length: int = min(max_length, int(self.core.max_label_length))

        penalty = torch.where(
            allowed_mask,
            torch.zeros_like(allowed_mask, dtype=torch.float32),
            torch.full_like(allowed_mask, -1e4, dtype=torch.float32),
        )
        self.register_buffer("logit_penalty", penalty.view(1, 1, -1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        bs = image.shape[0]
        device = image.device
        num_steps = self.max_length + 1  # +1 for <eos>

        memory = self.core.encode(image)
        pos_queries = self.core.pos_queries[:, :num_steps].expand(bs, -1, -1)
        tgt_mask = query_mask = torch.triu(
            torch.ones((num_steps, num_steps), dtype=torch.bool, device=device), 1
        )

        if self.core.decode_ar:
            # Build token history via tensor concatenation (ONNX-clean, no in-place slice assign issues)
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            tgt_tokens = bos
            step_logits: list[torch.Tensor] = []

            for i in range(num_steps):
                j = i + 1
                tgt_out = self.core.decode(
                    tgt_tokens,
                    memory,
                    tgt_mask[:j, :j],
                    tgt_query=pos_queries[:, i:j],
                    tgt_query_mask=query_mask[i:j, :j],
                )
                p_i = self.core.head(tgt_out) + self.logit_penalty
                step_logits.append(p_i)
                if j < num_steps:
                    next_tok = p_i.argmax(dim=-1)  # (bs, 1)
                    tgt_tokens = torch.cat([tgt_tokens, next_tok], dim=1)

            logits = torch.cat(step_logits, dim=1)
        else:
            tgt_in = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            tgt_out = self.core.decode(tgt_in, memory, tgt_query=pos_queries)
            logits = self.core.head(tgt_out) + self.logit_penalty

        if self.core.refine_iters:
            # Cloze mask: tgt_in is shifted right by <bos> so position i must mask token i+1 (superdiagonal k=1)
            refine_mask = torch.diag(
                torch.ones(num_steps - 1, dtype=torch.bool, device=device), diagonal=1
            )
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            for _ in range(self.core.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(dim=-1)], dim=1)
                tgt_padding_mask = (tgt_in == self.eos_id).to(torch.int64).cumsum(dim=-1) > 0
                tgt_out = self.core.decode(
                    tgt_in,
                    memory,
                    refine_mask,
                    tgt_padding_mask,
                    pos_queries,
                    refine_mask,
                )
                logits = self.core.head(tgt_out) + self.logit_penalty

        return logits


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dictionary-restricted PARSeq to ONNX.")
    parser.add_argument(
        "--variant",
        choices=["parseq_tiny", "parseq"],
        default="parseq_tiny",
        help="parseq_tiny (~24MB FP32 / ~7MB INT8) is strongly recommended for <0.5GB Cloud Run",
    )
    parser.add_argument("--max-length", type=int, default=16, help="Max numeric string length (e.g. 16 chars)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional fine-tuned PARSeq .ckpt/.pt")
    parser.add_argument("--quantize-int8", action="store_true", help="Quantize ONNX weights to INT8 (~70% smaller)")
    parser.add_argument("--export-dir", type=Path, default=Path("../backend/models"))
    args = parser.parse_args()

    print(f"[PARSeq Export] Loading {args.variant} from torch.hub (baudm/parseq)...")
    parseq = torch.hub.load("baudm/parseq", args.variant, pretrained=True, trust_repo=True)
    if args.checkpoint and args.checkpoint.exists():
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        parseq.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
        print(f"[PARSeq Export] Loaded fine-tuned weights from {args.checkpoint}")

    parseq.eval()
    # IMPORTANT: Use charset_train (94 chars) so '.', ',', '-' are ALL present in the output head!
    charset_str = str(parseq.hparams.charset_train)
    img_h, img_w = parseq.hparams.img_size

    mask_np = build_parseq_allowed_mask(charset_str, eos_idx=int(parseq.tokenizer.eos_id))
    allowed_count = int(mask_np.sum()) - 1  # excluding <eos>
    print(
        f"[PARSeq Export] Vocab size={len(mask_np)} -> Restricted to <eos> + {allowed_count}/13 numeric tokens ({ALLOWED_CHARS})"
    )
    if allowed_count != len(ALLOWED_CHARS):
        missing = [ch for ch in ALLOWED_CHARS if ch not in charset_str]
        raise RuntimeError(f"PARSeq charset missing required numeric chars: {missing}")

    wrapped = NumericMaskedPARSeq(
        parseq,
        torch.from_numpy(mask_np),
        max_length=args.max_length,
    ).eval()

    args.export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.export_dir / "recognizer.onnx"

    dummy = torch.randn(1, 3, img_h, img_w)
    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            dummy,
            str(onnx_path),
            **export_kwargs,
        )

    if args.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_fp32 = export_dir_tmp = args.export_dir / "recognizer_fp32.onnx"
        onnx_path.replace(export_dir_tmp)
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
        "eos_idx": int(parseq.tokenizer.eos_id),
        "max_length": wrapped.max_length,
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
