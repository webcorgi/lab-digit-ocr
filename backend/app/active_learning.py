"""Active Learning feedback collector for continuous accuracy improvement.

Stores low-confidence / human-corrected cropped digit images + verified labels
(`0123456789.,-` strictly validated) into a JSONL ledger so once 100~200 samples
accumulate, the researcher downloads the bundle, retrains locally/Colab, and
replaces only `backend/models/recognizer.onnx`.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from threading import Lock

from PIL import Image

from app.charset import is_valid_numeric_text, sanitize_numeric_text
from app.schemas import FeedbackBatchRequest, FeedbackBatchResponse
from app.table_structure import is_vertical_ditto_crop


class ActiveLearningStore:
    def __init__(
        self,
        storage_dir: Path,
        retrain_min: int = 100,
        retrain_target: int = 200,
    ) -> None:
        self.storage_dir = storage_dir
        self.retrain_min = retrain_min
        self.retrain_target = retrain_target
        self._lock = Lock()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.storage_dir / "feedback.jsonl"

    def count_samples(self) -> int:
        if not self.ledger_path.exists():
            return 0
        with self._lock:
            with self.ledger_path.open("r", encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())

    def _decode_valid_png(self, data_uri: str) -> Image.Image | None:
        try:
            payload = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
            raw = base64.b64decode(payload, validate=True)
            # PNG signature check + 256 KB max per cropped cell
            if len(raw) > 256 * 1024 or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                return None
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB")
        except Exception:
            return None

    def save_batch(self, req: FeedbackBatchRequest) -> FeedbackBatchResponse:
        saved = 0
        rejected = 0
        now_iso = datetime.now(timezone.utc).isoformat()

        lines_to_write: list[str] = []
        for sample in req.samples:
            cleaned = sanitize_numeric_text(sample.corrected_text)
            orig_clean = (sample.original_text or "").strip()
            if sample.exclude_from_training or orig_clean in ("↓", "|"):
                rejected += 1
                continue
            crop_img = self._decode_valid_png(sample.crop_base64)
            if not is_valid_numeric_text(cleaned) or crop_img is None:
                rejected += 1
                continue
            if is_vertical_ditto_crop(crop_img):
                rejected += 1
                continue

            digest = hashlib.sha256(sample.crop_base64.encode("ascii")).hexdigest()[:16]
            record = {
                "sample_id": f"al_{digest}",
                "timestamp": now_iso,
                "source_filename": (req.source_filename or "")[:120],
                "cell_id": sample.cell_id,
                "original_text": sample.original_text[:32],
                "corrected_text": cleaned,
                "confidence": round(float(sample.confidence), 4),
                "crop_base64": sample.crop_base64,
            }
            lines_to_write.append(json.dumps(record, ensure_ascii=False))
            saved += 1

        with self._lock:
            if lines_to_write:
                with self.ledger_path.open("a", encoding="utf-8") as f:
                    for line in lines_to_write:
                        f.write(line + "\n")
            total = (
                sum(1 for line in self.ledger_path.open("r", encoding="utf-8") if line.strip())
                if self.ledger_path.exists()
                else 0
            )

        return FeedbackBatchResponse(
            saved_count=saved,
            rejected_count=rejected,
            total_accumulated=total,
            retrain_min_samples=self.retrain_min,
            retrain_target_samples=self.retrain_target,
            retrain_recommended=total >= self.retrain_min,
        )

    def read_export_jsonl(self) -> str:
        if not self.ledger_path.exists():
            return ""
        with self._lock:
            return self.ledger_path.read_text(encoding="utf-8")
