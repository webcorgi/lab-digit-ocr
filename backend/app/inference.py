"""CPU-only ONNX Runtime Inference Engine (Orientation + Adaptive Table + Batched Hybrid Korean/Digit OCR).

Strictly enforces:
  - `CPUExecutionProvider` only (zero GPU / PyTorch / TensorFlow / OpenCV / LLM dependency)
  - Automatic 0/90/180/270° document orientation + fine deskew
  - Adaptive local high-pass table grid & true merged-cell detection
  - Width-bucketed batched Korean/Date/Text (`korean_PP-OCRv5_mobile_rec`)
    + strict numeric specialist (`PARSeq-Tiny`, `0123456789.,-`) rescue
  - Confidence threshold flagging (`< 0.95` default) for Active Learning review
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Literal

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.charset import (
    ALLOWED_CHARS,
    decode_crnn_ctc,
    decode_parseq,
    parse_numeric_value,
)
from app.paddle_onnx import (
    DBNetTextDetector,
    DocOrientationClassifier,
    KoreanPPOCRRecognizer,
)
from app.preprocessing import (
    DetectedBox,
    cluster_boxes_to_grid,
    crop_cell_for_recognizer,
    crop_image_to_recognizer_tensor,
    detect_single_sequence_box,
    detect_table_cells_grid_fallback,
    encode_crop_base64,
    letterbox_for_yolo,
)
from app.schemas import CellResult, CellType, RecognitionResponse, RecognizeMode, RotationOption
from app.table_structure import (
    TableCellRegion,
    analyze_vertical_ditto_cell,
    cell_has_ink,
    clean_cell_crop,
    detect_adaptive_table_with_merges,
    extract_date_from_texts,
    is_vertical_arrow_only,
    rectify_keystone_and_deskew,
    snap_regions_to_local_borders,
    split_two_line_header_crop,
    strip_cell_border_coords,
    suggest_sheet_title,
)

_HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9]")
_NUMERIC_HEADER_HINT_RE = re.compile(
    r"(?:^\s*[0-9]{1,2}\s*$|%|mm|cm|ml|brix|sr\.?|no\.?|번호|과중|과경|과고|"
    r"위조|왁스|노란색|초록색|경도|전분|당도|산도|lbp|iad|i_ad|\([a-z0-9\-°% ]+\)|0\s*[-~]\s*5|1\s*[-~]\s*8)",
    re.IGNORECASE,
)


def normalize_numeric_prediction(text: str) -> str:
    """Clean common OCR punctuation artifacts on numeric predictions while enforcing `0123456789.,-`."""
    s = "".join(ch for ch in text.strip() if ch in ALLOWED_CHARS)
    if not s:
        return ""
    # Fix OCR comma-for-decimal confusion (e.g. '13,3' -> '13.3', '1,70' -> '1.70'); preserve thousands '1,000'
    if "," in s and "." not in s:
        parts = s.split(",")
        if (
            len(parts) == 2
            and parts[0].lstrip("-").isdigit()
            and parts[1].isdigit()
            and len(parts[1]) in (1, 2)
        ):
            s = f"{parts[0]}.{parts[1]}"

    if parse_numeric_value(s) is not None:
        return s

    # Strip spurious trailing/leading border specks (e.g., '141-' -> '141', '201.' -> '201', '2.22.' -> '2.22')
    trimmed = s.rstrip(".,-")
    while trimmed.startswith(".") or trimmed.startswith(","):
        trimmed = trimmed[1:]
    while trimmed.startswith("--"):
        trimmed = trimmed[1:]
    if trimmed and parse_numeric_value(trimmed) is not None:
        return trimmed

    # Pure punctuation noise without any digit is empty
    if not any(ch.isdigit() for ch in s):
        return ""
    return s


def resolve_vertical_ditto_arrows(
    cells: list[CellResult],
    ditto_geo_by_id: dict[str, dict[str, float | bool | str]],
) -> int:
    """Detect multi-cell vertical ditto arrows ('|' ... '↓') in a column and auto-fill from the anchor above.

    Prevents both:
      1) Vertical shafts being misread as '1'
      2) Active-learning data poisoning (sets `is_ditto=True, trainable=False` on all ditto cells!)

    Requires >= 2 horizontally aligned consecutive cells (with at least one full vertical shaft) so
    standalone handwritten '1' digits are never falsely overwritten.
    """
    by_col: dict[int, list[CellResult]] = {}
    for c in cells:
        if c.col_span == 1 and c.row_span == 1 and c.cell_type not in ("header", "metadata"):
            by_col.setdefault(c.col, []).append(c)

    filled_count = 0
    for col, col_cells in by_col.items():
        # Never treat column 0 sequential row index (Sr. 1, 2, 3...) as ditto arrows
        if col == 0 and any(c.text.strip() in ("2", "3", "4", "5") for c in col_cells):
            continue

        col_cells.sort(key=lambda c: c.row)
        by_row = {c.row: c for c in col_cells}
        n = len(col_cells)
        i = 0
        while i < n:
            c0 = col_cells[i]
            g0 = ditto_geo_by_id.get(c0.cell_id, {})
            k0 = str(g0.get("kind", "none"))
            if k0 not in ("shaft", "shaft_start"):
                i += 1
                continue

            chain: list[tuple[CellResult, dict[str, float | bool | str]]] = [(c0, g0)]
            j = i + 1
            while j < n:
                prev_c, prev_g = chain[-1]
                curr_c = col_cells[j]
                if curr_c.row != prev_c.row + 1:
                    break
                curr_g = ditto_geo_by_id.get(curr_c.cell_id, {})
                ck = str(curr_g.get("kind", "none"))
                if ck not in ("shaft", "arrowhead"):
                    break
                prev_bot_xc = float(prev_g.get("bot_xc", 0.5))
                curr_top_xc = float(curr_g.get("top_xc", 0.5))
                if abs(prev_bot_xc - curr_top_xc) > 0.24:
                    break
                chain.append((curr_c, curr_g))
                j += 1
                if ck == "arrowhead":
                    break

            has_shaft = any(str(g.get("kind")) == "shaft" for _, g in chain)
            if len(chain) >= 2 and has_shaft:
                anchor = by_row.get(chain[0][0].row - 1)
                anchor_text = (
                    anchor.text.strip()
                    if (anchor is not None and anchor.cell_type not in ("header", "metadata", "empty"))
                    else ""
                )
                if anchor is not None and anchor_text and anchor_text != "↓":
                    for cell, _ in chain:
                        cell.text = anchor_text
                        cell.numeric_value = anchor.numeric_value
                        cell.cell_type = anchor.cell_type
                        cell.confidence = round(min(float(anchor.confidence), 0.96), 4)
                        cell.char_confidences = [cell.confidence] * max(1, len(anchor_text))
                        cell.original_text = anchor_text
                        cell.is_ditto = True
                        cell.trainable = False
                        cell.needs_review = bool(anchor.needs_review)
                        cell.review_reason = (
                            f"ditto_arrow_autofill, {anchor.review_reason}"
                            if (anchor.needs_review and anchor.review_reason)
                            else "ditto_arrow_autofill"
                        )
                        filled_count += 1
                else:
                    for cell, _ in chain:
                        cell.text = "↓"
                        cell.numeric_value = None
                        cell.cell_type = "text"
                        cell.confidence = 0.85
                        cell.char_confidences = [0.85]
                        cell.original_text = "↓"
                        cell.is_ditto = True
                        cell.trainable = False
                        cell.needs_review = True
                        cell.review_reason = "vertical_arrow"
                        filled_count += 1
                i = j
            else:
                i += 1

    return filled_count


def apply_column_decimal_consistency(cells: list[CellResult]) -> None:
    """Recover faint/omitted decimal dots and strip uncertain ink-speck dots via column-scale consensus.

    Strictly statistical & domain-agnostic: requires >=6 numeric cells in a single column and a
    tight positive distribution, so mixed-scale columns (0/0.5/1/2), small tables, negative values,
    and genuinely integer columns are never altered.
    """
    by_col: dict[int, list[CellResult]] = {}
    for c in cells:
        if c.cell_type == "number" and c.col_span == 1 and c.row_span == 1 and c.text:
            by_col.setdefault(c.col, []).append(c)

    for col_cells in by_col.values():
        if len(col_cells) < 6:
            continue

        # --- Pass A: Recover missed decimal dot in a uniform fixed-decimal column (e.g. 276 -> 2.76) ---
        by_dec_places: dict[int, list[float]] = {1: [], 2: []}
        for c in col_cells:
            if "." in c.text and not c.text.startswith(("-", ".")):
                parts = c.text.split(".")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and len(parts[1]) in (1, 2):
                    val = parse_numeric_value(c.text)
                    if val is not None and val > 0:
                        by_dec_places[len(parts[1])].append(val)

        fixed_a = False
        for d in (2, 1):
            vals = by_dec_places[d]
            if len(vals) >= 5 and (len(vals) / float(len(col_cells))) >= 0.65:
                lo = float(np.percentile(vals, 5))
                hi = float(np.percentile(vals, 95))
                if lo > 0.0 and (hi / lo) <= 4.5:
                    for c in col_cells:
                        if c.text.isdigit() and len(c.text) >= d + 1 and not c.text.startswith("0"):
                            raw_v = float(c.text)
                            cand = f"{c.text[:-d]}.{c.text[-d:]}"
                            cand_v = float(cand)
                            if raw_v >= hi * 3.5 and (lo * 0.65) <= cand_v <= (hi * 1.45):
                                c.text = cand
                                c.numeric_value = cand_v
                                c.original_text = cand
                    fixed_a = True
                    break
        if fixed_a:
            continue

        # --- Pass B: Strip leading speck dot ('.28' -> '28') or low-conf stray dot in integer column ---
        int_vals = [float(c.text) for c in col_cells if c.text.isdigit() and int(c.text) >= 10]
        if len(int_vals) >= 5 and (len(int_vals) / float(len(col_cells))) >= 0.75:
            lo = float(np.percentile(int_vals, 5))
            hi = float(np.percentile(int_vals, 95))
            if lo >= 10.0 and (hi / lo) <= 6.0:
                for c in col_cells:
                    if "." in c.text and (c.text.startswith(".") or c.confidence < 0.92):
                        stripped = c.text.replace(".", "")
                        raw_v = parse_numeric_value(f"0{c.text}" if c.text.startswith(".") else c.text)
                        if stripped.isdigit() and raw_v is not None:
                            cand_v = float(stripped)
                            lo_ok = True if c.text.startswith(".") else (cand_v >= lo * 0.55)
                            if raw_v <= lo * 0.30 and lo_ok and cand_v <= (hi * 1.45):
                                c.text = stripped
                                c.numeric_value = cand_v
                                c.original_text = stripped


class ModelNotReadyError(RuntimeError):
    """Raised when required ONNX model files have not been deployed to MODEL_DIR."""


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-NumPy Non-Maximum Suppression for YOLO11 detections."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]
    return keep


def _create_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    cpu_cnt = os.cpu_count() or 1
    env_threads = os.getenv("ORT_INTRA_OP_THREADS")
    opts.intra_op_num_threads = int(env_threads) if (env_threads and env_threads.isdigit()) else min(4, max(1, cpu_cnt))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _encode_upright_preview(image: Image.Image, max_dim: int = 1200, quality: int = 82) -> str:
    """Encode upright deskewed image as a compact JPEG data URI for exact overlay alignment."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, max_dim / float(max(1, max(w, h))))
    if scale < 1.0:
        rgb = rgb.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BILINEAR,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _group_boxes_into_lines(boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    """Group text boxes into top-to-bottom horizontal lines, each sorted left-to-right."""
    if not boxes:
        return []
    heights = [max(4, b[3] - b[1]) for b in boxes]
    med_h = float(np.median(heights))
    y_tol = max(7.0, med_h * 0.6)

    sorted_boxes = sorted(boxes, key=lambda b: (b[1] + b[3]) * 0.5)
    lines: list[list[tuple[int, int, int, int]]] = []
    line_ycs: list[float] = []

    for b in sorted_boxes:
        yc = (b[1] + b[3]) * 0.5
        if not lines or abs(yc - line_ycs[-1]) > y_tol:
            lines.append([b])
            line_ycs.append(yc)
        else:
            lines[-1].append(b)
            line_ycs[-1] = float(np.mean([(x[1] + x[3]) * 0.5 for x in lines[-1]]))

    for line in lines:
        line.sort(key=lambda b: b[0])
    return lines


def _inset_bbox(
    bbox: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    inset_px: int = 2,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    dx = min(inset_px, max(0, (w - 4) // 2))
    dy = min(inset_px, max(0, (h - 4) // 2))
    nx1 = max(0, min(img_w - 1, x1 + dx))
    ny1 = max(0, min(img_h - 1, y1 + dy))
    nx2 = max(nx1 + 1, min(img_w, x2 - dx))
    ny2 = max(ny1 + 1, min(img_h, y2 - dy))
    return nx1, ny1, nx2, ny2


class LabDigitOCREngine:
    """Manages ONNX Runtime CPU sessions and full image -> structured table inference."""

    def __init__(self, model_dir: Path, confidence_threshold: float = 0.95, max_cells: int = 800) -> None:
        self.model_dir = model_dir
        self.confidence_threshold = confidence_threshold
        self.max_cells = max_cells

        self.meta: dict = {}
        self.detector_session: ort.InferenceSession | None = None
        self.recognizer_session: ort.InferenceSession | None = None
        self.doc_ori: DocOrientationClassifier | None = None
        self.text_det: DBNetTextDetector | None = None
        self.korean_rec: KoreanPPOCRRecognizer | None = None
        self.reload_models()

    def reload_models(self) -> None:
        meta_path = self.model_dir / "model_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        det_filename = self.meta.get("detector", {}).get("filename", "detector.onnx")
        rec_filename = self.meta.get("recognizer", {}).get("filename", "recognizer.onnx")

        det_path = self.model_dir / det_filename
        rec_path = self.model_dir / rec_filename

        self.detector_session = _create_cpu_session(det_path) if det_path.exists() else None
        self.recognizer_session = _create_cpu_session(rec_path) if rec_path.exists() else None

        ori_filename = self.meta.get("doc_ori", {}).get("filename", "doc_ori.onnx")
        tdet_filename = self.meta.get("text_det", {}).get("filename", "text_det.onnx")
        krec_filename = self.meta.get("korean_rec", {}).get("filename", "korean_rec.onnx")
        kdict_filename = self.meta.get("korean_rec", {}).get("dict_filename", "korean_dict.txt")

        ori_path = self.model_dir / ori_filename
        tdet_path = self.model_dir / tdet_filename
        krec_path = self.model_dir / krec_filename
        kdict_path = self.model_dir / kdict_filename

        self.doc_ori = DocOrientationClassifier(ori_path) if ori_path.exists() else None
        self.text_det = DBNetTextDetector(tdet_path) if tdet_path.exists() else None
        self.korean_rec = (
            KoreanPPOCRRecognizer(krec_path, kdict_path)
            if (krec_path.exists() and kdict_path.exists())
            else None
        )

    @property
    def detector_loaded(self) -> bool:
        return self.detector_session is not None

    @property
    def recognizer_loaded(self) -> bool:
        return self.recognizer_session is not None

    @property
    def doc_ori_loaded(self) -> bool:
        return self.doc_ori is not None

    @property
    def text_det_loaded(self) -> bool:
        return self.text_det is not None

    @property
    def korean_ocr_loaded(self) -> bool:
        return self.korean_rec is not None

    @property
    def recognizer_architecture(self) -> str:
        base = str(self.meta.get("recognizer", {}).get("architecture", "crnn_ctc"))
        if self.korean_ocr_loaded:
            return f"hybrid({base}+korean_ppocrv5)"
        return base

    def _run_yolo11_detector(self, image: Image.Image) -> list[DetectedBox]:
        assert self.detector_session is not None
        det_meta = self.meta.get("detector", {})
        input_h, input_w = det_meta.get("input_size", [640, 640])
        conf_thresh = float(det_meta.get("conf_threshold", 0.35))
        iou_thresh = float(det_meta.get("iou_threshold", 0.45))

        tensor, scale, pad_x, pad_y = letterbox_for_yolo(image, (input_h, input_w))
        input_name = self.detector_session.get_inputs()[0].name
        raw_out = self.detector_session.run(None, {input_name: tensor})[0]

        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim != 2:
            return []
        expected_channels = 4 + max(1, len(det_meta.get("classes", ["number_cell"])))
        if preds.shape[0] == expected_channels and preds.shape[1] != expected_channels:
            preds = preds.T
        elif preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
            preds = preds.T

        if preds.shape[1] < 5:
            return []

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        cls_scores = preds[:, 4:]
        scores = np.max(cls_scores, axis=1)

        keep_mask = scores >= conf_thresh
        if not np.any(keep_mask):
            return []

        cx, cy, bw, bh, scores = cx[keep_mask], cy[keep_mask], bw[keep_mask], bh[keep_mask], scores[keep_mask]
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale

        x1 = np.clip(x1, 0, image.width - 1)
        y1 = np.clip(y1, 0, image.height - 1)
        x2 = np.clip(x2, 1, image.width)
        y2 = np.clip(y2, 1, image.height)

        boxes_arr = np.stack([x1, y1, x2, y2], axis=1)
        keep_indices = _nms_xyxy(boxes_arr, scores, iou_thresh)[: self.max_cells]

        detected = [
            DetectedBox(
                x1=int(round(boxes_arr[i, 0])),
                y1=int(round(boxes_arr[i, 1])),
                x2=int(round(boxes_arr[i, 2])),
                y2=int(round(boxes_arr[i, 3])),
                score=float(scores[i]),
            )
            for i in keep_indices
            if (boxes_arr[i, 2] - boxes_arr[i, 0]) >= 4 and (boxes_arr[i, 3] - boxes_arr[i, 1]) >= 6
        ]
        return cluster_boxes_to_grid(detected)

    def _recognize_cell_numeric(self, image: Image.Image, bbox: tuple[int, int, int, int]) -> tuple[str, float, list[float]]:
        assert self.recognizer_session is not None
        rec_meta = self.meta.get("recognizer", {})
        arch = rec_meta.get("architecture", "crnn_ctc")
        input_size = tuple(rec_meta.get("input_size", [32, 128]))
        channels = int(rec_meta.get("input_channels", 1))
        input_name = self.recognizer_session.get_inputs()[0].name

        tensor = crop_cell_for_recognizer(image, bbox, input_size=input_size, channels=channels)
        logits = self.recognizer_session.run(None, {input_name: tensor})[0][0]

        if arch == "parseq":
            charset_str = str(rec_meta.get("charset", ALLOWED_CHARS))
            eos_idx = int(rec_meta.get("eos_idx", 0))
            return decode_parseq(logits, charset_str=charset_str, eos_idx=eos_idx)

        return decode_crnn_ctc(logits)

    def _recognize_numeric_crops_batch(
        self,
        crops: list[Image.Image],
        batch_size: int = 24,
    ) -> list[tuple[str, float, list[float]]]:
        """Batched PARSeq / CRNN numeric recognition (`0123456789.,-`) on pre-cleaned PIL crops."""
        if not crops:
            return []
        assert self.recognizer_session is not None
        rec_meta = self.meta.get("recognizer", {})
        arch = rec_meta.get("architecture", "crnn_ctc")
        input_size = tuple(rec_meta.get("input_size", [32, 128]))
        channels = int(rec_meta.get("input_channels", 1))
        input_name = self.recognizer_session.get_inputs()[0].name
        charset_str = str(rec_meta.get("charset", ALLOWED_CHARS))
        eos_idx = int(rec_meta.get("eos_idx", 0))

        tensors = [
            crop_image_to_recognizer_tensor(c, input_size=input_size, channels=channels)[0]
            for c in crops
        ]
        results: list[tuple[str, float, list[float]]] = []

        for start in range(0, len(tensors), batch_size):
            batch = np.stack(tensors[start : start + batch_size], axis=0)
            batch_logits = self.recognizer_session.run(None, {input_name: batch})[0]
            for logits in batch_logits:
                if arch == "parseq":
                    raw_txt, conf, c_confs = decode_parseq(logits, charset_str=charset_str, eos_idx=eos_idx)
                else:
                    raw_txt, conf, c_confs = decode_crnn_ctc(logits)
                norm_txt = normalize_numeric_prediction(raw_txt)
                if not norm_txt:
                    results.append(("", 0.0, []))
                else:
                    results.append((norm_txt, conf, c_confs[: len(norm_txt)] if c_confs else []))
        return results

    def _recognize_numeric_batch(
        self,
        image: Image.Image,
        bboxes: list[tuple[int, int, int, int]],
        batch_size: int = 24,
    ) -> list[tuple[str, float, list[float]]]:
        """Batched PARSeq / CRNN numeric recognition (`0123456789.,-`) from image + bboxes."""
        crops = [
            image.crop((
                max(0, min(b[0], image.width - 1)),
                max(0, min(b[1], image.height - 1)),
                max(1, min(b[2], image.width)),
                max(1, min(b[3], image.height)),
            ))
            for b in bboxes
        ]
        return self._recognize_numeric_crops_batch(crops, batch_size=batch_size)

    def _extract_outside_metadata(
        self,
        image: Image.Image,
        table_bbox: list[int],
        det_boxes: list[tuple[int, int, int, int]],
    ) -> list[str]:
        """Recognize title/date/metadata text strictly above the detected table (batched)."""
        if not self.korean_rec or not det_boxes:
            return []
        top_y = table_bbox[1]
        above = [b for b in det_boxes if ((b[1] + b[3]) * 0.5) < (top_y - 1)]
        if not above:
            return []

        lines = _group_boxes_into_lines(above)
        flat_crops: list[Image.Image] = []
        line_map: list[int] = []
        for l_idx, line in enumerate(lines):
            for x1, y1, x2, y2 in line:
                crop = image.crop((max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2)))
                flat_crops.append(crop)
                line_map.append(l_idx)

        preds = self.korean_rec.recognize_batch(flat_crops, batch_size=16)
        grouped: dict[int, list[str]] = {}
        for l_idx, (txt, conf, _) in zip(line_map, preds):
            if txt and conf >= 0.42:
                grouped.setdefault(l_idx, []).append(txt)

        return ["  ".join(grouped[i]) for i in sorted(grouped)]

    def recognize_image(
        self,
        image: Image.Image,
        mode: RecognizeMode = "table",
        confidence_threshold: float | None = None,
        include_all_crops: bool = True,
        rotation: RotationOption = "auto",
    ) -> RecognitionResponse:
        if not self.recognizer_loaded:
            raise ModelNotReadyError(
                f"recognizer.onnx not found in '{self.model_dir}'. "
                "Complete Stage 1 training/export (training/train_recognizer.py or export_parseq_onnx.py) "
                "and copy recognizer.onnx + model_meta.json into backend/models/."
            )

        t0 = time.perf_counter()
        threshold = confidence_threshold if confidence_threshold is not None else self.confidence_threshold

        # 0. Downscale oversized smartphone photos (e.g. 12MP 4032x3024 -> 2200x1650) for 3.4x faster
        # deskew/cropping while keeping every cell ~2x larger than PARSeq's 32x128 input.
        max_work_dim = 2200
        if mode in ("table", "digits_only") and max(image.size) > max_work_dim:
            scale = max_work_dim / float(max(image.size))
            image = image.resize(
                (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale)))),
                Image.Resampling.BILINEAR,
            )

        # 1. Document Orientation (Auto 0/90/180/270 CCW or Manual override)
        applied_rotation = 0
        if rotation == "auto":
            if self.doc_ori is not None and mode != "single_sequence" and min(image.size) >= 80:
                ccw_deg, ori_conf = self.doc_ori.detect_upright_ccw_degrees(image)
                if ccw_deg != 0 and ori_conf >= 0.45:
                    image = image.rotate(ccw_deg, expand=True)
                    applied_rotation = ccw_deg
        else:
            deg = int(rotation) % 360
            if deg != 0:
                image = image.rotate(deg, expand=True)
                applied_rotation = deg

        # 2. Fine Deskew (-3..+3 deg) + Camera Perspective Keystone Unwarp on real scans/photos
        deskew_angle = 0.0
        keystone_applied = 0.0
        if mode in ("table", "digits_only") and min(image.size) >= 120 and (self.korean_ocr_loaded or self.doc_ori_loaded):
            image, deskew_angle, keystone_applied = rectify_keystone_and_deskew(image)

        upright_b64 = (
            _encode_upright_preview(image)
            if (applied_rotation != 0 or abs(deskew_angle) > 0.01 or abs(keystone_applied) > 0.001 or self.korean_ocr_loaded)
            else None
        )

        # 3. Legacy / Single-Sequence / Synthetic Test Fast Path
        if mode == "single_sequence" or (mode == "grid" and not self.korean_ocr_loaded) or (
            mode == "table" and self.detector_loaded and not self.korean_ocr_loaded
        ):
            detector_used: Literal["yolo11_onnx", "adaptive_table", "text_det_grid", "grid_fallback", "single_sequence"]
            if mode == "single_sequence":
                boxes = detect_single_sequence_box(image)
                detector_used = "single_sequence"
            elif mode == "grid" or not self.detector_loaded:
                boxes = detect_table_cells_grid_fallback(image, max_cells=self.max_cells)
                detector_used = "grid_fallback"
            else:
                boxes = self._run_yolo11_detector(image)
                if not boxes:
                    boxes = detect_table_cells_grid_fallback(image, max_cells=self.max_cells)
                    detector_used = "grid_fallback"
                else:
                    detector_used = "yolo11_onnx"

            return self._build_legacy_response(
                image=image,
                boxes=boxes,
                detector_used=detector_used,
                mode=mode,
                threshold=threshold,
                include_all_crops=include_all_crops,
                applied_rotation=applied_rotation,
                deskew_angle=deskew_angle,
                upright_b64=upright_b64,
                t0=t0,
            )

        # 4. Adaptive Table + Merged Cells + Conservative Bowed-Row Snap + Batched Hybrid OCR Path
        det_boxes = self.text_det.detect_boxes(image) if (self.text_det is not None and mode == "table") else []
        regions, table_bbox, (grid_rows, grid_cols) = detect_adaptive_table_with_merges(image, max_cells=self.max_cells)

        detector_used = "adaptive_table"
        if len(regions) < 2 or grid_rows < 1 or grid_cols < 1:
            if self.detector_loaded:
                d_boxes = self._run_yolo11_detector(image)
                detector_used = "yolo11_onnx"
            elif det_boxes:
                d_boxes = cluster_boxes_to_grid(
                    [DetectedBox(x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=1.0) for b in det_boxes[: self.max_cells]]
                )
                detector_used = "text_det_grid"
            else:
                d_boxes = detect_table_cells_grid_fallback(image, max_cells=self.max_cells)
                detector_used = "grid_fallback"

            regions = [
                TableCellRegion(
                    row=b.row,
                    col=b.col,
                    row_span=1,
                    col_span=1,
                    x1=b.x1,
                    y1=b.y1,
                    x2=b.x2,
                    y2=b.y2,
                )
                for b in d_boxes
            ]
            grid_rows = max((r.row + r.row_span for r in regions), default=0)
            grid_cols = max((r.col + r.col_span for r in regions), default=0)
            table_bbox = None
        elif grid_rows >= 4 and grid_cols >= 3:
            regions = snap_regions_to_local_borders(image, regions)

        metadata_lines = (
            self._extract_outside_metadata(image, table_bbox, det_boxes)
            if (table_bbox is not None and mode == "table")
            else []
        )

        # Infer true header row limit: only treat row 0 as an extra top metadata banner when a cell spans
        # at least half the table width (never confuse 3-col grouped headers like '경도 (11 mm)' for a banner).
        has_top_meta_banner = any(
            r.row == 0 and (r.col_span >= max(6, grid_cols // 2) or (r.x2 - r.x1) > image.width * 0.45)
            for r in regions
        )
        if grid_rows >= 6 and has_top_meta_banner:
            header_row_limit = 2
        elif grid_rows >= 5:
            header_row_limit = 1
        else:
            header_row_limit = 0

        # Map DBNet text boxes inside each table cell by center containment
        cell_sub_boxes: list[list[tuple[int, int, int, int]]] = [[] for _ in regions]
        if det_boxes and regions:
            for b in det_boxes:
                bcx = (b[0] + b[2]) * 0.5
                bcy = (b[1] + b[3]) * 0.5
                for idx, reg in enumerate(regions):
                    if (reg.x1 - 2) <= bcx <= (reg.x2 + 2) and (reg.y1 - 2) <= bcy <= (reg.y2 + 2):
                        cell_sub_boxes[idx].append(b)
                        break

        # ---- Stage A: Single-Pass Border Stripping, Blank-Cell Rejection & Fast OCR Staging ----
        n_reg = len(regions)
        inner_bboxes: list[tuple[int, int, int, int]] = []
        border_coords_list: list[tuple[int, int, int, int]] = []
        raw_cell_crops: list[Image.Image] = []
        clean_raw_crops: list[Image.Image | None] = [None] * n_reg
        clean_whiten_crops: list[Image.Image | None] = [None] * n_reg
        is_header_flags: list[bool] = [False] * n_reg
        cell_state: list[str] = ["pending"] * n_reg  # empty | arrow | multiline | single_korean | single_numeric | body_candidate
        ditto_geo_by_idx: dict[int, dict[str, float | bool | str]] = {}

        korean_crops: list[Image.Image] = []
        korean_tags: list[tuple] = []  # ("cell", reg_idx) or ("sub", reg_idx, line_idx)
        digits_only_indices: list[int] = []
        body_candidates_by_col: dict[int, list[int]] = {}

        def _get_clean_raw(i: int) -> Image.Image:
            c = clean_raw_crops[i]
            if c is None:
                c = clean_cell_crop(
                    raw_cell_crops[i],
                    whiten=False,
                    tight_if_sparse=not is_header_flags[i],
                    border_coords=border_coords_list[i],
                )
                clean_raw_crops[i] = c
            return c

        def _get_clean_whiten(i: int) -> Image.Image:
            c = clean_whiten_crops[i]
            if c is None:
                c = clean_cell_crop(
                    raw_cell_crops[i],
                    whiten=True,
                    tight_if_sparse=not is_header_flags[i],
                    border_coords=border_coords_list[i],
                )
                clean_whiten_crops[i] = c
            return c

        for idx, reg in enumerate(regions):
            raw_cell = image.crop((reg.x1, reg.y1, reg.x2, reg.y2))
            raw_cell_crops.append(raw_cell)
            bc = strip_cell_border_coords(raw_cell)
            border_coords_list.append(bc)
            sl, st, sr, sb = bc
            ib = (
                max(0, min(image.width - 1, reg.x1 + sl)),
                max(0, min(image.height - 1, reg.y1 + st)),
                max(1, min(image.width, reg.x1 + sr)),
                max(1, min(image.height, reg.y1 + sb)),
            )
            inner_bboxes.append(ib)
            is_wide_merged = reg.col_span >= 3 or (reg.x2 - reg.x1) > (image.width * 0.28)
            is_header_row = reg.row <= header_row_limit or (reg.row_span >= 2 and reg.row <= header_row_limit)
            is_footer_note = reg.row >= max(3, grid_rows - 2) and reg.col_span >= max(4, grid_cols // 2)
            is_header_flags[idx] = is_header_row
            sub_boxes = cell_sub_boxes[idx]

            # Multi-line / merged cell with DBNet sub-boxes
            if (
                mode == "table"
                and self.korean_rec is not None
                and sub_boxes
                and (is_wide_merged or reg.row_span >= 2 or reg.col_span >= 2 or len(sub_boxes) >= 2)
            ):
                lines = _group_boxes_into_lines(sub_boxes)
                valid_line_count = 0
                for line in lines:
                    added_any = False
                    for bx1, by1, bx2, by2 in line:
                        x1 = max(ib[0], bx1 - 1)
                        y1 = max(ib[1], by1 - 1)
                        x2 = min(ib[2], bx2 + 1)
                        y2 = min(ib[3], by2 + 1)
                        if (x2 - x1) >= 5 and (y2 - y1) >= 5:
                            korean_crops.append(image.crop((x1, y1, x2, y2)))
                            korean_tags.append(("sub", idx, valid_line_count))
                            added_any = True
                    if added_any:
                        valid_line_count += 1
                if valid_line_count > 0:
                    cell_state[idx] = "multiline"
                    continue

            if not cell_has_ink(raw_cell, is_header=is_header_row, border_coords=bc):
                cell_state[idx] = "empty"
                continue

            if not is_header_row and not is_footer_note and reg.col_span == 1 and reg.row_span == 1:
                d_geo = analyze_vertical_ditto_cell(raw_cell, border_coords=bc)
                if d_geo.get("kind") != "none":
                    ditto_geo_by_idx[idx] = d_geo

            # Split stacked 2-line headers (e.g. '과경\n(mm)', '당도\n(°Brix)') when DBNet missed them
            if mode == "table" and self.korean_rec is not None and is_header_row and not is_wide_merged:
                c_raw = _get_clean_raw(idx)
                hdr_lines = split_two_line_header_crop(c_raw)
                if len(hdr_lines) == 2:
                    cell_state[idx] = "multiline"
                    korean_crops.append(hdr_lines[0])
                    korean_tags.append(("sub", idx, 0))
                    korean_crops.append(hdr_lines[1])
                    korean_tags.append(("sub", idx, 1))
                    continue

            if mode == "digits_only" or self.korean_rec is None:
                cell_state[idx] = "single_numeric"
                digits_only_indices.append(idx)
            elif is_header_row or is_footer_note or reg.col_span >= 2 or reg.row_span >= 2:
                # Mandatory Korean OCR: headers, footers, merged cells
                cell_state[idx] = "single_korean"
                korean_crops.append(_get_clean_raw(idx))
                korean_tags.append(("cell", idx))
            else:
                # Defer 1x1 body cells until column routing decides Korean vs direct PARSeq
                cell_state[idx] = "body_candidate"
                body_candidates_by_col.setdefault(reg.col, []).append(idx)

        # ---- Stage B1: Korean PP-OCRv5 ONLY on Headers / Footers / Merged / Multiline (~35 crops) ----
        korean_cell_out: dict[int, tuple[str, float, list[float]]] = {}
        korean_num_out: dict[int, tuple[str, float, list[float]]] = {}
        multiline_acc: dict[int, dict[int, list[tuple[str, list[float]]]]] = {}

        if korean_crops and self.korean_rec is not None:
            k_full_preds = self.korean_rec.recognize_batch(korean_crops, batch_size=16, numeric_only=False)
            for tag, full_p in zip(korean_tags, k_full_preds):
                if tag[0] == "cell":
                    korean_cell_out[tag[1]] = full_p
                else:
                    _, r_idx, l_idx = tag
                    if full_p[0]:
                        multiline_acc.setdefault(r_idx, {}).setdefault(l_idx, []).append((full_p[0], full_p[2]))

            # Retry empty/very-low-conf shaded header/metadata cells with gentle contrast whitening
            hdr_retry_indices: list[int] = []
            for idx, reg in enumerate(regions):
                if cell_state[idx] != "single_korean":
                    continue
                is_meta_or_hdr = (
                    reg.row <= header_row_limit
                    or (reg.row >= max(3, grid_rows - 2) and reg.col_span >= max(4, grid_cols // 2))
                )
                if not is_meta_or_hdr:
                    continue
                k_txt, k_conf, _ = korean_cell_out.get(idx, ("", 0.0, []))
                if not k_txt or k_conf < 0.48:
                    hdr_retry_indices.append(idx)

            if hdr_retry_indices:
                retry_preds = self.korean_rec.recognize_batch(
                    [_get_clean_whiten(i) for i in hdr_retry_indices],
                    batch_size=16,
                )
                for idx, (r_txt, r_conf, r_confs) in zip(hdr_retry_indices, retry_preds):
                    old_txt, old_conf, _ = korean_cell_out.get(idx, ("", 0.0, []))
                    if r_txt and (not old_txt or r_conf > old_conf + 0.08):
                        korean_cell_out[idx] = (r_txt, r_conf, r_confs)

        # ---- Stage B2: Smart Column Routing (Header Hints + 3-Row Probe for Unhinted Columns) ----
        # Avoids running PP-OCRv5 on ~280 pure numeric body cells while staying 100% safe on Korean text/date columns!
        col_header_has_num_hint: dict[int, bool] = {}
        for idx, reg in enumerate(regions):
            if is_header_flags[idx]:
                htxt = korean_cell_out.get(idx, ("", 0.0, []))[0]
                if not htxt and idx in multiline_acc:
                    htxt = " ".join(p[0] for lines in multiline_acc[idx].values() for p in lines)
                if htxt and _NUMERIC_HEADER_HINT_RE.search(htxt):
                    for cc in range(reg.col, reg.col + reg.col_span):
                        col_header_has_num_hint[cc] = True

        probe_indices: list[int] = []
        probe_by_col: dict[int, list[int]] = {}
        if self.korean_rec is not None:
            for c, c_indices in body_candidates_by_col.items():
                if col_header_has_num_hint.get(c, False):
                    continue
                # Sample up to 3 cells (first, middle, last) to distinguish Korean text/date vs numeric columns
                if len(c_indices) <= 3:
                    chosen = list(c_indices)
                else:
                    chosen = [c_indices[0], c_indices[len(c_indices) // 2], c_indices[-1]]
                probe_by_col[c] = chosen
                probe_indices.extend(chosen)

        if probe_indices and self.korean_rec is not None:
            p_full, p_num = self.korean_rec.recognize_batch_dual(
                [_get_clean_raw(i) for i in probe_indices],
                batch_size=16,
            )
            for idx, fp, np_ in zip(probe_indices, p_full, p_num):
                korean_cell_out[idx] = fp
                korean_num_out[idx] = np_

        numeric_cols: set[int] = set()
        korean_body_remaining: list[int] = []
        probed_set = set(probe_indices)

        for c in range(grid_cols):
            c_indices = body_candidates_by_col.get(c, [])
            if col_header_has_num_hint.get(c, False):
                numeric_cols.add(c)
                continue
            if not c_indices:
                continue

            probes = probe_by_col.get(c, [])
            tot = len(probes)
            has_digit = 0
            strong_word = 0
            has_date = False
            for idx in probes:
                k_txt, k_conf, _ = korean_cell_out.get(idx, ("", 0.0, []))
                if extract_date_from_texts([k_txt]):
                    has_date = True
                k_compact = k_txt.replace(" ", "")
                n_h = len(_HANGUL_RE.findall(k_compact))
                n_l = len(_LATIN_RE.findall(k_compact))
                n_d = len(_DIGIT_RE.findall(k_compact))
                if n_d >= 1 or k_compact in ("°", "|", "—", "o", "O", "l", "I", "ㅇ"):
                    has_digit += 1
                if (n_h >= 2 or n_l >= 3) and n_d == 0 and k_conf >= 0.86:
                    strong_word += 1

            med_w = float(np.median([regions[i].x2 - regions[i].x1 for i in c_indices]))
            is_narrow_col = med_w < (image.width * 0.14)
            strong_word_ratio = (strong_word / float(tot)) if tot else 0.0
            digit_ratio = (has_digit / float(tot)) if tot else 0.0
            if (not has_date) and strong_word_ratio < 0.45 and (digit_ratio >= 0.28 or is_narrow_col):
                numeric_cols.add(c)
            else:
                for idx in c_indices:
                    cell_state[idx] = "single_korean"
                    if idx not in probed_set:
                        korean_body_remaining.append(idx)

        # Stage B3: Only runs on genuine Korean text / date body columns (0 calls on numeric lab sheets!)
        if korean_body_remaining and self.korean_rec is not None:
            r_full, r_num = self.korean_rec.recognize_batch_dual(
                [_get_clean_raw(i) for i in korean_body_remaining],
                batch_size=16,
            )
            for idx, fp, np_ in zip(korean_body_remaining, r_full, r_num):
                korean_cell_out[idx] = fp
                korean_num_out[idx] = np_

        # ---- Stage C: Direct PARSeq-Tiny Numeric Recognition + Selective 2-View Rescue ----
        parseq_primary_indices: list[int] = list(digits_only_indices)
        for c, c_indices in body_candidates_by_col.items():
            if c in numeric_cols:
                for idx in c_indices:
                    cell_state[idx] = "single_numeric"
                    parseq_primary_indices.append(idx)
            else:
                for idx in c_indices:
                    k_text, k_conf, _ = korean_cell_out.get(idx, ("", 0.0, []))
                    if extract_date_from_texts([k_text]):
                        continue
                    k_compact = k_text.replace(" ", "")
                    n_hangul = len(_HANGUL_RE.findall(k_compact))
                    if parse_numeric_value(k_compact) is not None or (n_hangul == 0 and k_conf < 0.75):
                        parseq_primary_indices.append(idx)

        parseq_out: dict[int, tuple[str, float, list[float]]] = {}
        if parseq_primary_indices:
            p1_crops = [_get_clean_whiten(i) for i in parseq_primary_indices]
            p1_preds = self._recognize_numeric_crops_batch(p1_crops, batch_size=32)
            for idx, pred in zip(parseq_primary_indices, p1_preds):
                parseq_out[idx] = pred

            # Selective 2-View TTA Rescue only on genuinely uncertain cells (< 0.84 or invalid numeric)
            uncertain: list[tuple[float, int]] = []
            for idx in parseq_primary_indices:
                p_txt, p_conf, p_ccs = parseq_out[idx]
                p_valid = parse_numeric_value(p_txt) is not None
                km_raw, km_conf, _ = korean_num_out.get(idx, ("", 0.0, []))
                km_txt = normalize_numeric_prediction(km_raw)
                if p_valid and p_txt and p_txt == km_txt:
                    parseq_out[idx] = (p_txt, max(p_conf, min(0.99, (p_conf + km_conf) * 0.52)), p_ccs)
                    continue
                if (not p_valid) or p_conf < 0.84:
                    uncertain.append((p_conf if p_valid else p_conf * 0.5, idx))
            uncertain.sort(key=lambda x: x[0])
            rescue_indices = [idx for _, idx in uncertain[:48]]

            if rescue_indices:
                p2_preds = self._recognize_numeric_crops_batch(
                    [_get_clean_raw(i) for i in rescue_indices],
                    batch_size=32,
                )
                for idx, (t2, c2, cc2) in zip(rescue_indices, p2_preds):
                    t1, c1, cc1 = parseq_out[idx]
                    tk_raw, ck, cck = korean_num_out.get(idx, ("", 0.0, []))
                    tk = normalize_numeric_prediction(tk_raw)
                    # Fine-tuned PARSeq(whiten)=1.20 & PARSeq(raw)=1.08 dominate; optional PP-OCRv5=0.25 tie-breaker
                    candidates = [
                        (t1, c1, cc1, 1.20),
                        (t2, c2, cc2, 1.08),
                        (tk, ck, cck[: len(tk)] if cck else [], 0.25),
                    ]
                    scores_by_txt: dict[str, float] = {}
                    best_meta: dict[str, tuple[float, list[float]]] = {}
                    for txt_c, cf_c, ccs_c, wt in candidates:
                        if not txt_c:
                            continue
                        valid_bonus = 0.18 if parse_numeric_value(txt_c) is not None else 0.0
                        scores_by_txt[txt_c] = scores_by_txt.get(txt_c, 0.0) + (cf_c + valid_bonus) * wt
                        if txt_c not in best_meta or cf_c > best_meta[txt_c][0]:
                            best_meta[txt_c] = (cf_c, ccs_c)

                    if scores_by_txt:
                        winner = max(scores_by_txt.items(), key=lambda kv: kv[1])[0]
                        w_conf, w_ccs = best_meta[winner]
                        if t1 and t1 == t2 == winner:
                            w_conf = max(c1, c2)
                        parseq_out[idx] = (winner, w_conf, w_ccs)

        # ---- Stage D: Assemble structured CellResults with arbitration ----
        cells: list[CellResult] = []
        low_conf_count = 0
        non_empty_conf_sum = 0.0
        non_empty_count = 0
        header_texts: list[str] = []

        for idx, reg in enumerate(regions):
            st = cell_state[idx]
            ib = inner_bboxes[idx]
            is_wide_merged = reg.col_span >= 3 or (reg.x2 - reg.x1) > (image.width * 0.28)
            is_header_row = reg.row <= header_row_limit or (reg.row_span >= 2 and reg.row <= header_row_limit)
            is_footer_note = reg.row >= max(3, grid_rows - 2) and reg.col_span >= max(4, grid_cols // 2)
            is_top_meta = reg.row == 0 and is_wide_merged

            text = ""
            conf = 1.0
            char_confs: list[float] = []
            ctype: CellType = "empty"
            extra_reason: str | None = None

            if st == "empty":
                text, conf, char_confs, ctype = "", 1.0, [], "empty"
            elif st == "arrow":
                text, conf, char_confs, ctype, extra_reason = "↓", 0.85, [0.85], "text", "vertical_arrow"
            elif st == "multiline":
                acc = multiline_acc.get(idx, {})
                line_strs: list[str] = []
                all_c: list[float] = []
                for l_idx in sorted(acc):
                    parts = [p[0] for p in acc[l_idx]]
                    for p in acc[l_idx]:
                        all_c.extend(p[1])
                    line_strs.append("  ".join(parts))
                text = "\n".join(line_strs)
                conf = float(np.mean(all_c)) if all_c else 0.0
                char_confs = all_c
                if is_top_meta or is_footer_note:
                    ctype = "metadata"
                elif extract_date_from_texts([text]):
                    ctype = "date"
                elif is_header_row or reg.row_span >= 2 or reg.col_span >= 2:
                    ctype = "header"
                else:
                    ctype = "text" if text else "empty"
            elif st == "single_numeric":
                text, conf, char_confs = parseq_out.get(idx, ("", 0.0, []))
                ctype = "number" if text else "empty"
            else:  # single_korean (+ numeric specialist for numeric_cols / ambiguous cells)
                k_text, k_conf, k_confs = korean_cell_out.get(idx, ("", 0.0, []))
                k_compact = k_text.replace(" ", "")
                k_num = parse_numeric_value(k_compact)

                if is_top_meta or is_footer_note:
                    text, conf, char_confs, ctype = k_text, k_conf, k_confs, "metadata"
                elif extract_date_from_texts([k_text]):
                    text, conf, char_confs, ctype = k_text, k_conf, k_confs, "date"
                elif is_header_row:
                    text, conf, char_confs, ctype = k_text, k_conf, k_confs, "header"
                elif idx in parseq_out:
                    p_text, p_conf, p_confs = parseq_out[idx]
                    p_num = parse_numeric_value(p_text)
                    if reg.col in numeric_cols:
                        # Strict numeric specialist owns confirmed numeric columns (no Korean garbage!)
                        if p_text:
                            text, conf, char_confs = p_text, p_conf, p_confs
                            ctype = "number"
                        elif k_num is not None:
                            text, conf, char_confs, ctype = k_compact, k_conf, k_confs, "number"
                        else:
                            text, conf, char_confs, ctype = "", 1.0, [], "empty"
                    else:
                        if k_num is not None and p_num is not None:
                            if k_compact == p_text:
                                text = k_compact
                                conf = max(k_conf, p_conf)
                                char_confs = k_confs if k_conf >= p_conf else p_confs
                            elif p_conf > k_conf + 0.04:
                                text, conf, char_confs = p_text, p_conf, p_confs
                            else:
                                text, conf, char_confs = k_compact, k_conf, k_confs
                            ctype = "number"
                        elif p_num is not None and len(_HANGUL_RE.findall(k_compact)) == 0:
                            text, conf, char_confs, ctype = p_text, p_conf, p_confs, "number"
                        elif k_num is not None:
                            text, conf, char_confs, ctype = k_compact, k_conf, k_confs, "number"
                        else:
                            text, conf, char_confs = k_text, k_conf, k_confs
                            ctype = "text" if text else "empty"
                else:
                    if k_num is not None:
                        text, conf, char_confs, ctype = k_compact, k_conf, k_confs, "number"
                    else:
                        text, conf, char_confs = k_text, k_conf, k_confs
                        ctype = "text" if text else "empty"

            numeric_val = parse_numeric_value(text) if ctype in ("number", "text") else None
            if ctype in ("header", "metadata", "date") and text:
                header_texts.append(text)

            review_reasons: list[str] = []
            if extra_reason:
                review_reasons.append(extra_reason)

            if ctype == "empty":
                needs_review = False
            elif ctype in ("header", "metadata"):
                header_thresh = min(threshold, 0.72)
                if conf < header_thresh:
                    review_reasons.append(f"low_confidence(<{int(round(header_thresh * 100))}%)")
                needs_review = len(review_reasons) > 0
            else:
                if not text:
                    review_reasons.append("empty_prediction")
                if conf < threshold:
                    review_reasons.append(f"low_confidence(<{int(round(threshold * 100))}%)")
                if mode == "digits_only" and text and numeric_val is None:
                    review_reasons.append("invalid_numeric_format")
                needs_review = len(review_reasons) > 0

            if needs_review:
                low_conf_count += 1
            if ctype != "empty":
                non_empty_conf_sum += conf
                non_empty_count += 1

            crop_b64 = (
                encode_crop_base64(image, ib)
                if (ctype != "empty" and (needs_review or include_all_crops))
                else None
            )

            is_ditto_cell = st == "arrow"
            is_trainable_cell = (ctype == "number") and (not is_ditto_cell)
            cells.append(
                CellResult(
                    cell_id=f"r{reg.row}_c{reg.col}_{idx}",
                    row=reg.row,
                    col=reg.col,
                    row_span=reg.row_span,
                    col_span=reg.col_span,
                    cell_type=ctype,
                    bbox=[reg.x1, reg.y1, reg.x2, reg.y2],
                    text=text,
                    numeric_value=numeric_val,
                    confidence=round(float(conf), 4),
                    char_confidences=[round(float(c), 4) for c in char_confs],
                    needs_review=needs_review,
                    review_reason=", ".join(review_reasons) if review_reasons else None,
                    crop_base64=crop_b64,
                    edited=False,
                    original_text=text,
                    is_ditto=is_ditto_cell,
                    trainable=is_trainable_cell,
                )
            )

        ditto_geo_by_id = {
            f"r{regions[idx].row}_c{regions[idx].col}_{idx}": geo
            for idx, geo in ditto_geo_by_idx.items()
        }
        resolve_vertical_ditto_arrows(cells, ditto_geo_by_id)
        apply_column_decimal_consistency([c for c in cells if not c.is_ditto])

        # Recompute summary metrics after column-level ditto & decimal passes
        low_conf_count = sum(1 for c in cells if c.needs_review)
        non_empty_confs = [c.confidence for c in cells if c.cell_type != "empty"]
        non_empty_conf_sum = float(sum(non_empty_confs))
        non_empty_count = len(non_empty_confs)

        detected_date = extract_date_from_texts(metadata_lines + header_texts)
        sheet_title_suggestion = suggest_sheet_title(metadata_lines, header_texts, detected_date)
        rows = max((c.row + c.row_span for c in cells), default=0)
        cols = max((c.col + c.col_span for c in cells), default=0)
        avg_conf = (non_empty_conf_sum / non_empty_count) if non_empty_count else 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RecognitionResponse(
            image_width=image.width,
            image_height=image.height,
            rows=rows,
            cols=cols,
            detector_used=detector_used,
            recognizer_architecture=self.recognizer_architecture,
            mode_used=mode,
            applied_rotation=applied_rotation,
            deskew_angle=deskew_angle,
            metadata_lines=metadata_lines,
            detected_date=detected_date,
            sheet_title_suggestion=sheet_title_suggestion,
            upright_image_base64=upright_b64,
            confidence_threshold=threshold,
            total_cells=len(cells),
            low_confidence_count=low_conf_count,
            average_confidence=round(avg_conf, 4),
            inference_ms=round(elapsed_ms, 2),
            cells=cells,
        )

    def _build_legacy_response(
        self,
        image: Image.Image,
        boxes: list[DetectedBox],
        detector_used: Literal["yolo11_onnx", "adaptive_table", "text_det_grid", "grid_fallback", "single_sequence"],
        mode: str,
        threshold: float,
        include_all_crops: bool,
        applied_rotation: int,
        deskew_angle: float,
        upright_b64: str | None,
        t0: float,
    ) -> RecognitionResponse:
        cells: list[CellResult] = []
        low_conf_count = 0
        conf_sum = 0.0

        for idx, box in enumerate(boxes):
            bbox = (box.x1, box.y1, box.x2, box.y2)
            text, conf, char_confs = self._recognize_cell_numeric(image, bbox)
            numeric_val = parse_numeric_value(text)

            review_reasons: list[str] = []
            if not text:
                review_reasons.append("empty_prediction")
            if conf < threshold:
                review_reasons.append(f"low_confidence(<{int(round(threshold * 100))}%)")
            if text and numeric_val is None:
                review_reasons.append("invalid_numeric_format")

            needs_review = len(review_reasons) > 0
            if needs_review:
                low_conf_count += 1
            conf_sum += conf

            crop_b64 = encode_crop_base64(image, bbox) if (needs_review or include_all_crops) else None

            cells.append(
                CellResult(
                    cell_id=f"r{box.row}_c{box.col}_{idx}",
                    row=box.row,
                    col=box.col,
                    row_span=1,
                    col_span=1,
                    cell_type="number",
                    bbox=[box.x1, box.y1, box.x2, box.y2],
                    text=text,
                    numeric_value=numeric_val,
                    confidence=round(conf, 4),
                    char_confidences=[round(c, 4) for c in char_confs],
                    needs_review=needs_review,
                    review_reason=", ".join(review_reasons) if review_reasons else None,
                    crop_base64=crop_b64,
                    edited=False,
                    original_text=text,
                )
            )

        rows = max((c.row for c in cells), default=-1) + 1
        cols = max((c.col for c in cells), default=-1) + 1
        avg_conf = (conf_sum / len(cells)) if cells else 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RecognitionResponse(
            image_width=image.width,
            image_height=image.height,
            rows=rows,
            cols=cols,
            detector_used=detector_used,
            recognizer_architecture=self.recognizer_architecture,
            mode_used=mode,
            applied_rotation=applied_rotation,
            deskew_angle=deskew_angle,
            metadata_lines=[],
            detected_date=None,
            sheet_title_suggestion=None,
            upright_image_base64=upright_b64,
            confidence_threshold=threshold,
            total_cells=len(cells),
            low_confidence_count=low_conf_count,
            average_confidence=round(avg_conf, 4),
            inference_ms=round(elapsed_ms, 2),
            cells=cells,
        )
