"""CPU-only ONNX Runtime Inference Engine (YOLO11 detector + DigitCRNN/PARSeq recognizer).

Strictly enforces:
  - `CPUExecutionProvider` only (zero GPU / PyTorch / TensorFlow dependency)
  - Output character dictionary restricted to `0123456789.,-`
  - Confidence threshold flagging (`< 0.95` default) for Active Learning review
"""

from __future__ import annotations

import json
from pathlib import Path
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
from app.preprocessing import (
    DetectedBox,
    cluster_boxes_to_grid,
    crop_cell_for_recognizer,
    detect_single_sequence_box,
    detect_table_cells_grid_fallback,
    encode_crop_base64,
    letterbox_for_yolo,
)
from app.schemas import CellResult, RecognitionResponse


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
    # Cloud Run free tier uses 1 vCPU; 1-2 intra-op threads avoid thread contention
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class LabDigitOCREngine:
    """Manages ONNX Runtime CPU sessions and full image -> structured table inference."""

    def __init__(self, model_dir: Path, confidence_threshold: float = 0.95, max_cells: int = 300) -> None:
        self.model_dir = model_dir
        self.confidence_threshold = confidence_threshold
        self.max_cells = max_cells

        self.meta: dict = {}
        self.detector_session: ort.InferenceSession | None = None
        self.recognizer_session: ort.InferenceSession | None = None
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

    @property
    def detector_loaded(self) -> bool:
        return self.detector_session is not None

    @property
    def recognizer_loaded(self) -> bool:
        return self.recognizer_session is not None

    @property
    def recognizer_architecture(self) -> str:
        return str(self.meta.get("recognizer", {}).get("architecture", "crnn_ctc"))

    def _run_yolo11_detector(self, image: Image.Image) -> list[DetectedBox]:
        assert self.detector_session is not None
        det_meta = self.meta.get("detector", {})
        input_h, input_w = det_meta.get("input_size", [640, 640])
        conf_thresh = float(det_meta.get("conf_threshold", 0.35))
        iou_thresh = float(det_meta.get("iou_threshold", 0.45))

        tensor, scale, pad_x, pad_y = letterbox_for_yolo(image, (input_h, input_w))
        input_name = self.detector_session.get_inputs()[0].name
        raw_out = self.detector_session.run(None, {input_name: tensor})[0]

        # Standard YOLO11 ONNX output shape is (1, 4 + num_classes, N) -> transpose to (N, 4 + C)
        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim != 2:
            return []
        expected_channels = 4 + max(1, len(det_meta.get("classes", ["number_cell"])))
        if preds.shape[0] == expected_channels and preds.shape[1] != expected_channels:
            preds = preds.T  # (4 + C, N) -> (N, 4 + C)
        elif preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
            preds = preds.T  # fallback for multi-class YOLO exports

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

    def _recognize_cell(self, image: Image.Image, bbox: tuple[int, int, int, int]) -> tuple[str, float, list[float]]:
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

    def recognize_image(
        self,
        image: Image.Image,
        mode: Literal["table", "single_sequence", "grid"] = "table",
        confidence_threshold: float | None = None,
        include_all_crops: bool = True,
    ) -> RecognitionResponse:
        if not self.recognizer_loaded:
            raise ModelNotReadyError(
                f"recognizer.onnx not found in '{self.model_dir}'. "
                "Complete Stage 1 training/export (training/train_recognizer.py or export_parseq_onnx.py) "
                "and copy recognizer.onnx + model_meta.json into backend/models/."
            )

        t0 = time.perf_counter()
        threshold = confidence_threshold if confidence_threshold is not None else self.confidence_threshold

        detector_used: Literal["yolo11_onnx", "grid_fallback", "single_sequence"]
        if mode == "single_sequence":
            boxes = detect_single_sequence_box(image)
            detector_used = "single_sequence"
        elif mode == "grid" or not self.detector_loaded:
            boxes = detect_table_cells_grid_fallback(image, max_cells=self.max_cells)
            detector_used = "grid_fallback"
        else:
            boxes = self._run_yolo11_detector(image)
            if not boxes:
                # Graceful fallback to grid splitter if YOLO finds no boxes
                boxes = detect_table_cells_grid_fallback(image, max_cells=self.max_cells)
                detector_used = "grid_fallback"
            else:
                detector_used = "yolo11_onnx"

        cells: list[CellResult] = []
        low_conf_count = 0
        conf_sum = 0.0

        for idx, box in enumerate(boxes):
            bbox = (box.x1, box.y1, box.x2, box.y2)
            text, conf, char_confs = self._recognize_cell(image, bbox)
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

            # Attach compact base64 crop for Active Learning review/correction
            crop_b64 = encode_crop_base64(image, bbox) if (needs_review or include_all_crops) else None

            cells.append(
                CellResult(
                    cell_id=f"r{box.row}_c{box.col}_{idx}",
                    row=box.row,
                    col=box.col,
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
            confidence_threshold=threshold,
            total_cells=len(cells),
            low_confidence_count=low_conf_count,
            average_confidence=round(avg_conf, 4),
            inference_ms=round(elapsed_ms, 2),
            cells=cells,
        )
