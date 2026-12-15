"""CPU-only PaddleOCR ONNX wrappers (Doc Orientation, DBNet Text Detection, Korean PP-OCRv5 Rec).

Runs strictly on `onnxruntime` (CPUExecutionProvider) + Pillow + NumPy.
Zero PaddlePaddle, PyTorch, or OpenCV dependencies.
Supports dynamic width-bucketed batching for fast CPU inference on 400+ cell lab datasheets.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.charset import ALLOWED_CHAR_SET, softmax


def _create_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    cpu_cnt = os.cpu_count() or 1
    env_threads = os.getenv("ORT_INTRA_OP_THREADS")
    opts.intra_op_num_threads = int(env_threads) if (env_threads and env_threads.isdigit()) else min(2, max(1, cpu_cnt))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class DocOrientationClassifier:
    """PP-LCNet_x1_0_doc_ori (0°/90°/180°/270°) with 4-view consensus scoring."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    _ANGLES = (0, 90, 180, 270)

    def __init__(self, model_path: Path) -> None:
        self.session = _create_cpu_session(model_path)
        self.input_name = self.session.get_inputs()[0].name

    def detect_upright_ccw_degrees(self, image: Image.Image) -> tuple[int, float]:
        """Return (ccw_degrees_to_rotate_upright, confidence_0_to_1) using 4-view consensus."""
        rgb = image.convert("RGB")
        batch: list[np.ndarray] = []
        for deg in self._ANGLES:
            rot = rgb.rotate(deg, expand=True) if deg else rgb
            resized = rot.resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            x = (arr[:, :, ::-1].transpose(2, 0, 1) - self._MEAN) / self._STD
            batch.append(x)

        out = self.session.run(None, {self.input_name: np.stack(batch, axis=0)})[0]
        if np.min(out) < 0.0 or abs(float(np.sum(out[0])) - 1.0) > 0.05:
            probs = softmax(out, axis=-1)
        else:
            probs = out

        scores = [sum(float(probs[j, (k - j) % 4]) for j in range(4)) for k in range(4)]
        best_k = int(np.argmax(scores))
        return self._ANGLES[best_k], round(scores[best_k] / 4.0, 4)


class DBNetTextDetector:
    """ch_PP-OCRv5_mobile_det ONNX text-line detector with pure-NumPy connected components."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: Path, target_long_side: int = 704, thresh: float = 0.28) -> None:
        self.session = _create_cpu_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.target_long_side = target_long_side
        self.thresh = thresh

    def detect_boxes(self, image: Image.Image) -> list[tuple[int, int, int, int]]:
        """Return list of (x1, y1, x2, y2) text-line boxes sorted top-to-bottom, left-to-right."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        if w < 16 or h < 16:
            return []

        # Allow modest upscaling (up to 1.8x) for low-res screenshots so small Korean titles are detected
        long_side = float(max(w, h))
        scale = min(1.8, self.target_long_side / long_side)
        rw = max(32, int(round((w * scale) / 32.0)) * 32)
        rh = max(32, int(round((h * scale) / 32.0)) * 32)
        resample = Image.Resampling.BICUBIC if scale > 1.0 else Image.Resampling.BILINEAR
        resized = rgb.resize((rw, rh), resample)

        arr = np.asarray(resized, dtype=np.float32) / 255.0
        x = ((arr[:, :, ::-1] - self._MEAN) / self._STD).transpose(2, 0, 1)[None, :, :, :]

        prob_map = self.session.run(None, {self.input_name: x})[0][0, 0]  # (rh, rw)
        mask = prob_map > self.thresh
        if not np.any(mask):
            return []

        visited = np.zeros_like(mask, dtype=bool)
        ys, xs = np.where(mask)
        boxes: list[tuple[int, int, int, int]] = []
        sx_ratio = w / float(rw)
        sy_ratio = h / float(rh)

        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = True
            min_x = max_x = sx
            min_y = max_y = sy
            area = 0
            while stack:
                cy, cx = stack.pop()
                area += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                    visited[cy - 1, cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < rh and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                    visited[cy + 1, cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                    visited[cy, cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < rw and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                    visited[cy, cx + 1] = True
                    stack.append((cy, cx + 1))

            if area < 16:
                continue

            bh = max_y - min_y + 1
            pad_y = max(2, int(round(bh * 0.36)))
            pad_x = max(3, int(round(bh * 0.40)))
            x1 = int(round(max(0, min_x - pad_x) * sx_ratio))
            y1 = int(round(max(0, min_y - pad_y) * sy_ratio))
            x2 = int(round(min(rw, max_x + pad_x) * sx_ratio))
            y2 = int(round(min(rh, max_y + pad_y) * sy_ratio))
            if (x2 - x1) >= 6 and (y2 - y1) >= 5:
                boxes.append((x1, y1, x2, y2))

        boxes.sort(key=lambda b: (b[1], b[0]))
        return boxes


class KoreanPPOCRRecognizer:
    """korean_PP-OCRv5_mobile_rec ONNX recognizer (Korean + English + Dates + Numbers)."""

    def __init__(self, model_path: Path, dict_path: Path) -> None:
        self.session = _create_cpu_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        inp_shape = self.session.get_inputs()[0].shape
        self.input_height = int(inp_shape[2]) if isinstance(inp_shape[2], int) else 48

        raw_chars = dict_path.read_text(encoding="utf-8").splitlines()
        out_shape = self.session.get_outputs()[0].shape
        num_classes = int(out_shape[-1]) if isinstance(out_shape[-1], int) else (len(raw_chars) + 2)

        vocab = [""] + raw_chars
        while len(vocab) < num_classes:
            vocab.append(" ")
        self.vocab = vocab

        keep_ids = [0] + [i for i, ch in enumerate(self.vocab) if i > 0 and ch in ALLOWED_CHAR_SET]
        self._numeric_mask = np.zeros(len(self.vocab), dtype=bool)
        self._numeric_mask[keep_ids] = True

    def _preprocess_crop(self, crop: Image.Image) -> tuple[np.ndarray, int] | None:
        rgb = crop.convert("RGB")
        w, h = rgb.size
        if w < 3 or h < 3:
            return None
        th = self.input_height
        tw = max(16, min(640, int(round(w * (th / float(h))))))
        resample = Image.Resampling.BICUBIC if h < th else Image.Resampling.BILINEAR
        resized = rgb.resize((tw, th), resample)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        # BGR normalized to [-1, 1] -> (3, th, tw)
        x = ((arr[:, :, ::-1] - 0.5) / 0.5).transpose(2, 0, 1)
        return x, tw

    def _decode_logits(self, out: np.ndarray, numeric_only: bool = False) -> tuple[str, float, list[float]]:
        if np.min(out) < 0.0 or abs(float(np.sum(out[0])) - 1.0) > 0.05:
            probs = softmax(out, axis=-1)
        else:
            probs = out

        if numeric_only:
            masked = np.where(self._numeric_mask[None, :], probs, 0.0)
            probs = masked / (np.sum(masked, axis=-1, keepdims=True) + 1e-12)

        ids = np.argmax(probs, axis=-1).tolist()
        scores = np.max(probs, axis=-1).tolist()

        chars: list[str] = []
        confs: list[float] = []
        prev = 0
        run_scores: list[float] = []

        def _flush(idx: int, scs: list[float]) -> None:
            if idx != 0 and idx < len(self.vocab) and scs:
                chars.append(self.vocab[idx])
                confs.append(float(max(scs)))

        for idx, sc in zip(ids, scores):
            if idx == prev:
                if idx != 0:
                    run_scores.append(sc)
            else:
                _flush(prev, run_scores)
                prev = idx
                run_scores = [sc] if idx != 0 else []
        _flush(prev, run_scores)

        text = "".join(chars).strip()
        if not text or not confs:
            return "", 0.0, []
        conf = float(np.mean(confs))
        return text, conf, confs

    def recognize(self, crop: Image.Image, numeric_only: bool = False) -> tuple[str, float, list[float]]:
        """Recognize single text line crop -> (text, confidence, per_char_confidences)."""
        prep = self._preprocess_crop(crop)
        if prep is None:
            return "", 0.0, []
        x, _ = prep
        out = self.session.run(None, {self.input_name: x[None, :, :, :]})[0][0]
        return self._decode_logits(out, numeric_only=numeric_only)

    @staticmethod
    def _split_width_chunks(
        prepared: list[tuple[int, np.ndarray, int]],
        batch_size: int,
        max_ratio: float = 1.65,
    ) -> list[list[tuple[int, np.ndarray, int]]]:
        """Group width-sorted crops into mini-batches without padding narrow labels to a single wide banner."""
        chunks: list[list[tuple[int, np.ndarray, int]]] = []
        cur: list[tuple[int, np.ndarray, int]] = []
        for item in prepared:
            if cur and (len(cur) >= batch_size or item[2] > max(cur[0][2] * max_ratio, cur[0][2] + 64)):
                chunks.append(cur)
                cur = []
            cur.append(item)
        if cur:
            chunks.append(cur)
        return chunks

    def recognize_batch(
        self,
        crops: list[Image.Image],
        batch_size: int = 16,
        numeric_only: bool = False,
    ) -> list[tuple[str, float, list[float]]]:
        """Width-sorted adaptive-bucketed batched CPU inference for dramatically lower latency."""
        n = len(crops)
        results: list[tuple[str, float, list[float]]] = [("", 0.0, [])] * n
        prepared: list[tuple[int, np.ndarray, int]] = []
        for i, crop in enumerate(crops):
            prep = self._preprocess_crop(crop)
            if prep is not None:
                prepared.append((i, prep[0], prep[1]))

        if not prepared:
            return results

        # Sort by target width so each mini-batch has minimal right-padding waste
        prepared.sort(key=lambda item: item[2])
        th = self.input_height

        for chunk in self._split_width_chunks(prepared, batch_size):
            max_w = max(item[2] for item in chunk)
            # Round up to multiple of 8 for SIMD alignment
            pad_w = max(16, ((max_w + 7) // 8) * 8)
            batch_tensor = np.zeros((len(chunk), 3, th, pad_w), dtype=np.float32)

            for b_idx, (_, x, tw) in enumerate(chunk):
                batch_tensor[b_idx, :, :, :tw] = x
                if tw < pad_w:
                    # Pad right side with rightmost column median (clean paper background, not harsh black)
                    edge_val = np.median(x[:, :, max(0, tw - 3) : tw], axis=(1, 2), keepdims=True)
                    batch_tensor[b_idx, :, :, tw:] = edge_val

            outs = self.session.run(None, {self.input_name: batch_tensor})[0]
            for b_idx, (orig_idx, _, tw) in enumerate(chunk):
                # Slice valid timesteps proportional to unpadded width (+2 safety margin prevents clipping last digit)
                total_t = outs.shape[1]
                valid_t = max(1, min(total_t, int(np.ceil(total_t * (tw / float(pad_w)))) + 2))
                results[orig_idx] = self._decode_logits(outs[b_idx, :valid_t, :], numeric_only=numeric_only)

        return results

    def recognize_batch_dual(
        self,
        crops: list[Image.Image],
        batch_size: int = 16,
    ) -> tuple[list[tuple[str, float, list[float]]], list[tuple[str, float, list[float]]]]:
        """Run ONNX ONCE and decode both full-vocabulary text AND strict numeric-masked text."""
        n = len(crops)
        full_results: list[tuple[str, float, list[float]]] = [("", 0.0, [])] * n
        num_results: list[tuple[str, float, list[float]]] = [("", 0.0, [])] * n
        prepared: list[tuple[int, np.ndarray, int]] = []
        for i, crop in enumerate(crops):
            prep = self._preprocess_crop(crop)
            if prep is not None:
                prepared.append((i, prep[0], prep[1]))

        if not prepared:
            return full_results, num_results

        prepared.sort(key=lambda item: item[2])
        th = self.input_height

        for chunk in self._split_width_chunks(prepared, batch_size):
            max_w = max(item[2] for item in chunk)
            pad_w = max(16, ((max_w + 7) // 8) * 8)
            batch_tensor = np.zeros((len(chunk), 3, th, pad_w), dtype=np.float32)

            for b_idx, (_, x, tw) in enumerate(chunk):
                batch_tensor[b_idx, :, :, :tw] = x
                if tw < pad_w:
                    edge_val = np.median(x[:, :, max(0, tw - 3) : tw], axis=(1, 2), keepdims=True)
                    batch_tensor[b_idx, :, :, tw:] = edge_val

            outs = self.session.run(None, {self.input_name: batch_tensor})[0]
            for b_idx, (orig_idx, _, tw) in enumerate(chunk):
                total_t = outs.shape[1]
                valid_t = max(1, min(total_t, int(np.ceil(total_t * (tw / float(pad_w)))) + 2))
                sliced = outs[b_idx, :valid_t, :]
                full_results[orig_idx] = self._decode_logits(sliced, numeric_only=False)
                num_results[orig_idx] = self._decode_logits(sliced, numeric_only=True)

        return full_results, num_results
