"""Pure Pillow + NumPy image preprocessing, grid detection, and row/col clustering.

Deliberately avoids OpenCV to keep the Cloud Run Docker image well below 0.5 GB.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io

import numpy as np
from PIL import Image, ImageOps

# Guard against decompression bombs on user uploads
Image.MAX_IMAGE_PIXELS = 40_000_000


@dataclass
class DetectedBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0
    row: int = 0
    col: int = 0


def load_image_from_bytes(raw: bytes) -> Image.Image:
    """Safely load and EXIF-orient an uploaded image via Pillow."""
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        oriented = ImageOps.exif_transpose(im)
        return oriented.convert("RGB")


def letterbox_for_yolo(
    image: Image.Image,
    target_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved + gray padding to YOLO11 NCHW float32 [0, 1]."""
    target_h, target_w = target_size
    orig_w, orig_h = image.size
    scale = min(target_w / max(orig_w, 1), target_h / max(orig_h, 1))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    canvas = Image.new("RGB", (target_w, target_h), color=(114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, :, :, :]  # (1, 3, H, W)
    return tensor, scale, pad_x, pad_y


def _merge_1d_runs(indices: np.ndarray, min_gap: int = 10) -> list[int]:
    """Collapse contiguous line pixel runs into line center positions."""
    if len(indices) == 0:
        return []
    centers: list[int] = []
    start = int(indices[0])
    prev = int(indices[0])
    for v in indices[1:].tolist():
        if v - prev > min_gap:
            centers.append((start + prev) // 2)
            start = v
        prev = v
    centers.append((start + prev) // 2)
    return centers


def _trim_ink_bounds(gray_crop: np.ndarray, pad: int = 4) -> tuple[int, int, int, int] | None:
    """Find tight ink bounding box inside a cell crop; return None if empty."""
    h, w = gray_crop.shape
    if h < 4 or w < 4:
        return None
    # Adaptive local threshold relative to cell background
    bg = float(np.percentile(gray_crop, 85))
    thresh = min(200.0, bg - 32.0)
    mask = gray_crop < thresh
    ink_ratio = float(mask.mean())
    if ink_ratio < 0.004 or ink_ratio > 0.85:
        return None

    ys, xs = np.where(mask)
    if len(xs) < 6:
        return None
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    y2 = min(h, int(ys.max()) + pad + 1)
    if (x2 - x1) < 4 or (y2 - y1) < 6:
        return None
    return x1, y1, x2, y2


def detect_table_cells_grid_fallback(image: Image.Image, max_cells: int = 300) -> list[DetectedBox]:
    """Detect ruled lab table cells via pure-NumPy projection profiles (fallback when YOLO11 is absent)."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    bg = float(np.percentile(gray, 90))
    dark = gray < min(210.0, bg - 35.0)

    # Identify long horizontal and vertical grid lines
    row_density = dark.mean(axis=1)
    col_density = dark.mean(axis=0)

    h_lines = _merge_1d_runs(np.where(row_density > 0.40)[0], min_gap=max(12, h // 40))
    v_lines = _merge_1d_runs(np.where(col_density > 0.40)[0], min_gap=max(12, w // 40))

    if len(h_lines) < 2 or len(v_lines) < 2:
        # No full table borders found -> fall back to single full-image ink crop
        return detect_single_sequence_box(image)

    boxes: list[DetectedBox] = []
    for r in range(len(h_lines) - 1):
        y_top, y_bot = h_lines[r], h_lines[r + 1]
        if (y_bot - y_top) < 14:
            continue
        for c in range(len(v_lines) - 1):
            x_left, x_right = v_lines[c], v_lines[c + 1]
            if (x_right - x_left) < 14:
                continue
            # Inset to strip border lines
            inset_x = max(3, int((x_right - x_left) * 0.05))
            inset_y = max(3, int((y_bot - y_top) * 0.08))
            cx1 = min(x_right - 1, x_left + inset_x)
            cy1 = min(y_bot - 1, y_top + inset_y)
            cx2 = max(cx1 + 1, x_right - inset_x)
            cy2 = max(cy1 + 1, y_bot - inset_y)

            cell_gray = gray[cy1:cy2, cx1:cx2]
            ink_box = _trim_ink_bounds(cell_gray, pad=4)
            if ink_box is None:
                continue
            ix1, iy1, ix2, iy2 = ink_box
            boxes.append(
                DetectedBox(
                    x1=cx1 + ix1,
                    y1=cy1 + iy1,
                    x2=cx1 + ix2,
                    y2=cy1 + iy2,
                    score=1.0,
                    row=r,
                    col=c,
                )
            )
            if len(boxes) >= max_cells:
                return boxes

    return boxes


def detect_single_sequence_box(image: Image.Image) -> list[DetectedBox]:
    """Trim whitespace around a single handwritten numeric sequence image."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    ink = _trim_ink_bounds(gray, pad=8)
    if ink is None:
        return [DetectedBox(x1=0, y1=0, x2=w, y2=h, score=1.0, row=0, col=0)]
    x1, y1, x2, y2 = ink
    return [DetectedBox(x1=x1, y1=y1, x2=x2, y2=y2, score=1.0, row=0, col=0)]


def cluster_boxes_to_grid(boxes: list[DetectedBox]) -> list[DetectedBox]:
    """Assign clean (row, col) table coordinates to arbitrary YOLO11 bounding boxes.

    Uses adaptive median box height for row grouping and 1D column center clustering
    so sparse cells in a lab table still align to their true columns in Excel.
    """
    if not boxes:
        return []

    heights = [max(1, b.y2 - b.y1) for b in boxes]
    median_h = float(np.median(heights))
    row_tol = max(10.0, median_h * 0.6)

    # 1. Group into rows by y-center
    sorted_by_y = sorted(boxes, key=lambda b: (b.y1 + b.y2) * 0.5)
    rows_grouped: list[list[DetectedBox]] = []
    row_centers: list[float] = []

    for box in sorted_by_y:
        yc = (box.y1 + box.y2) * 0.5
        if not rows_grouped or abs(yc - row_centers[-1]) > row_tol:
            rows_grouped.append([box])
            row_centers.append(yc)
        else:
            rows_grouped[-1].append(box)
            row_centers[-1] = float(np.mean([(b.y1 + b.y2) * 0.5 for b in rows_grouped[-1]]))

    # 2. Discover global column centers across all rows
    widths = [max(1, b.x2 - b.x1) for b in boxes]
    median_w = float(np.median(widths))
    col_tol = max(18.0, median_w * 0.65)

    all_xcs = sorted((b.x1 + b.x2) * 0.5 for b in boxes)
    col_clusters: list[list[float]] = []
    for xc in all_xcs:
        if not col_clusters or abs(xc - float(np.mean(col_clusters[-1]))) > col_tol:
            col_clusters.append([xc])
        else:
            col_clusters[-1].append(xc)
    col_centers = [float(np.mean(cluster)) for cluster in col_clusters]

    # 3. Map each box to its nearest (row, col) while resolving rare same-cell collisions
    assigned: list[DetectedBox] = []
    for r_idx, row_boxes in enumerate(rows_grouped):
        row_boxes_sorted = sorted(row_boxes, key=lambda b: (b.x1 + b.x2) * 0.5)
        used_cols: set[int] = set()
        for box in row_boxes_sorted:
            xc = (box.x1 + box.x2) * 0.5
            best_c = int(np.argmin([abs(xc - cc) for cc in col_centers]))
            while best_c in used_cols:
                best_c += 1
            used_cols.add(best_c)
            assigned.append(
                DetectedBox(
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                    score=box.score,
                    row=r_idx,
                    col=best_c,
                )
            )

    assigned.sort(key=lambda b: (b.row, b.col))
    return assigned


def crop_image_to_recognizer_tensor(
    crop: Image.Image,
    input_size: tuple[int, int] = (32, 128),
    channels: int = 1,
) -> np.ndarray:
    """Convert an already-cropped (and optionally border-stripped/whitened) PIL image to (1, C, H, W) [-1, 1]."""
    h, w = input_size
    if channels == 1:
        gray = crop.convert("L")
        orig_w, orig_h = gray.size
        scale = min(w / max(orig_w, 1), h / max(orig_h, 1))
        new_w = max(1, min(w, int(round(orig_w * scale))))
        new_h = max(1, min(h, int(round(orig_h * scale))))
        resized = gray.resize((new_w, new_h), Image.Resampling.BILINEAR)

        bg_median = int(np.median(np.asarray(resized)))
        canvas = Image.new("L", (w, h), color=bg_median)
        canvas.paste(resized, (0, (h - new_h) // 2))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return arr[None, None, :, :]

    # RGB path (e.g., PARSeq 3x32x128 trained with direct resize; BICUBIC preserves faint decimal points)
    rgb = crop.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))[None, :, :, :]


def crop_cell_for_recognizer(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    input_size: tuple[int, int] = (32, 128),
    channels: int = 1,
) -> np.ndarray:
    """Crop cell ROI and preprocess to exact Stage 1 training tensor format (1, C, H, W) in [-1, 1]."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, image.width - 1))
    y1 = max(0, min(y1, image.height - 1))
    x2 = max(x1 + 1, min(x2, image.width))
    y2 = max(y1 + 1, min(y2, image.height))

    crop = image.crop((x1, y1, x2, y2))
    return crop_image_to_recognizer_tensor(crop, input_size=input_size, channels=channels)


def encode_crop_base64(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    max_width: int = 160,
) -> str:
    """Encode cropped cell image as compact base64 PNG data URI for UI review & Active Learning."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, image.width - 1))
    y1 = max(0, min(y1, image.height - 1))
    x2 = max(x1 + 1, min(x2, image.width))
    y2 = max(y1 + 1, min(y2, image.height))

    crop = image.crop((x1, y1, x2, y2)).convert("L")
    if crop.width > max_width:
        scale = max_width / crop.width
        crop = crop.resize((max_width, max(16, int(round(crop.height * scale)))), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    crop.save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
