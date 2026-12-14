"""Adaptive table grid detection with merged-cell recovery, deskew, and metadata parsing.

Pure Pillow + NumPy implementation (zero OpenCV dependency to stay < 0.5 GB on Cloud Run).
Handles real-world lab datasheets with gray-shaded columns, uneven lighting, scanner edges,
hand-drawn vertical arrows, and merged multi-row/multi-column headers.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from PIL import Image


@dataclass
class TableCellRegion:
    row: int
    col: int
    row_span: int
    col_span: int
    x1: int
    y1: int
    x2: int
    y2: int


DATE_PATTERNS = [
    re.compile(r"(20\d{2})\s*[.,\-/년]\s*(\d{1,2})\s*[.,\-/월]\s*(\d{1,2})\s*[.,일]?"),
    re.compile(r"(20\d{2})\s*[.,\-/년]?\s*(\d{2})(\d{2})\b"),
    re.compile(r"(\d{2})\s*[.\-/]\s*(\d{1,2})\s*[.\-/]\s*(\d{1,2})"),
]


def box_mean_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast O(H*W) 1D moving average using cumulative sums."""
    r = max(1, int(radius))
    if axis == 1:
        padded = np.pad(arr, ((0, 0), (r, r)), mode="edge")
        cs = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1)
        return (cs[:, 2 * r + 1 :] - cs[:, : -2 * r - 1]) / float(2 * r + 1)
    padded = np.pad(arr, ((r, r), (0, 0)), mode="edge")
    cs = np.cumsum(np.pad(padded, ((1, 0), (0, 0))), axis=0)
    return (cs[2 * r + 1 :, :] - cs[: -2 * r - 1, :]) / float(2 * r + 1)


def fine_deskew(image: Image.Image) -> tuple[Image.Image, float]:
    """Correct slight scan/camera tilt (-3.0..+3.0 deg) by maximizing grid-line projection variance."""
    gray_small = image.convert("L")
    scale = min(1.0, 640.0 / max(1, max(gray_small.size)))
    if scale < 1.0:
        gray_small = gray_small.resize(
            (max(16, int(gray_small.width * scale)), max(16, int(gray_small.height * scale))),
            Image.Resampling.BILINEAR,
        )

    best_ang = 0.0
    best_var = -1.0
    for ang in np.linspace(-3.0, 3.0, 25):
        rot = gray_small.rotate(float(ang), resample=Image.Resampling.BILINEAR, fillcolor=250)
        arr = np.asarray(rot, dtype=np.float32)
        resp = np.maximum(0.0, box_mean_1d(arr, 10, axis=0) - arr)
        var = float(np.var(resp.mean(axis=1)))
        if var > best_var:
            best_var = var
            best_ang = float(ang)

    if abs(best_ang) >= 0.25:
        bg = int(np.median(np.asarray(image.convert("L"))))
        corrected = image.rotate(best_ang, resample=Image.Resampling.BICUBIC, fillcolor=(bg, bg, bg))
        return corrected, round(best_ang, 2)
    return image, 0.0


def _filter_long_runs(mask: np.ndarray, min_len: int, axis: int) -> np.ndarray:
    """Retain contiguous True runs of length >= min_len along axis (1=horizontal, 0=vertical)."""
    work = mask if axis == 1 else mask.T
    out = np.zeros_like(work, dtype=bool)
    for i in range(work.shape[0]):
        row = work[i]
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends):
            if (e - s) >= min_len:
                out[i, s:e] = True
    return out if axis == 1 else out.T


def _merge_peaks(indices: np.ndarray, min_gap: int = 6) -> list[int]:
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


def _max_contiguous_true_ratio(vec: np.ndarray) -> float:
    """Longest contiguous True run divided by length (rejects scattered text strokes)."""
    n = len(vec)
    if n == 0 or not np.any(vec):
        return 0.0
    padded = np.concatenate(([False], vec, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    if len(starts) == 0:
        return 0.0
    return float(np.max(ends - starts)) / float(n)


def detect_adaptive_table_with_merges(
    image: Image.Image,
    max_cells: int = 800,
) -> tuple[list[TableCellRegion], list[int] | None, tuple[int, int]]:
    """Detect ruled lab tables under uneven lighting & gray cell shading, preserving merged cells.

    Returns:
        (cells, table_bbox_xyxy_or_None, (n_rows, n_cols))
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 40 or w < 40:
        return [], None, (0, 0)

    # 1. Strip near-black outer scanner borders so they do not pollute grid detection
    col_med = np.median(gray, axis=0)
    row_med = np.median(gray, axis=1)
    vx = np.where(col_med > 55)[0]
    vy = np.where(row_med > 55)[0]
    ox1, ox2 = (int(vx[0]), int(vx[-1]) + 1) if len(vx) else (0, w)
    oy1, oy2 = (int(vy[0]), int(vy[-1]) + 1) if len(vy) else (0, h)
    if (ox2 - ox1) < 40 or (oy2 - oy1) < 40:
        ox1, oy1, ox2, oy2 = 0, 0, w, h

    sub = gray[oy1:oy2, ox1:ox2]
    sh, sw = sub.shape

    # 2. Local adaptive high-pass filtering (cancels gray column shading and phone shadows)
    h_resp = box_mean_1d(sub, radius=max(8, sh // 45), axis=0) - sub
    v_resp = box_mean_1d(sub, radius=max(8, sw // 45), axis=1) - sub

    h_raw = h_resp > 13.0
    v_raw = v_resp > 13.0

    # Bridge 1px gaps caused by JPEG compression or slight tilt
    hb = h_raw.copy()
    hb[:, 1:] |= h_raw[:, :-1]
    hb[:, :-1] |= h_raw[:, 1:]
    vb = v_raw.copy()
    vb[1:, :] |= v_raw[:-1, :]
    vb[:-1, :] |= v_raw[1:, :]

    h_mask = _filter_long_runs(hb, min_len=max(24, sw // 18), axis=1)
    v_mask = _filter_long_runs(vb, min_len=max(20, sh // 18), axis=0)

    # Ignore 4px image-frame artifacts at extreme edges
    edge_y = max(3, min(6, sh // 90))
    edge_x = max(3, min(6, sw // 90))

    h_proj = h_mask.mean(axis=1)
    v_proj = v_mask.mean(axis=0)
    h_proj[:edge_y] = 0.0
    h_proj[sh - edge_y :] = 0.0
    v_proj[:edge_x] = 0.0
    v_proj[sw - edge_x :] = 0.0

    h_lines_rel = _merge_peaks(np.where(h_proj > 0.25)[0], min_gap=max(6, sh // 55))
    v_lines_rel = _merge_peaks(np.where(v_proj > 0.22)[0], min_gap=max(5, sw // 75))

    if len(h_lines_rel) < 2 or len(v_lines_rel) < 2:
        return [], None, (0, 0)

    ty1, ty2 = h_lines_rel[0], h_lines_rel[-1]
    tx1, tx2 = v_lines_rel[0], v_lines_rel[-1]
    if (ty2 - ty1) < 30 or (tx2 - tx1) < 30:
        return [], None, (0, 0)

    # 3. Re-project strictly inside the table bounds for sharper sub-column/sub-row discovery
    h_in = h_mask[ty1 : ty2 + 1, tx1 : tx2 + 1]
    v_in = v_mask[ty1 : ty2 + 1, tx1 : tx2 + 1]
    h_lines_rel = [
        ty1 + y for y in _merge_peaks(np.where(h_in.mean(axis=1) > 0.28)[0], min_gap=max(6, (ty2 - ty1) // 55))
    ]
    v_lines_rel = [
        tx1 + x for x in _merge_peaks(np.where(v_in.mean(axis=0) > 0.24)[0], min_gap=max(5, (tx2 - tx1) // 75))
    ]

    # Prune spurious outer margin slivers (e.g. paper edge or clip shadow next to table border)
    table_w = max(1, v_lines_rel[-1] - v_lines_rel[0])
    while len(v_lines_rel) > 2 and (v_lines_rel[1] - v_lines_rel[0]) < max(8, int(table_w * 0.022)):
        v_lines_rel.pop(0)
    while len(v_lines_rel) > 2 and (v_lines_rel[-1] - v_lines_rel[-2]) < max(8, int(table_w * 0.015)):
        v_lines_rel.pop()

    # Prune spurious internal vertical lines caused by long hand-drawn arrows inside a single column:
    # A real table column divider almost always has support in the top 28% (header rows);
    # a hand-drawn arrow starts partway down a narrow data column and splits it into thin halves.
    if len(v_lines_rel) >= 4 and len(h_lines_rel) >= 4:
        col_widths = [v_lines_rel[i + 1] - v_lines_rel[i] for i in range(len(v_lines_rel) - 1)]
        med_cw = float(np.median(col_widths))
        top_zone_end = min(sh, h_lines_rel[0] + max(18, int((h_lines_rel[-1] - h_lines_rel[0]) * 0.28)))
        filtered_v = [v_lines_rel[0]]
        for idx in range(1, len(v_lines_rel) - 1):
            xv = v_lines_rel[idx]
            left_gap = xv - filtered_v[-1]
            right_gap = v_lines_rel[idx + 1] - xv
            top_strip = v_mask[h_lines_rel[0] : top_zone_end, max(0, xv - 2) : min(sw, xv + 3)]
            top_cov = float(top_strip.any(axis=1).mean()) if top_strip.size else 0.0
            if top_cov < 0.12 and min(left_gap, right_gap) < max(16.0, med_cw * 0.78):
                continue
            filtered_v.append(xv)
        filtered_v.append(v_lines_rel[-1])
        v_lines_rel = filtered_v

    n_rows = len(h_lines_rel) - 1
    n_cols = len(v_lines_rel) - 1
    if n_rows < 1 or n_cols < 1:
        return [], None, (0, 0)

    # 4. Internal edge verification for TRUE merged-cell reconstruction
    # CRITICAL: Never OR with pixel-level `v_resp > 9` across a wide band, because dark text strokes
    # inside borderless merged headers (`실험일자: 2026. 12. 10.`) would falsely split merged cells!
    # Instead, require EITHER a verified long run in `v_mask`/`h_mask`, OR a single-pixel-column
    # continuous dark stroke spanning >= 72% of the cell's full edge height/width.
    has_right = np.ones((n_rows, n_cols), dtype=bool)
    has_bottom = np.ones((n_rows, n_cols), dtype=bool)
    v_fine = v_resp > 10.5
    h_fine = h_resp > 10.5

    for r in range(n_rows):
        y0, y1 = h_lines_rel[r], h_lines_rel[r + 1]
        sy0 = min(sh - 1, y0 + 2)
        sy1 = max(sy0 + 1, min(sh, y1 - 1))
        for c in range(n_cols - 1):
            xv = v_lines_rel[c + 1]
            x_lo = max(0, xv - 2)
            x_hi = min(sw, xv + 3)
            # Check long-line mask first
            mask_cov = float(v_mask[sy0:sy1, x_lo:x_hi].any(axis=1).mean())
            if mask_cov >= 0.48:
                has_right[r, c] = True
                continue
            # Otherwise check if a crisp single-column vertical divider spans >= 72% continuously
            best_run = 0.0
            for xx in range(x_lo, x_hi):
                # Allow +-1px micro-slant along exact column xx
                col_vec = v_fine[sy0:sy1, max(0, xx - 1) : min(sw, xx + 2)].any(axis=1)
                ratio = _max_contiguous_true_ratio(col_vec)
                if ratio > best_run:
                    best_run = ratio
            has_right[r, c] = best_run >= 0.72

    for r in range(n_rows - 1):
        yh = h_lines_rel[r + 1]
        y_lo = max(0, yh - 2)
        y_hi = min(sh, yh + 3)
        for c in range(n_cols):
            x0, x1 = v_lines_rel[c], v_lines_rel[c + 1]
            sx0 = min(sw - 1, x0 + 2)
            sx1 = max(sx0 + 1, min(sw, x1 - 1))
            mask_cov = float(h_mask[y_lo:y_hi, sx0:sx1].any(axis=0).mean())
            if mask_cov >= 0.38:
                has_bottom[r, c] = True
                continue
            best_run = 0.0
            for yy in range(y_lo, y_hi):
                row_vec = h_fine[max(0, yy - 1) : min(sh, yy + 2), sx0:sx1].any(axis=0)
                ratio = _max_contiguous_true_ratio(row_vec)
                if ratio > best_run:
                    best_run = ratio
            has_bottom[r, c] = best_run >= 0.56

    visited = np.zeros((n_rows, n_cols), dtype=bool)
    regions: list[TableCellRegion] = []
    for r in range(n_rows):
        for c in range(n_cols):
            if visited[r, c]:
                continue
            c_end = c
            while c_end + 1 < n_cols and not has_right[r, c_end] and not visited[r, c_end + 1]:
                c_end += 1
            r_end = r
            while r_end + 1 < n_rows:
                can_expand = all(
                    (not has_bottom[r_end, cc]) and (not visited[r_end + 1, cc])
                    for cc in range(c, c_end + 1)
                )
                if can_expand:
                    r_end += 1
                else:
                    break
            visited[r : r_end + 1, c : c_end + 1] = True
            regions.append(
                TableCellRegion(
                    row=r,
                    col=c,
                    row_span=r_end - r + 1,
                    col_span=c_end - c + 1,
                    x1=ox1 + v_lines_rel[c],
                    y1=oy1 + h_lines_rel[r],
                    x2=ox1 + v_lines_rel[c_end + 1],
                    y2=oy1 + h_lines_rel[r_end + 1],
                )
            )
            if len(regions) >= max_cells:
                break

    table_bbox = [
        ox1 + v_lines_rel[0],
        oy1 + h_lines_rel[0],
        ox1 + v_lines_rel[-1],
        oy1 + h_lines_rel[-1],
    ]
    return regions, table_bbox, (n_rows, n_cols)


def cell_has_ink(crop: Image.Image) -> bool:
    """Detect genuine ink inside a cell even on gray-shaded backgrounds; reject blank/border-only cells."""
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 5 or w < 5:
        return False

    my = max(1, min(3, h // 8))
    mx = max(1, min(3, w // 10))
    inner = gray[my : max(my + 2, h - my), mx : max(mx + 2, w - mx)]
    if inner.size < 9:
        return False

    bg = float(np.percentile(inner, 85))
    dark = (bg - inner) > 25.0
    ink_ratio = float(dark.mean())
    if ink_ratio < 0.008 or ink_ratio > 0.88:
        return False

    if int(dark.sum()) < 6:
        return False
    return True


def is_vertical_arrow_only(crop: Image.Image) -> bool:
    """Detect cells containing only a thin vertical ditto/arrow line (e.g., downward arrow in lab logs)."""
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 8 or w < 8:
        return False
    bg = float(np.percentile(gray, 85))
    dark = (bg - gray) > 26.0
    ys, xs = np.where(dark)
    if len(xs) < 6:
        return False
    span_x = int(xs.max() - xs.min()) + 1
    span_y = int(ys.max() - ys.min()) + 1
    return span_x <= max(3, int(w * 0.16)) and span_y >= int(h * 0.72)


def extract_date_from_texts(texts: list[str]) -> str | None:
    """Extract normalized YYYY-MM-DD date from metadata/header strings if present."""
    for txt in texts:
        for pat in DATE_PATTERNS:
            m = pat.search(txt)
            if not m:
                continue
            y, mo, d = m.groups()
            year = int(y) if len(y) == 4 else (2000 + int(y))
            month, day = int(mo), int(d)
            if 1 <= month <= 12 and 1 <= day <= 31:
                return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def suggest_sheet_title(
    metadata_lines: list[str],
    header_texts: list[str],
    detected_date: str | None,
) -> str | None:
    """Build a meaningful Excel sheet title from variety/treatment/date metadata when available."""
    all_meta = metadata_lines + header_texts
    variety = None
    treatment = None
    for line in all_meta:
        m_v = re.search(r"품종\s*[:：]?\s*([가-힣A-Za-z0-9_-]{2,15})", line)
        if m_v and not variety:
            variety = m_v.group(1)
        m_t = re.search(r"처리명?\s*[:：]?\s*([가-힣A-Za-z0-9_-]{2,15})", line)
        if m_t and not treatment:
            treatment = m_t.group(1)

    parts = [p for p in (variety, treatment, detected_date) if p]
    if not parts:
        return None
    title = "_".join(parts)
    title = re.sub(r"[\[\]:*?/\\]", "_", title)
    return title[:31]
