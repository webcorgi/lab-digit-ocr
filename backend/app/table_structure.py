"""Adaptive table grid detection with camera perspective rectification, merged-cell recovery, and metadata parsing.

Pure Pillow + NumPy implementation (zero OpenCV dependency to stay < 0.5 GB on Cloud Run).
Handles real-world smartphone photos & scans of lab datasheets:
  - Camera perspective / keystone trapezoid distortion (without needing black desk margins)
  - Slight rotation tilt (-3..+3 deg) and paper curvature
  - High-resolution (12MP+) and low-resolution photos uniformly via normalized grid analysis
  - Gray-shaded columns, uneven lighting, hand-drawn vertical arrows, and merged headers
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


def _solve_perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve 8-parameter projective homography mapping dst (x', y') -> src (x, y) for PIL PERSPECTIVE."""
    matrix = []
    rhs = []
    for (xd, yd), (xs, ys) in zip(dst_pts, src_pts):
        matrix.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd])
        rhs.append(xs)
        matrix.append([0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd])
        rhs.append(ys)
    coeffs = np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return tuple(float(c) for c in coeffs)


def fine_deskew(image: Image.Image) -> tuple[Image.Image, float]:
    """Correct slight scan/camera tilt (-3.0..+3.0 deg) by maximizing grid-line projection variance."""
    fixed, ang, _ = rectify_keystone_and_deskew(image, enable_keystone=False)
    return fixed, ang


def rectify_keystone_and_deskew(
    image: Image.Image,
    enable_keystone: bool = True,
) -> tuple[Image.Image, float, float]:
    """Correct both slight rotation (-3..+3 deg) and camera perspective keystone (-0.08..+0.08).

    Maximizes grid-line projection sharpness directly — works whether or not dark desk borders
    are visible, and never distorts already-flat scans (requires >= +10% sharpness gain).

    Returns:
        (rectified_image, rotation_degrees, keystone_factor)
    """
    orig_w, orig_h = image.size
    if min(orig_w, orig_h) < 120:
        return image, 0.0, 0.0

    scale = min(1.0, 440.0 / float(max(orig_w, orig_h)))
    sw = max(32, int(round(orig_w * scale)))
    sh = max(32, int(round(orig_h * scale)))
    gray_small = image.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
    my, mx = max(4, sh // 12), max(4, sw // 12)

    # 1. Fine rotation search (coarse 0.5 deg -> fine 0.15 deg)
    def _rot_score(ang: float) -> float:
        rot = gray_small.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=245) if ang else gray_small
        arr = np.asarray(rot, dtype=np.float32)
        h_resp = np.maximum(0.0, box_mean_1d(arr, max(6, sh // 50), axis=0) - arr)
        return float(np.var(h_resp[my : sh - my, mx : sw - mx].mean(axis=1)))

    zero_h_var = _rot_score(0.0)
    coarse_angs = np.linspace(-3.0, 3.0, 13)
    best_ang = 0.0
    best_h_var = zero_h_var
    for a in coarse_angs:
        sc = _rot_score(float(a))
        if sc > best_h_var:
            best_h_var = sc
            best_ang = float(a)

    for a in np.linspace(best_ang - 0.45, best_ang + 0.45, 7):
        sc = _rot_score(float(a))
        if sc > best_h_var:
            best_h_var = sc
            best_ang = float(a)

    work_img = image
    applied_ang = 0.0
    if abs(best_ang) >= 0.25 and best_h_var > zero_h_var * 1.04:
        bg = int(np.percentile(np.asarray(gray_small), 85))
        work_img = image.rotate(best_ang, resample=Image.Resampling.BICUBIC, fillcolor=(bg, bg, bg))
        applied_ang = round(best_ang, 2)
        gray_small = work_img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)

    if not enable_keystone:
        return work_img, applied_ang, 0.0

    # 2. Perspective keystone search (both X-keystone from pitch tilt and Y-keystone from yaw tilt)
    arr0 = np.asarray(gray_small, dtype=np.float32)
    v_resp0 = np.maximum(0.0, box_mean_1d(arr0, max(6, sw // 50), axis=1) - arr0)
    h_resp0 = np.maximum(0.0, box_mean_1d(arr0, max(6, sh // 50), axis=0) - arr0)
    v_bin0 = (v_resp0 > 10.5).astype(np.float32)
    h_bin0 = (h_resp0 > 10.5).astype(np.float32)

    ky_my, ky_mx = max(6, sh // 10), max(6, sw // 20)
    ys_g, xs_g = np.mgrid[ky_my : sh - ky_my, ky_mx : sw - ky_mx]
    cx = (sw - 1) * 0.5
    cy = (sh - 1) * 0.5
    dx_g = xs_g - cx
    dy_g = ys_g - cy
    dx_norm = dx_g / max(1.0, cx)
    dy_norm = dy_g / max(1.0, cy)

    def _kx_score(k: float) -> float:
        src_x = np.rint(xs_g + k * dx_g * dy_norm).astype(np.int32)
        valid = (src_x >= 0) & (src_x < sw)
        sampled = v_bin0[ys_g, np.clip(src_x, 0, sw - 1)] * valid
        return float(np.var(sampled.mean(axis=0)))

    def _ky_score(k: float) -> float:
        src_y = np.rint(ys_g + k * dy_g * dx_norm).astype(np.int32)
        valid = (src_y >= 0) & (src_y < sh)
        sampled = h_bin0[np.clip(src_y, 0, sh - 1), xs_g] * valid
        return float(np.var(sampled.mean(axis=1)))

    # Coarse -> fine search for vertical keystone kx
    zero_vx = _kx_score(0.0)
    best_kx, best_vx = 0.0, zero_vx
    for k in np.linspace(-0.08, 0.08, 17):
        sc = _kx_score(float(k))
        if sc > best_vx:
            best_vx, best_kx = sc, float(k)
    for k in np.linspace(best_kx - 0.009, best_kx + 0.009, 7):
        sc = _kx_score(float(k))
        if sc > best_vx:
            best_vx, best_kx = sc, float(k)

    # Coarse -> fine search for horizontal keystone ky
    zero_hy = _ky_score(0.0)
    best_ky, best_hy = 0.0, zero_hy
    for k in np.linspace(-0.07, 0.07, 15):
        sc = _ky_score(float(k))
        if sc > best_hy:
            best_hy, best_ky = sc, float(k)
    for k in np.linspace(best_ky - 0.009, best_ky + 0.009, 7):
        sc = _ky_score(float(k))
        if sc > best_hy:
            best_hy, best_ky = sc, float(k)

    use_kx = best_kx if (abs(best_kx) >= 0.008 and best_vx > zero_vx * 1.10) else 0.0
    use_ky = best_ky if (abs(best_ky) >= 0.008 and best_hy > zero_hy * 1.10) else 0.0

    if use_kx != 0.0 or use_ky != 0.0:
        w, h = work_img.size
        cx_f, cy_f = (w - 1) * 0.5, (h - 1) * 0.5

        def _src_pt(xd: float, yd: float) -> tuple[float, float]:
            sx = xd + use_kx * (xd - cx_f) * ((yd - cy_f) / max(1.0, cy_f))
            sy = yd + use_ky * (yd - cy_f) * ((xd - cx_f) / max(1.0, cx_f))
            return (sx, sy)

        dst_pts = [(0.0, 0.0), (float(w - 1), 0.0), (float(w - 1), float(h - 1)), (0.0, float(h - 1))]
        src_pts = [_src_pt(xd, yd) for xd, yd in dst_pts]
        coeffs = _solve_perspective_coeffs(dst_pts, src_pts)
        bg = int(np.percentile(arr0, 85))
        work_img = work_img.transform(
            (w, h),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=(bg, bg, bg),
        )

    applied_k = round(use_kx if abs(use_kx) >= abs(use_ky) else use_ky, 4)
    return work_img, applied_ang, applied_k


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
    """Detect ruled lab tables under uneven lighting, phone camera tilt & gray shading, preserving merges.

    Operates on a resolution-normalized working canvas (~960px long side) so high-res smartphone photos
    and smaller scans behave identically, then maps cell bounding boxes cleanly back to full resolution.

    Returns:
        (cells, table_bbox_xyxy_or_None, (n_rows, n_cols))
    """
    orig_w, orig_h = image.size
    if orig_h < 40 or orig_w < 40:
        return [], None, (0, 0)

    work_scale = min(1.0, 960.0 / float(max(orig_w, orig_h)))
    if work_scale < 1.0:
        work = image.convert("L").resize(
            (max(64, int(round(orig_w * work_scale))), max(64, int(round(orig_h * work_scale)))),
            Image.Resampling.BILINEAR,
        )
    else:
        work = image.convert("L")

    gray = np.asarray(work, dtype=np.float32)
    h, w = gray.shape
    sx_inv = orig_w / float(w)
    sy_inv = orig_h / float(h)

    # 1. Strip near-black outer desk/scanner borders so they do not pollute grid detection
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

    h_raw = h_resp > 11.5
    v_raw = v_resp > 11.5

    # Bridge 1px breaks AND create a 3px orthogonal corridor to tolerate slight paper bow / residual tilt
    hb = h_raw.copy()
    hb[:, 1:] |= h_raw[:, :-1]
    hb[:, :-1] |= h_raw[:, 1:]
    hb2 = hb.copy()
    hb2[1:, :] |= hb[:-1, :]
    hb2[:-1, :] |= hb[1:, :]

    vb = v_raw.copy()
    vb[1:, :] |= v_raw[:-1, :]
    vb[:-1, :] |= v_raw[1:, :]
    vb2 = vb.copy()
    vb2[:, 1:] |= vb[:, :-1]
    vb2[:, :-1] |= vb[:, 1:]

    h_mask = _filter_long_runs(hb2, min_len=max(20, sw // 22), axis=1)
    v_mask = _filter_long_runs(vb2, min_len=max(18, sh // 22), axis=0)

    # Ignore extreme 2-4px image-frame artifacts while preserving borders close to page edge
    edge_y = max(3, min(6, sh // 90))
    edge_x = max(2, min(4, sw // 150))

    h_proj = h_mask.mean(axis=1)
    v_proj = v_mask.mean(axis=0)
    h_proj[:edge_y] = 0.0
    h_proj[sh - edge_y :] = 0.0
    v_proj[:edge_x] = 0.0
    v_proj[sw - edge_x :] = 0.0

    h_lines_rel = _merge_peaks(np.where(h_proj > 0.22)[0], min_gap=max(6, sh // 60))
    v_lines_rel = _merge_peaks(np.where(v_proj > 0.18)[0], min_gap=max(5, sw // 80))

    if len(h_lines_rel) < 2 or len(v_lines_rel) < 2:
        return [], None, (0, 0)

    ty1, ty2 = h_lines_rel[0], h_lines_rel[-1]
    tx1, tx2 = v_lines_rel[0], v_lines_rel[-1]
    if (ty2 - ty1) < 30 or (tx2 - tx1) < 30:
        return [], None, (0, 0)

    # 3. Re-project strictly inside the table bounds with 3px smoothing for bowed lines
    h_in = h_mask[ty1 : ty2 + 1, tx1 : tx2 + 1]
    v_in = v_mask[ty1 : ty2 + 1, tx1 : tx2 + 1]
    h_in_p = np.convolve(h_in.mean(axis=1), [0.25, 0.5, 0.25], mode="same")
    v_in_p = np.convolve(v_in.mean(axis=0), [0.25, 0.5, 0.25], mode="same")

    h_lines_rel = [
        ty1 + y for y in _merge_peaks(np.where(h_in_p > 0.22)[0], min_gap=max(6, (ty2 - ty1) // 60))
    ]
    v_lines_rel = [
        tx1 + x for x in _merge_peaks(np.where(v_in_p > 0.18)[0], min_gap=max(5, (tx2 - tx1) // 80))
    ]

    if len(h_lines_rel) < 2 or len(v_lines_rel) < 2:
        return [], None, (0, 0)

    # 4. Gap recovery: if a large gap (>1.75x median row/col size) exists inside the table body,
    # re-scan with a relaxed threshold to catch faint or slightly bowed grid lines.
    if len(h_lines_rel) >= 4:
        r_gaps = [h_lines_rel[i + 1] - h_lines_rel[i] for i in range(len(h_lines_rel) - 1)]
        med_rh = float(np.median(r_gaps))
        extra_h: list[int] = []
        for i in range(len(h_lines_rel) - 1):
            y0, y1 = h_lines_rel[i], h_lines_rel[i + 1]
            # Leave bottom notes/footer gap intact
            if i < len(h_lines_rel) - 2 and (y1 - y0) > max(16.0, med_rh * 1.75):
                seg = h_in_p[y0 - ty1 + 4 : max(y0 - ty1 + 5, y1 - ty1 - 3)]
                for pk in _merge_peaks(np.where(seg > 0.13)[0], min_gap=max(6, int(med_rh * 0.55))):
                    extra_h.append(y0 + 4 + pk)
        if extra_h:
            h_lines_rel = sorted(set(h_lines_rel + extra_h))

    if len(v_lines_rel) >= 4:
        c_gaps = [v_lines_rel[i + 1] - v_lines_rel[i] for i in range(len(v_lines_rel) - 1)]
        med_cw = float(np.median(c_gaps))
        extra_v: list[int] = []
        for i in range(len(v_lines_rel) - 1):
            x0, x1 = v_lines_rel[i], v_lines_rel[i + 1]
            if (x1 - x0) > max(16.0, med_cw * 1.75):
                seg = v_in_p[x0 - tx1 + 4 : max(x0 - tx1 + 5, x1 - tx1 - 3)]
                for pk in _merge_peaks(np.where(seg > 0.12)[0], min_gap=max(5, int(med_cw * 0.55))):
                    extra_v.append(x0 + 4 + pk)
        if extra_v:
            v_lines_rel = sorted(set(v_lines_rel + extra_v))

    # Prune spurious outer paper margins (rows above the real ruled table with almost no vertical dividers,
    # and narrow left/right paper margin strips with almost no horizontal dividers).
    if len(h_lines_rel) >= 6 and len(v_lines_rel) >= 5:
        v_band_x1, v_band_x2 = v_lines_rel[0], v_lines_rel[-1]
        while len(h_lines_rel) >= 6:
            y0, y1 = h_lines_rel[0], h_lines_rel[1]
            # Count how many internal vertical lines actually exist inside this top band
            active_v = 0
            for xv in v_lines_rel[1:-1]:
                strip = v_mask[y0 + 1 : max(y0 + 2, y1 - 1), max(0, xv - 3) : min(sw, xv + 4)]
                if strip.size and float(strip.any(axis=1).mean()) >= 0.40:
                    active_v += 1
            ratio_v = active_v / float(max(1, len(v_lines_rel) - 2))
            if ratio_v < 0.22:
                h_lines_rel.pop(0)
            else:
                break

    if len(v_lines_rel) >= 5 and len(h_lines_rel) >= 5:
        med_cw_pre = float(np.median([v_lines_rel[i + 1] - v_lines_rel[i] for i in range(len(v_lines_rel) - 1)]))
        # Check leftmost strip (use +/-7px band so slight camera roll never drops a real narrow 'Sr.' column)
        while len(v_lines_rel) >= 5 and (v_lines_rel[1] - v_lines_rel[0]) < max(12.0, med_cw_pre * 0.72):
            x0, x1 = v_lines_rel[0], v_lines_rel[1]
            active_h = 0
            for yh in h_lines_rel[1:-1]:
                strip = h_mask[max(0, yh - 7) : min(sh, yh + 8), x0 + 1 : max(x0 + 2, x1 - 1)]
                if strip.size and float(strip.any(axis=0).mean()) >= 0.35:
                    active_h += 1
            if (active_h / float(max(1, len(h_lines_rel) - 2))) < 0.25:
                v_lines_rel.pop(0)
            else:
                break
        # Check rightmost strip
        while len(v_lines_rel) >= 5 and (v_lines_rel[-1] - v_lines_rel[-2]) < max(12.0, med_cw_pre * 0.72):
            x0, x1 = v_lines_rel[-2], v_lines_rel[-1]
            active_h = 0
            for yh in h_lines_rel[1:-1]:
                strip = h_mask[max(0, yh - 7) : min(sh, yh + 8), x0 + 1 : max(x0 + 2, x1 - 1)]
                if strip.size and float(strip.any(axis=0).mean()) >= 0.35:
                    active_h += 1
            if (active_h / float(max(1, len(h_lines_rel) - 2))) < 0.25:
                v_lines_rel.pop()
            else:
                break

    # Prune spurious outer paper slivers (e.g. shadow next to table border)
    table_w = max(1, v_lines_rel[-1] - v_lines_rel[0])
    while len(v_lines_rel) > 2 and (v_lines_rel[1] - v_lines_rel[0]) < max(7, int(table_w * 0.018)):
        v_lines_rel.pop(0)
    while len(v_lines_rel) > 2 and (v_lines_rel[-1] - v_lines_rel[-2]) < max(7, int(table_w * 0.015)):
        v_lines_rel.pop()

    # Prune spurious internal vertical lines caused by long hand-drawn arrows (e.g., downward ditto arrows)
    # inside a single column, while preserving real printed borders AND intentional 2-value column splits.
    if len(v_lines_rel) >= 4 and len(h_lines_rel) >= 4:
        col_widths = [v_lines_rel[i + 1] - v_lines_rel[i] for i in range(len(v_lines_rel) - 1)]
        med_cw = float(np.median(col_widths))
        hdr0_y0, hdr0_y1 = h_lines_rel[0] + 2, max(h_lines_rel[0] + 3, h_lines_rel[1] - 1)
        hdr1_y0, hdr1_y1 = h_lines_rel[1] + 2, max(h_lines_rel[1] + 3, h_lines_rel[2] - 1)
        body_row_start = min(2, len(h_lines_rel) - 2)
        body_row_end = max(body_row_start + 1, len(h_lines_rel) - 2)
        filtered_v = [v_lines_rel[0]]
        for idx in range(1, len(v_lines_rel) - 1):
            xv = v_lines_rel[idx]
            left_x = filtered_v[-1]
            right_x = v_lines_rel[idx + 1]
            left_gap = xv - left_x
            right_gap = right_x - xv
            x_lo, x_hi = max(0, xv - 3), min(sw, xv + 4)
            s0 = v_mask[hdr0_y0:hdr0_y1, x_lo:x_hi]
            s1 = v_mask[hdr1_y0:hdr1_y1, x_lo:x_hi]
            top_cov = float(s0.any(axis=1).mean()) if s0.size else 0.0
            sub_cov = float(s1.any(axis=1).mean()) if s1.size else 0.0
            # Real printed column or sub-column dividers run through row 0 or row 1 of the header band.
            # A vertical line missing from BOTH header rows whose left/right cell interiors lack
            # simultaneous numbers is a hand-drawn ditto arrow splitting a single column in half.
            if max(top_cov, sub_cov) < 0.45 and (left_gap + right_gap) < max(30.0, med_cw * 1.48):
                if left_gap >= 6 and right_gap >= 6:
                    both_active = 0
                    total_rows = 0
                    for r_idx in range(body_row_start, body_row_end):
                        ry0 = h_lines_rel[r_idx] + 3
                        ry1 = h_lines_rel[r_idx + 1] - 3
                        if ry1 <= ry0 + 2:
                            continue
                        total_rows += 1
                        l_cell = sub[ry0:ry1, left_x + 3 : max(left_x + 4, xv - 3)]
                        r_cell = sub[ry0:ry1, xv + 3 : max(xv + 4, right_x - 3)]
                        if l_cell.size and r_cell.size:
                            l_bg = float(np.percentile(l_cell, 88))
                            r_bg = float(np.percentile(r_cell, 88))
                            l_ink = float(((l_bg - l_cell) > 22.0).mean())
                            r_ink = float(((r_bg - r_cell) > 22.0).mean())
                            if l_ink >= 0.045 and r_ink >= 0.045:
                                both_active += 1
                    # Genuine 2-value column split (e.g., hand-divided 과경/과고) has ink on BOTH sides
                    # across >=35% of body rows; a ditto arrow has empty flanks in almost all rows.
                    if total_rows > 0 and (both_active / float(total_rows)) >= 0.35:
                        filtered_v.append(xv)
                        continue
                continue
            filtered_v.append(xv)
        filtered_v.append(v_lines_rel[-1])
        v_lines_rel = filtered_v

    n_rows = len(h_lines_rel) - 1
    n_cols = len(v_lines_rel) - 1
    if n_rows < 1 or n_cols < 1:
        return [], None, (0, 0)

    # 5. Internal edge verification for TRUE merged-cell reconstruction
    has_right = np.ones((n_rows, n_cols), dtype=bool)
    has_bottom = np.ones((n_rows, n_cols), dtype=bool)
    v_fine = v_resp > 9.5
    h_fine = h_resp > 9.5

    for r in range(n_rows):
        y0, y1 = h_lines_rel[r], h_lines_rel[r + 1]
        sy0 = min(sh - 1, y0 + 2)
        sy1 = max(sy0 + 1, min(sh, y1 - 1))
        for c in range(n_cols - 1):
            xv = v_lines_rel[c + 1]
            x_lo = max(0, xv - 3)
            x_hi = min(sw, xv + 4)
            mask_cov = float(v_mask[sy0:sy1, x_lo:x_hi].any(axis=1).mean())
            if mask_cov >= 0.45:
                has_right[r, c] = True
                continue
            best_run = 0.0
            for xx in range(x_lo, x_hi):
                col_vec = v_fine[sy0:sy1, max(0, xx - 1) : min(sw, xx + 2)].any(axis=1)
                ratio = _max_contiguous_true_ratio(col_vec)
                if ratio > best_run:
                    best_run = ratio
            has_right[r, c] = best_run >= 0.65

    for r in range(n_rows - 1):
        yh = h_lines_rel[r + 1]
        y_lo = max(0, yh - 3)
        y_hi = min(sh, yh + 4)
        for c in range(n_cols):
            x0, x1 = v_lines_rel[c], v_lines_rel[c + 1]
            sx0 = min(sw - 1, x0 + 2)
            sx1 = max(sx0 + 1, min(sw, x1 - 1))
            mask_cov = float(h_mask[y_lo:y_hi, sx0:sx1].any(axis=0).mean())
            if mask_cov >= 0.36:
                has_bottom[r, c] = True
                continue
            best_run = 0.0
            for yy in range(y_lo, y_hi):
                row_vec = h_fine[max(0, yy - 1) : min(sh, yy + 2), sx0:sx1].any(axis=0)
                ratio = _max_contiguous_true_ratio(row_vec)
                if ratio > best_run:
                    best_run = ratio
            has_bottom[r, c] = best_run >= 0.52

    # 6. Context-aware data-row/col merge guard:
    # In regular data rows (where >=55% of columns have a bottom border), protect faint/shadowed
    # dividers from accidentally merging adjacent filled data cells while leaving header/footer merges intact.
    data_start = 2 if n_rows >= 6 else 0
    for r in range(data_start, n_rows - 1):
        row_cov = float(has_bottom[r, :].mean())
        if row_cov >= 0.55:
            yh = h_lines_rel[r + 1]
            for c in range(n_cols):
                if not has_bottom[r, c]:
                    x0, x1 = v_lines_rel[c], v_lines_rel[c + 1]
                    sx0 = min(sw - 1, x0 + 2)
                    sx1 = max(sx0 + 1, min(sw, x1 - 1))
                    # Outer edge columns deflect slightly under paper bow/camera tilt: search +/-8px there
                    dy_band = 8 if (c <= 1 or c >= n_cols - 2) else 4
                    y_lo = max(0, yh - dy_band)
                    y_hi = min(sh, yh + dy_band + 1)
                    min_cov = 0.18 if (row_cov >= 0.80 and (c <= 1 or c >= n_cols - 2)) else 0.25
                    if float(h_fine[y_lo:y_hi, sx0:sx1].any(axis=0).mean()) >= min_cov:
                        has_bottom[r, c] = True

    if n_rows >= 6:
        for c in range(n_cols - 1):
            if float(has_right[data_start : n_rows - 1, c].mean()) >= 0.55:
                xv = v_lines_rel[c + 1]
                x_lo = max(0, xv - 3)
                x_hi = min(sw, xv + 4)
                for r in range(data_start, n_rows - 1):
                    if not has_right[r, c] and float(has_bottom[r, :].mean()) >= 0.50:
                        y0, y1 = h_lines_rel[r], h_lines_rel[r + 1]
                        sy0 = min(sh - 1, y0 + 2)
                        sy1 = max(sy0 + 1, min(sh, y1 - 1))
                        if float(v_fine[sy0:sy1, x_lo:x_hi].any(axis=1).mean()) >= 0.25:
                            has_right[r, c] = True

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
                    x1=max(0, min(orig_w - 1, int(round((ox1 + v_lines_rel[c]) * sx_inv)))),
                    y1=max(0, min(orig_h - 1, int(round((oy1 + h_lines_rel[r]) * sy_inv)))),
                    x2=max(1, min(orig_w, int(round((ox1 + v_lines_rel[c_end + 1]) * sx_inv)))),
                    y2=max(1, min(orig_h, int(round((oy1 + h_lines_rel[r_end + 1]) * sy_inv)))),
                )
            )
            if len(regions) >= max_cells:
                break

    table_bbox = [
        max(0, int(round((ox1 + v_lines_rel[0]) * sx_inv))),
        max(0, int(round((oy1 + h_lines_rel[0]) * sy_inv))),
        min(orig_w, int(round((ox1 + v_lines_rel[-1]) * sx_inv))),
        min(orig_h, int(round((oy1 + h_lines_rel[-1]) * sy_inv))),
    ]
    return regions, table_bbox, (n_rows, n_cols)


def strip_cell_border_coords(crop: Image.Image) -> tuple[int, int, int, int]:
    """Return inner (left, top, right, bottom) after stripping dark table border lines inside outer edges.

    Scale-invariant: removes thick 5-9px printed borders on high-res smartphone photos AND
    1-2px borders on low-res scans, including borders offset 1-3px inward from minor paper bow,
    while never eating genuine vertical strokes like '111' (requires >=62-65% full-edge continuity).
    """
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 5 or w < 5:
        return 0, 0, w, h

    iy0, iy1 = max(1, h // 5), min(h - 1, h - max(1, h // 5))
    ix0, ix1 = max(1, w // 5), min(w - 1, w - max(1, w // 5))
    interior = gray[iy0:iy1, ix0:ix1] if (iy1 > iy0 and ix1 > ix0) else gray
    bg = float(np.percentile(interior, 85))
    dark = (bg - gray) > 17.0

    top, bot, left, right = 0, h, 0, w
    band_y = max(1, min(int(round(h * 0.16)), 2 if h <= 16 else max(3, int(round(h * 0.15)))))
    band_x = max(1, min(int(round(w * 0.11)), 2 if w <= 18 else max(3, int(round(w * 0.10)))))

    # A true horizontal table border spans >=74% of cell width AND touches both left & right quarters
    # (prevents stripping top horizontal bars of handwritten '7' or '5' written near the top edge).
    q_x = max(1, w // 4)
    for r in range(min(band_y, h // 3)):
        row_d = dark[r, :]
        if float(row_d.mean()) >= 0.72 and float(row_d[:q_x].mean()) >= 0.35 and float(row_d[-q_x:].mean()) >= 0.35:
            top = r + 1
    for r in range(h - 1, max(h - 1 - band_y, (2 * h) // 3), -1):
        row_d = dark[r, :]
        if float(row_d.mean()) >= 0.72 and float(row_d[:q_x].mean()) >= 0.35 and float(row_d[-q_x:].mean()) >= 0.35:
            bot = r

    # A true vertical table border spans >=80% of cell height AND touches BOTH top & bottom quarters
    # (prevents slicing off tall handwritten '1' written near the left/right edge, e.g. '138', '181', '2641').
    eff_h = max(1, bot - top)
    q_y = max(1, eff_h // 4)
    for c in range(min(band_x, w // 4)):
        col_d = dark[top:bot, c]
        if float(col_d.mean()) >= 0.80 and float(col_d[:q_y].mean()) >= 0.40 and float(col_d[-q_y:].mean()) >= 0.40:
            left = c + 1
    for c in range(w - 1, max(w - 1 - band_x, (3 * w) // 4), -1):
        col_d = dark[top:bot, c]
        if float(col_d.mean()) >= 0.80 and float(col_d[:q_y].mean()) >= 0.40 and float(col_d[-q_y:].mean()) >= 0.40:
            right = c

    # Ensure at least 1px clearance from table divider on medium/high-res cells
    if top == 0 and h > 14:
        top = 1
    if bot == h and h > 14:
        bot = h - 1
    if left == 0 and w > 14:
        left = 1
    if right == w and w > 14:
        right = w - 1

    if (bot - top) < 4 or (right - left) < 4:
        return 0, 0, w, h
    return left, top, right, bot


def clean_cell_crop(
    crop: Image.Image,
    whiten: bool = False,
    pad_white_frac: float = 0.0,
    tight_if_sparse: bool = False,
    border_coords: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Strip printed table borders and optionally normalize gray-shaded paper contrast."""
    l, t, r, b = border_coords if border_coords is not None else strip_cell_border_coords(crop)
    sub_rgb = crop.convert("RGB").crop((l, t, r, b))

    # On large wide high-res cells where ink occupies a small sub-region, tighten with clean margin
    # so PARSeq does not hallucinate on huge blank whitespace while keeping dense small cells untouched.
    if tight_if_sparse and (sub_rgb.width >= 96 or sub_rgb.height >= 48):
        g = np.asarray(sub_rgb.convert("L"), dtype=np.float32)
        gh, gw = g.shape
        bg = float(np.percentile(g, 88))
        ink = (bg - g) > 20.0
        ys, xs = np.where(ink)
        if len(xs) >= 8:
            span_w = int(xs.max() - xs.min()) + 1
            span_h = int(ys.max() - ys.min()) + 1
            if span_w < gw * 0.62 or span_h < gh * 0.58:
                pad_x = max(6, int(round(span_h * 0.30)))
                pad_y = max(4, int(round(span_h * 0.22)))
                ix1 = max(0, int(xs.min()) - pad_x)
                iy1 = max(0, int(ys.min()) - pad_y)
                ix2 = min(gw, int(xs.max()) + pad_x + 1)
                iy2 = min(gh, int(ys.max()) + pad_y + 1)
                if (ix2 - ix1) >= 12 and (iy2 - iy1) >= 10:
                    sub_rgb = sub_rgb.crop((ix1, iy1, ix2, iy2))

    if not whiten and pad_white_frac <= 0.0:
        return sub_rgb

    sub = np.asarray(sub_rgb.convert("L"), dtype=np.float32)
    sh, sw = sub.shape
    if whiten:
        bg_hi = float(np.percentile(sub, 88))
        flat = sub.ravel()
        # Use ~3% on compact cells (ignores single-pixel noise) capped at 12th darkest pixel for wide high-res cells
        k_fg = min(len(flat) - 1, max(2, min(len(flat) // 35, 12)))
        fg_lo = float(np.partition(flat, k_fg)[k_fg])
        dyn = bg_hi - fg_lo
        if dyn >= 12.0:
            # Gentle linear stretch lifts gray cell shading toward white while keeping soft decimal dots intact
            stretched = np.clip((sub - fg_lo) / max(24.0, dyn), 0.0, 1.0)
            sub_u8 = np.clip(16.0 + stretched * 236.0, 0.0, 255.0).astype(np.uint8)
        else:
            sub_u8 = np.clip(sub, 0.0, 255.0).astype(np.uint8)
    else:
        sub_u8 = np.clip(sub, 0.0, 255.0).astype(np.uint8)

    if pad_white_frac > 0.0:
        py = max(2, int(round(sh * pad_white_frac * 0.65)))
        px = max(3, int(round(sh * pad_white_frac)))
        fill = int(np.percentile(sub_u8, 90))
        canvas = np.full((sh + 2 * py, sw + 2 * px), fill, dtype=np.uint8)
        canvas[py : py + sh, px : px + sw] = sub_u8
        sub_u8 = canvas

    return Image.fromarray(np.stack([sub_u8, sub_u8, sub_u8], axis=-1))


def snap_regions_to_local_borders(
    image: Image.Image,
    regions: list[TableCellRegion],
) -> list[TableCellRegion]:
    """Conservatively snap cell top/bottom borders to follow bowed smartphone paper curves.

    Operates on a resolution-normalized (~960px) canvas for 16x lower RAM & CPU on 12MP phone photos.
    Only moves a horizontal border when the global straight line misses the true border
    (nominal response < 9.5) and a continuous local grid line across a wide +/-2.5*cw
    strip is unambiguously stronger (>= 15.0 and >= 1.65x nominal). Flat scans stay untouched.
    """
    if len(regions) < 8:
        return regions

    orig_w, orig_h = image.size
    scale = min(1.0, 960.0 / float(max(1, max(orig_w, orig_h))))
    if scale < 1.0:
        work = image.convert("L").resize(
            (max(64, int(round(orig_w * scale))), max(64, int(round(orig_h * scale)))),
            Image.Resampling.BILINEAR,
        )
    else:
        work = image.convert("L")

    gray = np.asarray(work, dtype=np.float32)
    h, w = gray.shape
    sx = w / float(max(1, orig_w))
    sy = h / float(max(1, orig_h))
    sy_inv = orig_h / float(h)
    h_resp = np.maximum(0.0, box_mean_1d(gray, radius=max(6, h // 50), axis=0) - gray)

    snapped: list[TableCellRegion] = []
    for reg in regions:
        x1, y1, x2, y2 = reg.x1, reg.y1, reg.x2, reg.y2
        sx1, sy1 = int(round(x1 * sx)), int(round(y1 * sy))
        sx2, sy2 = int(round(x2 * sx)), int(round(y2 * sy))
        cw, ch = sx2 - sx1, sy2 - sy1
        if cw < 6 or ch < 6 or reg.col_span >= 4:
            snapped.append(reg)
            continue

        ctx_x1 = max(0, sx1 - int(cw * 2.5))
        ctx_x2 = min(w, sx2 + int(cw * 2.5))
        dy_win = max(2, min(10, int(round(ch * 0.30))))

        def _snap_y(y_nom_s: int, y_nom_orig: int) -> int:
            lo = max(0, y_nom_s - dy_win)
            hi = min(h, y_nom_s + dy_win + 1)
            if hi <= lo:
                return y_nom_orig
            prof = h_resp[lo:hi, ctx_x1:ctx_x2].mean(axis=1)
            nom_idx = y_nom_s - lo
            nom_val = float(prof[nom_idx]) if 0 <= nom_idx < len(prof) else 0.0
            if nom_val >= 9.5:
                return y_nom_orig
            best_i = int(np.argmax(prof))
            best_val = float(prof[best_i])
            if best_val >= 15.0 and best_val >= nom_val * 1.65:
                return max(0, min(orig_h, int(round((lo + best_i) * sy_inv))))
            return y_nom_orig

        ny1 = _snap_y(sy1, y1)
        ny2 = _snap_y(sy2, y2)
        if (ny2 - ny1) < max(5, int((y2 - y1) * 0.65)):
            ny1, ny2 = y1, y2

        snapped.append(
            TableCellRegion(
                row=reg.row,
                col=reg.col,
                row_span=reg.row_span,
                col_span=reg.col_span,
                x1=x1,
                y1=ny1,
                x2=x2,
                y2=ny2,
            )
        )
    return snapped


def split_two_line_header_crop(crop: Image.Image) -> list[Image.Image]:
    """Split a stacked 2-line header crop (e.g. '과경\\n(mm)') at a clear blank horizontal band."""
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 18 or w < 10:
        return [crop]
    bg = float(np.percentile(gray, 88))
    dark = (bg - gray) > 16.0
    row_ink = dark.mean(axis=1)
    lo, hi = int(h * 0.30), int(h * 0.72)
    if hi <= lo:
        return [crop]
    valley_idx = lo + int(np.argmin(row_ink[lo:hi]))
    if (
        row_ink[valley_idx] <= 0.03
        and float(row_ink[:valley_idx].max()) >= 0.08
        and float(row_ink[valley_idx + 1 :].max()) >= 0.08
    ):
        top_c = crop.crop((0, 0, w, min(h, valley_idx + 2)))
        bot_c = crop.crop((0, max(0, valley_idx - 1), w, h))
        if top_c.height >= 6 and bot_c.height >= 6:
            return [top_c, bot_c]
    return [crop]


def cell_has_ink(
    crop: Image.Image,
    is_header: bool = False,
    border_coords: tuple[int, int, int, int] | None = None,
) -> bool:
    """Detect genuine ink inside a cell after stripping borders; rejects blank gray-shaded cells."""
    l, t, r, b = border_coords if border_coords is not None else strip_cell_border_coords(crop)
    gray = np.asarray(crop.convert("L"), dtype=np.float32)[t:b, l:r]
    h, w = gray.shape
    if h < 4 or w < 4:
        return False

    # High/medium-res non-header body cells: inspect clean interior (~11% Y, ~9% X margin)
    # so residual border anti-aliasing & gray-cell edge shadows never trigger phantom '1' reads.
    if not is_header and min(h, w) >= 30:
        my = max(2, int(round(h * 0.11)))
        mx = max(2, int(round(w * 0.09)))
        if (h - 2 * my) >= 8 and (w - 2 * mx) >= 8:
            inner = gray[my : h - my, mx : w - mx]
            bg = float(np.percentile(inner, 88))
            p01 = float(np.percentile(inner, 1))
            if (bg - p01) < 27.0:
                return False
            dark = (bg - inner) > 25.0
            n_dark = int(dark.sum())
            ink_ratio = float(dark.mean())
            min_px = 10 if min(h, w) >= 44 else 6
            if n_dark < min_px or ink_ratio < 0.0035 or ink_ratio > 0.88:
                return False
            adj_h = int((dark[:, :-1] & dark[:, 1:]).sum())
            adj_v = int((dark[:-1, :] & dark[1:, :]).sum())
            return (adj_h + adj_v) >= 4

    my = 1 if h >= 8 else 0
    mx = 1 if w >= 8 else 0
    inner = gray[my : h - my, mx : w - mx]
    if inner.size < 9:
        return False

    bg = float(np.percentile(inner, 88))
    flat = inner.ravel()
    # Check 5th-darkest pixel (not p02) so a small single digit ('0', '1') inside a wide cell is NEVER skipped
    k_dark = min(len(flat) - 1, 4 if (is_header or min(h, w) < 20) else 5)
    dark_ref = float(np.partition(flat, k_dark)[k_dark])
    if (bg - dark_ref) < (14.5 if is_header else 18.0):
        return False

    delta_thresh = 14.5 if (is_header or min(h, w) < 20) else 19.0
    dark = (bg - inner) > delta_thresh
    n_dark = int(dark.sum())
    ink_ratio = float(dark.mean())
    min_px = 3 if (is_header or min(h, w) < 18) else 5
    if n_dark < min_px or ink_ratio < 0.0004 or ink_ratio > 0.88:
        return False

    # Require at least 2 adjacent dark pixels (4-neighbor) to reject isolated JPEG salt-and-pepper noise
    if inner.shape[0] >= 2 and inner.shape[1] >= 2:
        adj_h = int((dark[:, :-1] & dark[:, 1:]).sum())
        adj_v = int((dark[:-1, :] & dark[1:, :]).sum())
        if (adj_h + adj_v) < 2:
            return False

    return True


def analyze_vertical_ditto_cell(
    crop: Image.Image,
    border_coords: tuple[int, int, int, int] | None = None,
) -> dict[str, float | bool | str]:
    """Analyze a cell interior for a continuous vertical ditto shaft ('|') or downward arrowhead ('↓').

    Strips outer left/right border shadow (~11% each side) so residual grid-line fringes never mask
    the thin vertical stroke, while using per-row width & top/bottom border entry to separate
    cross-cell ditto arrows from standalone handwritten '1's.
    """
    if border_coords is not None:
        l, t, r, b = border_coords
        gray = np.asarray(crop.convert("L"), dtype=np.float32)[t:b, l:r]
    else:
        gray = np.asarray(crop.convert("L"), dtype=np.float32)

    h, w = gray.shape
    if h < 12 or w < 12:
        return {"kind": "none"}

    mx = max(3, int(round(w * 0.11)))
    my = max(1, int(round(h * 0.04)))
    if (w - 2 * mx) < 8 or (h - 2 * my) < 8:
        return {"kind": "none"}

    inner = gray[my : h - my, mx : w - mx]
    ih, iw = inner.shape
    bg = float(np.percentile(inner, 85))
    dyn = bg - float(np.percentile(inner, 2))
    if dyn < 22.0:
        return {"kind": "none"}

    thresh = max(20.0, dyn * 0.35)
    dark = (bg - inner) > thresh
    row_has = dark.any(axis=1)
    y_cov = float(row_has.mean())

    band = max(2, int(round(ih * 0.12)))
    top_rows = np.where(row_has[:band])[0]
    bot_rows = np.where(row_has[ih - band :])[0] + (ih - band)
    touches_top = len(top_rows) >= max(1, band // 2)
    touches_bot = len(bot_rows) >= max(1, band // 2)

    if not touches_top and not touches_bot:
        return {"kind": "none"}

    row_widths: list[int] = []
    row_xcs: list[float] = []
    for y in range(ih):
        xs = np.where(dark[y])[0]
        if len(xs) == 0:
            continue
        row_widths.append(int(xs[-1] - xs[0]) + 1)
        row_xcs.append(float(xs.mean()))

    if len(row_widths) < max(5, int(ih * 0.45)):
        return {"kind": "none"}

    med_w = float(np.median(row_widths))
    p80_w = float(np.percentile(row_widths, 80))
    xc_std = float(np.std(row_xcs)) / float(iw)

    top_xcs = [float(np.where(dark[y])[0].mean()) for y in top_rows]
    bot_xcs = [float(np.where(dark[y])[0].mean()) for y in bot_rows]
    med_all_xc = (float(np.median(row_xcs)) + mx) / float(w)
    top_xc = ((float(np.median(top_xcs)) + mx) / float(w)) if top_xcs else med_all_xc
    bot_xc = ((float(np.median(bot_xcs)) + mx) / float(w)) if bot_xcs else med_all_xc

    # 1. Full-height continuous thin vertical shaft crossing both top and bottom borders
    if (
        touches_top
        and touches_bot
        and y_cov >= 0.80
        and med_w <= max(5.0, iw * 0.16)
        and p80_w <= max(8.0, iw * 0.24)
        and xc_std <= 0.12
    ):
        return {
            "kind": "shaft",
            "top_xc": top_xc,
            "bot_xc": bot_xc,
            "y_cov": y_cov,
            "med_w_ratio": med_w / float(iw),
            "xc_std": xc_std,
            "touches_top": True,
            "touches_bot": True,
        }

    # 2. Downward arrowhead terminator ('↓'): straight thin shaft entering top half + flared V/U head below
    if touches_top:
        mid_y = int(ih * 0.50)
        upper_ws: list[int] = []
        upper_xcs: list[float] = []
        for y in range(mid_y):
            xs = np.where(dark[y])[0]
            if len(xs) > 0:
                upper_ws.append(int(xs[-1] - xs[0]) + 1)
                upper_xcs.append(float(xs.mean()))
        lower_ws: list[int] = []
        lower_xcs: list[float] = []
        for y in range(mid_y, ih):
            xs = np.where(dark[y])[0]
            if len(xs) > 0:
                lower_ws.append(int(xs[-1] - xs[0]) + 1)
                lower_xcs.append(float(xs.mean()))

        upper_cov = len(upper_ws) / float(max(1, mid_y))
        if len(upper_ws) >= max(4, int(mid_y * 0.70)) and len(lower_ws) >= 3:
            u_med_w = float(np.median(upper_ws))
            u_p85_w = float(np.percentile(upper_ws, 85))
            u_std = float(np.std(upper_xcs)) / float(iw)
            u_xc = float(np.median(upper_xcs))
            l_max_w = float(max(lower_ws))
            l_xc = float(np.median(lower_xcs))
            if (
                upper_cov >= 0.72
                and u_med_w <= max(5.0, iw * 0.16)
                and u_p85_w <= max(8.0, iw * 0.24)
                and u_std <= 0.11
                and l_max_w >= max(u_med_w * 1.45, 7.5)
                and l_max_w <= iw * 0.72
                and abs(l_xc - u_xc) <= iw * 0.22
            ):
                return {
                    "kind": "arrowhead",
                    "top_xc": top_xc,
                    "bot_xc": (l_xc + mx) / float(w),
                    "y_cov": y_cov,
                    "med_w_ratio": u_med_w / float(iw),
                    "xc_std": u_std,
                    "touches_top": True,
                    "touches_bot": touches_bot,
                }

    # 3. Optional shaft start cap (vertical line starting inside top ditto cell and exiting bottom border)
    if (
        touches_bot
        and not touches_top
        and y_cov >= 0.55
        and med_w <= max(5.0, iw * 0.16)
        and p80_w <= max(8.0, iw * 0.24)
        and xc_std <= 0.10
    ):
        return {
            "kind": "shaft_start",
            "top_xc": med_all_xc,
            "bot_xc": bot_xc,
            "y_cov": y_cov,
            "med_w_ratio": med_w / float(iw),
            "xc_std": xc_std,
            "touches_top": False,
            "touches_bot": True,
        }

    return {"kind": "none"}


def is_vertical_ditto_crop(crop: Image.Image) -> bool:
    """Return True if a standalone cropped cell image is a vertical ditto shaft or downward arrowhead."""
    info = analyze_vertical_ditto_cell(crop, border_coords=None)
    kind = info.get("kind")
    if kind == "shaft":
        return float(info.get("y_cov", 0.0)) >= 0.84 and float(info.get("med_w_ratio", 1.0)) <= 0.15
    if kind == "arrowhead":
        return True
    return False


def is_vertical_arrow_only(
    crop: Image.Image,
    border_coords: tuple[int, int, int, int] | None = None,
) -> bool:
    """Detect standalone cells containing only an ultra-strict full-height vertical ditto line."""
    info = analyze_vertical_ditto_cell(crop, border_coords=border_coords)
    return (
        info.get("kind") == "shaft"
        and float(info.get("y_cov", 0.0)) >= 0.92
        and float(info.get("med_w_ratio", 1.0)) <= 0.11
        and float(info.get("xc_std", 1.0)) <= 0.05
    )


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
