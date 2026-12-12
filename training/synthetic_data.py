"""Synthetic Lab Handwritten Numeric Table & Cell Dataset Generator.

Generates realistic training & validation samples for both:
  1. YOLO11 cell detector (`images/{train,val}`, `labels/{train,val}`, `dataset.yaml`)
  2. Numeric sequence recognizer (`crops/*.png`, `train.csv`, `val.csv`)
  3. Sample ruled lab measurement sheet (`--sample-sheet path.png`) for end-to-end UI testing

All generated labels strictly obey ALLOWED_CHARS (`0123456789.,-`).
Uses only Pillow + NumPy so it works anywhere without OpenCV or PyTorch.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from charset import validate_numeric_label


def _load_candidate_fonts(sizes: tuple[int, ...] = (20, 24, 28, 32)) -> list[ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Discover system sans/serif/handwriting-like TrueType fonts with graceful fallback."""
    font_candidates = [
        # Windows fonts
        "C:/Windows/Fonts/segoesc.ttf",
        "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/comic.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/consola.ttf",
        # Linux / Colab fonts
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        # macOS fonts
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    loaded: list[ImageFont.FreeTypeFont | ImageFont.ImageFont] = []
    for path in font_candidates:
        if Path(path).exists():
            for sz in sizes:
                try:
                    loaded.append(ImageFont.truetype(path, sz))
                except OSError:
                    continue
    if not loaded:
        loaded.append(ImageFont.load_default())
    return loaded


def sample_lab_number(rng: random.Random) -> str:
    """Generate a realistic scientific/lab numeric measurement string."""
    pattern = rng.choices(
        ["decimal", "negative_decimal", "integer", "comma_thousands", "small_decimal"],
        weights=[0.38, 0.22, 0.18, 0.12, 0.10],
        k=1,
    )[0]
    if pattern == "decimal":
        val = rng.uniform(0.01, 999.99)
        dec = rng.choice([1, 2, 3])
        text = f"{val:.{dec}f}"
    elif pattern == "negative_decimal":
        val = rng.uniform(0.01, 250.0)
        dec = rng.choice([1, 2, 3])
        text = f"-{val:.{dec}f}"
    elif pattern == "integer":
        sign = "-" if rng.random() < 0.2 else ""
        text = f"{sign}{rng.randint(0, 9999)}"
    elif pattern == "comma_thousands":
        val = rng.randint(1000, 99999)
        if rng.random() < 0.5:
            text = f"{val:,}.{rng.randint(0, 99):02d}"
        else:
            text = f"{val:,}"
    else:
        val = rng.uniform(0.0001, 0.9999)
        sign = "-" if rng.random() < 0.3 else ""
        text = f"{sign}{val:.4f}"

    assert validate_numeric_label(text), f"Invalid generated label: {text}"
    return text


def _draw_jittered_text(
    canvas: Image.Image,
    text: str,
    x: int,
    y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    rng: random.Random,
    ink_color: int,
) -> tuple[int, int, int, int]:
    """Render each character with slight per-glyph vertical/spacing jitter like handwriting."""
    draw = ImageDraw.Draw(canvas)
    cursor_x = x
    min_x, min_y = canvas.width, canvas.height
    max_x, max_y = 0, 0

    for ch in text:
        dy = rng.randint(-2, 2)
        bbox = draw.textbbox((cursor_x, y + dy), ch, font=font)
        draw.text((cursor_x, y + dy), ch, fill=ink_color, font=font)
        min_x = min(min_x, bbox[0])
        min_y = min(min_y, bbox[1])
        max_x = max(max_x, bbox[2])
        max_y = max(max_y, bbox[3])
        advance = max(4, bbox[2] - bbox[0]) + rng.randint(0, 2)
        cursor_x += advance

    return (
        max(0, min_x - 2),
        max(0, min_y - 2),
        min(canvas.width, max_x + 2),
        min(canvas.height, max_y + 2),
    )


def _apply_paper_degradation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply subtle real-world scan/phone photo artifacts (tilt, blur, grain, lighting)."""
    angle = rng.uniform(-1.8, 1.8)
    bg_val = rng.randint(232, 252)
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_val)

    arr = np.asarray(img, dtype=np.float32)
    # Gentle uneven lighting gradient
    h, w = arr.shape
    grad_x = np.linspace(rng.uniform(-10, 6), rng.uniform(-6, 10), w, dtype=np.float32)
    grad_y = np.linspace(rng.uniform(-8, 6), rng.uniform(-6, 8), h, dtype=np.float32)
    arr = arr + grad_x[None, :] + grad_y[:, None]

    # Sensor noise
    noise_sigma = rng.uniform(1.5, 6.0)
    arr = arr + np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, noise_sigma, size=arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)

    if rng.random() < 0.35:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return out


def render_cell_crop(
    text: str,
    fonts: list[ImageFont.FreeTypeFont | ImageFont.ImageFont],
    rng: random.Random,
    width: int = 128,
    height: int = 32,
) -> Image.Image:
    """Render a single cropped numeric cell image (128x32 grayscale)."""
    bg_val = rng.randint(230, 255)
    canvas = Image.new("L", (width * 2, height * 2), color=bg_val)
    font = rng.choice(fonts)
    ink = rng.randint(15, 85)

    start_x = rng.randint(10, 30)
    start_y = rng.randint(8, 18)
    x1, y1, x2, y2 = _draw_jittered_text(canvas, text, start_x, start_y, font, rng, ink)

    # Occasional partial border artifact (like a real table grid crop)
    draw = ImageDraw.Draw(canvas)
    if rng.random() < 0.25:
        border_ink = rng.randint(90, 160)
        draw.line([(0, 1), (canvas.width, 1)], fill=border_ink, width=1)
    if rng.random() < 0.25:
        border_ink = rng.randint(90, 160)
        draw.line([(1, 0), (1, canvas.height)], fill=border_ink, width=1)

    pad_x = rng.randint(4, 14)
    pad_y = rng.randint(3, 10)
    crop = canvas.crop(
        (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(canvas.width, x2 + pad_x),
            min(canvas.height, y2 + pad_y),
        )
    )
    crop = _apply_paper_degradation(crop, rng)
    return crop.resize((width, height), Image.Resampling.BILINEAR)


def render_table_sheet(
    fonts: list[ImageFont.FreeTypeFont | ImageFont.ImageFont],
    rng: random.Random,
    rows: int | None = None,
    cols: int | None = None,
    img_size: tuple[int, int] = (960, 720),
    degrade: bool = True,
) -> tuple[Image.Image, list[dict]]:
    """Render a ruled lab datasheet with handwritten-style numeric cells.

    Returns:
        (PIL grayscale image, list of annotations with keys: row, col, text, bbox_xyxy)
    """
    w, h = img_size
    n_rows = rows or rng.randint(4, 8)
    n_cols = cols or rng.randint(3, 6)

    bg_val = rng.randint(240, 255)
    canvas = Image.new("L", (w, h), color=bg_val)
    draw = ImageDraw.Draw(canvas)

    margin_x = rng.randint(45, 75)
    margin_y = rng.randint(55, 85)
    table_w = w - 2 * margin_x
    table_h = h - 2 * margin_y
    cell_w = table_w / n_cols
    cell_h = table_h / n_rows

    line_color = rng.randint(40, 100)
    line_width = rng.choice([2, 3])

    # Draw outer & inner grid lines
    for r in range(n_rows + 1):
        y = int(round(margin_y + r * cell_h))
        draw.line([(margin_x, y), (w - margin_x, y)], fill=line_color, width=line_width)
    for c in range(n_cols + 1):
        x = int(round(margin_x + c * cell_w))
        draw.line([(x, margin_y), (x, h - margin_y)], fill=line_color, width=line_width)

    annotations: list[dict] = []
    for r in range(n_rows):
        for c in range(n_cols):
            # Leave ~8% cells empty (realistic lab logs)
            if rng.random() < 0.08 and not (r == 0 and c == 0):
                continue
            text = sample_lab_number(rng)
            font = rng.choice(fonts)
            ink = rng.randint(15, 75)

            cx0 = int(round(margin_x + c * cell_w))
            cy0 = int(round(margin_y + r * cell_h))
            cx1 = int(round(margin_x + (c + 1) * cell_w))
            cy1 = int(round(margin_y + (r + 1) * cell_h))

            # Estimate text placement inside cell safely
            pad_x = max(8, int(cell_w * 0.08))
            pad_y = max(6, int(cell_h * 0.18))
            tx = cx0 + pad_x + rng.randint(0, max(1, int(cell_w * 0.08)))
            ty = cy0 + pad_y + rng.randint(0, max(1, int(cell_h * 0.1)))

            bx1, by1, bx2, by2 = _draw_jittered_text(canvas, text, tx, ty, font, rng, ink)
            # Clip bbox strictly within cell interior
            bx1 = max(cx0 + 2, bx1)
            by1 = max(cy0 + 2, by1)
            bx2 = min(cx1 - 2, bx2)
            by2 = min(cy1 - 2, by2)
            if bx2 > bx1 + 4 and by2 > by1 + 4:
                annotations.append(
                    {
                        "row": r,
                        "col": c,
                        "text": text,
                        "bbox_xyxy": [bx1, by1, bx2, by2],
                    }
                )

    if degrade:
        # Keep slight noise/blur without large rotation so YOLO bboxes stay exact
        arr = np.asarray(canvas, dtype=np.float32)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, rng.uniform(1.5, 4.5), arr.shape)
        canvas = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
        if rng.random() < 0.3:
            canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.5))

    return canvas, annotations


def generate_recognizer_dataset(out_dir: Path, num_train: int, num_val: int, seed: int) -> None:
    rng = random.Random(seed)
    fonts = _load_candidate_fonts()
    img_dir = out_dir / "recognizer" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    for split, count in [("train", num_train), ("val", num_val)]:
        csv_path = out_dir / "recognizer" / f"{split}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "label"])
            for idx in range(count):
                text = sample_lab_number(rng)
                img = render_cell_crop(text, fonts, rng)
                fname = f"{split}_{idx:06d}.png"
                img.save(img_dir / fname)
                writer.writerow([fname, text])
        print(f"[Synthetic Recognizer] Generated {count} {split} crops -> {csv_path}")


def generate_detector_dataset(out_dir: Path, num_train: int, num_val: int, seed: int) -> None:
    rng = random.Random(seed + 101)
    fonts = _load_candidate_fonts(sizes=(22, 26, 30))
    base = out_dir / "detector"

    for split, count in [("train", num_train), ("val", num_val)]:
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            sheet, anns = render_table_sheet(fonts, rng)
            w, h = sheet.size
            stem = f"sheet_{split}_{idx:05d}"
            sheet.save(img_dir / f"{stem}.png")

            lines: list[str] = []
            for ann in anns:
                x1, y1, x2, y2 = ann["bbox_xyxy"]
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[Synthetic Detector] Generated {count} {split} sheets -> {img_dir}")

    yaml_text = (
        f"path: {base.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: number_cell\n"
    )
    (base / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"[Synthetic Detector] Wrote YOLO11 dataset.yaml -> {base / 'dataset.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic lab handwritten numeric datasets.")
    parser.add_argument("--task", choices=["all", "recognizer", "detector", "sample"], default="all")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--rec-train", type=int, default=4000, help="Number of training crops for recognizer")
    parser.add_argument("--rec-val", type=int, default=500, help="Number of validation crops for recognizer")
    parser.add_argument("--det-train", type=int, default=300, help="Number of training sheets for YOLO11")
    parser.add_argument("--det-val", type=int, default=60, help="Number of validation sheets for YOLO11")
    parser.add_argument("--sample-sheet", type=Path, default=None, help="Output path for single demo table PNG")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.sample_sheet is not None or args.task == "sample":
        rng = random.Random(args.seed)
        fonts = _load_candidate_fonts(sizes=(26, 28))
        out_path = args.sample_sheet or (args.out_dir / "sample_lab_table.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet, anns = render_table_sheet(fonts, rng, rows=5, cols=4, degrade=True)
        sheet.save(out_path)
        print(f"Saved sample lab table ({len(anns)} cells) -> {out_path}")
        if args.task == "sample":
            return

    if args.task in ("all", "recognizer"):
        generate_recognizer_dataset(args.out_dir, args.rec_train, args.rec_val, args.seed)
    if args.task in ("all", "detector"):
        generate_detector_dataset(args.out_dir, args.det_train, args.det_val, args.seed)


if __name__ == "__main__":
    main()
