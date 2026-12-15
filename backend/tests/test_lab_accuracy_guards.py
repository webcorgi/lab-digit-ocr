"""Regression tests for real-world 12MP lab datasheet accuracy guards."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.inference import apply_column_decimal_consistency
from app.schemas import CellResult
from app.table_structure import cell_has_ink, strip_cell_border_coords


def _make_num_cell(row: int, col: int, text: str, conf: float = 0.99) -> CellResult:
    try:
        num = float(text)
    except ValueError:
        num = None
    return CellResult(
        cell_id=f"r{row}_c{col}_0",
        row=row,
        col=col,
        row_span=1,
        col_span=1,
        cell_type="number",
        bbox=[0, 0, 100, 50],
        text=text,
        numeric_value=num,
        confidence=conf,
        char_confidences=[conf] * max(1, len(text)),
        needs_review=False,
        edited=False,
        original_text=text,
    )


def test_strip_cell_border_preserves_tall_edge_digit_one():
    """Printed full-height borders must be stripped, while a tall handwritten '1' near the left/right edge must survive."""
    w, h = 200, 120
    img = Image.new("L", (w, h), color=240)
    dr = ImageDraw.Draw(img)
    # 3px full-height printed borders on all 4 sides
    dr.rectangle([0, 0, w - 1, h - 1], outline=30, width=3)
    # Tall handwritten '1' at x=16..18 spanning 62% of cell height (NOT touching top/bottom quarters)
    dr.line([(17, 26), (17, 96)], fill=35, width=3)
    # Tall handwritten '1' near right edge at x=184
    dr.line([(184, 28), (184, 94)], fill=35, width=3)

    left, top, right, bot = strip_cell_border_coords(img)
    assert 3 <= left <= 8, f"Left border stripped too aggressively (ate '1' at x=17): left={left}"
    assert w - 8 <= right <= w - 3, f"Right border stripped too aggressively (ate '1' at x=184): right={right}"
    assert 3 <= top <= 8
    assert h - 8 <= bot <= h - 3


def test_column_decimal_consistency_recovers_faint_dots_and_preserves_integers():
    """Column-scale consensus recovers faint decimal dots without disturbing integer or mixed-scale columns."""
    cells: list[CellResult] = []
    # Col 1: Fixed 2-decimal acid column (12 cells ~2.00 + 2 faint-dot misses '204', '297')
    acid_vals = ["2.01", "1.98", "2.02", "1.98", "2.04", "2.08", "204", "2.05", "1.93", "1.97", "1.98", "297"]
    for r, v in enumerate(acid_vals, start=1):
        cells.append(_make_num_cell(r, 1, v))

    # Col 2: Fixed 1-decimal harvest weight column with 1 missed dot '3263'
    wt_vals = ["259.5", "275.0", "280.6", "316.8", "243.3", "3263", "271.9", "250.8", "300.7"]
    for r, v in enumerate(wt_vals, start=1):
        cells.append(_make_num_cell(r, 2, v))

    # Col 3: Integer column with 1 high-conf real decimal ('1.81') + 1 leading-speck dot ('.28')
    int_vals = [("152", 0.99), ("190", 0.99), ("1.81", 0.98), ("169", 0.99), ("172", 0.99), ("204", 0.99), (".28", 0.96), ("181", 0.99)]
    for r, (v, cf) in enumerate(int_vals, start=1):
        cells.append(_make_num_cell(r, 3, v, conf=cf))

    # Col 4: Mixed scale column (0 / 0.5 / 1 / 1.5 / 2 / 3) — must NOT be modified
    mix_vals = ["0", "0", "0.5", "1", "1.5", "2", "2.5", "3", "0", "0.5"]
    for r, v in enumerate(mix_vals, start=1):
        cells.append(_make_num_cell(r, 4, v))

    apply_column_decimal_consistency(cells)
    by_rc = {(c.row, c.col): c.text for c in cells}

    # Missed faint dots recovered cleanly
    assert by_rc[(7, 1)] == "2.04"
    assert by_rc[(12, 1)] == "2.97"
    assert by_rc[(6, 2)] == "326.3"

    # High-conf genuine '1.81' preserved; leading speck '.28' fixed to '28'
    assert by_rc[(3, 3)] == "1.81"
    assert by_rc[(7, 3)] == "28"

    # Mixed scale column untouched
    assert [by_rc[(r, 4)] for r in range(1, 11)] == mix_vals


def test_cell_has_ink_rejects_blank_gray_cell_and_keeps_small_digit():
    """Blank gray-shaded cells with residual border shading must be empty, while a small '1' must be kept."""
    # 1. Blank gray-shaded cell (like 과경/과고) with 3px printed border + soft 5px edge shadow
    blank = Image.new("L", (110, 68), color=196)
    dr = ImageDraw.Draw(blank)
    dr.rectangle([0, 0, 109, 67], outline=35, width=3)
    dr.rectangle([3, 3, 106, 64], outline=162, width=3)  # anti-aliased inner border shadow
    assert cell_has_ink(blank, is_header=False) is False

    # 2. Same gray-shaded cell containing a thin small handwritten '1'
    with_one = blank.copy()
    dr2 = ImageDraw.Draw(with_one)
    dr2.line([(54, 20), (54, 48)], fill=58, width=3)
    assert cell_has_ink(with_one, is_header=False) is True

