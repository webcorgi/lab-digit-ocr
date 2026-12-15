"""Regression tests for real-world 12MP lab datasheet accuracy guards."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.inference import apply_column_decimal_consistency, resolve_vertical_ditto_arrows
from app.schemas import CellResult, FeedbackBatchRequest, FeedbackSampleInput
from app.table_structure import (
    analyze_vertical_ditto_cell,
    cell_has_ink,
    is_vertical_ditto_crop,
    strip_cell_border_coords,
)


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


def test_vertical_ditto_arrow_detection_and_autofill_excludes_training(tmp_path):
    """Continuous vertical ditto shaft + arrowhead ('|' ... '↓') must auto-fill from anchor '8'
    with trainable=False, while normal handwritten '1's remain untouched and trainable."""
    import base64
    import io
    from app.active_learning import ActiveLearningStore

    # Build realistic 106x62 crops with residual left-edge border line at x=3
    def _make_shaft_crop(xc: int = 50) -> Image.Image:
        im = Image.new("L", (106, 62), color=215)
        dr = ImageDraw.Draw(im)
        dr.line([(2, 0), (2, 61)], fill=90, width=2)  # residual left printed cell border!
        dr.line([(xc, 0), (xc, 61)], fill=55, width=3)  # continuous vertical ditto shaft
        return im

    def _make_arrowhead_crop(xc: int = 48) -> Image.Image:
        im = Image.new("L", (106, 62), color=215)
        dr = ImageDraw.Draw(im)
        dr.line([(2, 0), (2, 61)], fill=90, width=2)
        dr.line([(xc, 0), (xc, 44)], fill=55, width=3)
        dr.line([(xc - 12, 38), (xc, 48), (xc + 12, 38)], fill=55, width=3)
        return im

    def _make_real_one_crop(xc: int = 52) -> Image.Image:
        im = Image.new("L", (106, 62), color=215)
        dr = ImageDraw.Draw(im)
        dr.line([(xc, 16), (xc, 46)], fill=50, width=3)  # normal centered '1' with top/bottom margins
        return im

    shaft_geo = analyze_vertical_ditto_cell(_make_shaft_crop(50))
    head_geo = analyze_vertical_ditto_cell(_make_arrowhead_crop(48))
    one_geo = analyze_vertical_ditto_cell(_make_real_one_crop(52))

    assert shaft_geo["kind"] == "shaft"
    assert head_geo["kind"] == "arrowhead"
    assert one_geo["kind"] == "none"
    assert is_vertical_ditto_crop(_make_shaft_crop(50)) is True
    assert is_vertical_ditto_crop(_make_arrowhead_crop(48)) is True
    assert is_vertical_ditto_crop(_make_real_one_crop(52)) is False

    # Column 17: row 2='8' (anchor), rows 3..5=shafts misread as '1', row 6=arrowhead misread as '1'
    # Column 5: standalone normal '1's in rows 2..4 must remain '1' and trainable=True
    cells = [
        _make_num_cell(2, 17, "8", conf=0.99),
        _make_num_cell(3, 17, "1", conf=0.98),
        _make_num_cell(4, 17, "1", conf=0.97),
        _make_num_cell(5, 17, "1", conf=0.98),
        _make_num_cell(6, 17, "1", conf=0.92),
        _make_num_cell(2, 5, "1", conf=0.98),
        _make_num_cell(3, 5, "1", conf=0.97),
    ]
    geo_map = {
        "r3_c17_0": analyze_vertical_ditto_cell(_make_shaft_crop(50)),
        "r4_c17_0": analyze_vertical_ditto_cell(_make_shaft_crop(49)),
        "r5_c17_0": analyze_vertical_ditto_cell(_make_shaft_crop(48)),
        "r6_c17_0": analyze_vertical_ditto_cell(_make_arrowhead_crop(47)),
    }
    filled = resolve_vertical_ditto_arrows(cells, geo_map)
    assert filled == 4

    by_rc = {(c.row, c.col): c for c in cells}
    assert by_rc[(2, 17)].text == "8" and by_rc[(2, 17)].trainable is True and by_rc[(2, 17)].is_ditto is False
    for r in (3, 4, 5, 6):
        c = by_rc[(r, 17)]
        assert c.text == "8", f"Row {r} should auto-fill from anchor '8'"
        assert c.numeric_value == 8
        assert c.is_ditto is True
        assert c.trainable is False
        assert "ditto_arrow_autofill" in (c.review_reason or "")
    # Normal '1' column stays untouched & trainable
    assert by_rc[(2, 5)].text == "1" and by_rc[(2, 5)].trainable is True
    assert by_rc[(3, 5)].text == "1" and by_rc[(3, 5)].trainable is True

    # ActiveLearningStore must reject vertical ditto crops labeled '8' while saving real digit crops
    def _to_uri(im: Image.Image) -> str:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    store = ActiveLearningStore(tmp_path / "al")
    resp = store.save_batch(
        FeedbackBatchRequest(
            source_filename="test_sheet.jpg",
            samples=[
                FeedbackSampleInput(cell_id="r3_c17", original_text="1", corrected_text="8", confidence=0.98, crop_base64=_to_uri(_make_shaft_crop(50))),
                FeedbackSampleInput(cell_id="r6_c17", original_text="1", corrected_text="8", confidence=0.92, crop_base64=_to_uri(_make_arrowhead_crop(48))),
                FeedbackSampleInput(cell_id="r2_c5", original_text="7", corrected_text="1", confidence=0.81, crop_base64=_to_uri(_make_real_one_crop(52))),
            ],
        )
    )
    assert resp.saved_count == 1
    assert resp.rejected_count == 2


