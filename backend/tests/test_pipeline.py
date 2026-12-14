"""End-to-end tests for ONNXRuntime CPU inference, grid clustering, and Excel generation."""

from __future__ import annotations

import io
from pathlib import Path

from openpyxl import load_workbook

from app.excel_exporter import build_excel_bytes
from app.inference import LabDigitOCREngine
from app.preprocessing import DetectedBox, cluster_boxes_to_grid, load_image_from_bytes
from app.schemas import ExcelCellInput, ExcelExportRequest
from tests.conftest import create_ruled_table_image, make_ctc_logits_for_text, write_constant_onnx_model


def test_cluster_boxes_to_grid_handles_sparse_cells():
    boxes = [
        DetectedBox(10, 10, 90, 40),    # row 0, col 0
        DetectedBox(220, 14, 300, 42),  # row 0, col 2 (col 1 skipped)
        DetectedBox(110, 80, 195, 110), # row 1, col 1
        DetectedBox(218, 82, 305, 112), # row 1, col 2
    ]
    clustered = cluster_boxes_to_grid(boxes)
    coords = [(b.row, b.col) for b in clustered]
    assert coords == [(0, 0), (0, 2), (1, 1), (1, 2)]


def test_onnx_engine_runs_detector_and_recognizer_on_cpu(temp_onnx_models_dir: Path):
    engine = LabDigitOCREngine(model_dir=temp_onnx_models_dir, confidence_threshold=0.95)
    assert engine.detector_loaded is True
    assert engine.recognizer_loaded is True

    img = load_image_from_bytes(create_ruled_table_image(rows=2, cols=2))
    res = engine.recognize_image(img, mode="table")
    assert res.detector_used == "yolo11_onnx"
    assert res.total_cells == 2
    assert res.low_confidence_count == 0
    assert [c.text for c in res.cells] == ["-12.45", "-12.45"]
    assert [c.numeric_value for c in res.cells] == [-12.45, -12.45]

    # Grid fallback mode detects all 4 ruled cells
    grid_res = engine.recognize_image(img, mode="grid")
    assert grid_res.detector_used == "grid_fallback"
    assert grid_res.rows == 2
    assert grid_res.cols == 2
    assert grid_res.total_cells == 4


def test_low_confidence_cell_flags_active_learning(temp_onnx_models_dir: Path):
    # Replace recognizer with low-confidence logits (< 95%)
    low_logits = make_ctc_logits_for_text("98.7", timesteps=32, peak_logit=1.0)
    write_constant_onnx_model(
        path=temp_onnx_models_dir / "recognizer.onnx",
        input_name="image",
        input_shape=[1, 1, 32, 128],
        output_name="logits",
        output_array=low_logits,
    )
    engine = LabDigitOCREngine(model_dir=temp_onnx_models_dir, confidence_threshold=0.95)
    img = load_image_from_bytes(create_ruled_table_image(rows=1, cols=1))
    res = engine.recognize_image(img, mode="single_sequence")

    assert res.total_cells == 1
    assert res.low_confidence_count == 1
    assert res.cells[0].needs_review is True
    assert res.cells[0].crop_base64 is not None
    assert res.cells[0].crop_base64.startswith("data:image/png;base64,")


def test_excel_exporter_writes_numbers_highlights_and_formula_safety():
    req = ExcelExportRequest(
        filename="lab_exp_01.xlsx",
        confidence_threshold=0.95,
        rows=2,
        cols=2,
        cells=[
            ExcelCellInput(row=0, col=0, text="12.34", confidence=0.99, needs_review=False),
            ExcelCellInput(row=0, col=1, text="-1,000.5", confidence=0.82, needs_review=True),
            ExcelCellInput(row=1, col=0, text="=SUM(A1:A2)", confidence=0.70, needs_review=True),
            ExcelCellInput(
                row=1,
                col=1,
                text="45.6",
                confidence=0.80,
                needs_review=False,
                edited=True,
                original_text="45.8",
            ),
        ],
    )
    xlsx_bytes = build_excel_bytes(req)
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["인식결과", "검수필요목록"]

    ws = wb["인식결과"]
    assert ws["B2"].value == 12.34
    assert ws["C2"].value == -1000.5
    assert ws["C2"].fill.start_color.rgb.endswith("FEF3C7")  # Amber warning highlight
    assert ws["B3"].value == "'=SUM(A1:A2)"  # Formula injection neutralized
    assert ws["C3"].value == 45.6
    assert ws["C3"].fill.start_color.rgb.endswith("DBEAFE")  # User-edited highlight

    ws_rev = wb["검수필요목록"]
    assert ws_rev.max_row == 4  # Header + 3 review/edited entries


def test_excel_exporter_preserves_merged_cells_headers_and_metadata():
    req = ExcelExportRequest(
        filename="apple_lab_sheet.xlsx",
        sheet_title="골든볼_2026-12-10",
        confidence_threshold=0.95,
        rows=3,
        cols=3,
        metadata_lines=["2026 사과 국내육성 신품종 이화학특성(시험)", "실험일자: 2026-12-10"],
        detected_date="2026-12-10",
        cells=[
            ExcelCellInput(row=0, col=0, row_span=2, col_span=1, cell_type="header", text="Sr.", confidence=0.99),
            ExcelCellInput(row=0, col=1, row_span=1, col_span=2, cell_type="header", text="과중 (g)", confidence=0.98),
            ExcelCellInput(row=1, col=1, row_span=1, col_span=1, cell_type="header", text="수확일", confidence=0.97),
            ExcelCellInput(row=1, col=2, row_span=1, col_span=1, cell_type="header", text="실험일", confidence=0.97),
            ExcelCellInput(row=2, col=0, row_span=1, col_span=1, cell_type="number", text="1", confidence=0.99),
            ExcelCellInput(row=2, col=1, row_span=1, col_span=1, cell_type="number", text="325.9", confidence=0.99),
            ExcelCellInput(row=2, col=2, row_span=1, col_span=1, cell_type="number", text="319.3", confidence=0.88, needs_review=True),
        ],
    )
    xlsx_bytes = build_excel_bytes(req)
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    ws = wb["골든볼_2026-12-10"]

    # Metadata sits at row 1 & 2, table starts cleanly at row 3 col A (no fake Row 1/Col 1 headers)
    assert ws["A1"].value == "2026 사과 국내육성 신품종 이화학특성(시험)"
    assert ws["A2"].value == "실험일자: 2026-12-10"
    assert ws["A3"].value == "Sr."
    assert ws["B3"].value == "과중 (g)"
    assert ws["B4"].value == "수확일"
    assert ws["C4"].value == "실험일"
    assert ws["A5"].value == 1
    assert ws["B5"].value == 325.9
    assert ws["C5"].value == 319.3
    assert ws["C5"].fill.start_color.rgb.endswith("FEF3C7")

    merged_ranges = {str(r) for r in ws.merged_cells.ranges}
    assert "A1:C1" in merged_ranges
    assert "A2:C2" in merged_ranges
    assert "A3:A4" in merged_ranges
    assert "B3:C3" in merged_ranges


def test_keystone_rectification_recovers_perspective_trapezoid_table():
    from PIL import Image, ImageDraw
    from app.table_structure import (
        _solve_perspective_coeffs,
        detect_adaptive_table_with_merges,
        rectify_keystone_and_deskew,
    )

    # Create a crisp 8x6 ruled table at high smartphone-like resolution (1400x900)
    w, h = 1400, 900
    img = Image.new("RGB", (w, h), (242, 242, 242))
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 120, 120, 1280, 780
    rows, cols = 8, 6
    for r in range(rows + 1):
        y = int(y0 + r * (y1 - y0) / rows)
        draw.line([(x0, y), (x1, y)], fill=(30, 30, 30), width=3)
    for c in range(cols + 1):
        x = int(x0 + c * (x1 - x0) / cols)
        draw.line([(x, y0), (x, y1)], fill=(30, 30, 30), width=3)

    # Warp with camera trapezoid perspective (~4% keystone)
    dst = [(0.0, 0.0), (w - 1.0, 0.0), (w - 1.0, h - 1.0), (0.0, h - 1.0)]
    src = [(-w * 0.035, 0.0), (w * 1.035, 0.0), (w * 0.965, h - 1.0), (w * 0.035, h - 1.0)]
    warped = img.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        _solve_perspective_coeffs(dst, src),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(242, 242, 242),
    )

    fixed, _, k = rectify_keystone_and_deskew(warped)
    assert abs(k) >= 0.02
    regions, _, (n_rows, n_cols) = detect_adaptive_table_with_merges(fixed)
    assert n_rows == rows
    assert n_cols == cols
    assert len(regions) == rows * cols


def test_deep_border_stripping_whitening_and_ink_detection():
    import numpy as np
    from PIL import Image, ImageDraw
    from app.table_structure import (
        cell_has_ink,
        clean_cell_crop,
        split_two_line_header_crop,
        strip_cell_border_coords,
    )

    # 1. Thick 4px borders around a gray-shaded cell with a faint pencil digit
    cell = Image.new("RGB", (80, 48), (155, 155, 155))
    dr = ImageDraw.Draw(cell)
    dr.rectangle([0, 0, 79, 47], outline=(25, 25, 25), width=4)
    dr.text((34, 16), "0", fill=(95, 95, 95))

    l, t, r, b = strip_cell_border_coords(cell)
    assert l >= 4 and t >= 4 and r <= 76 and b <= 44
    assert cell_has_ink(cell) is True

    whitened = clean_cell_crop(cell, whiten=True)
    arr = np.asarray(whitened.convert("L"))
    assert float(np.percentile(arr, 90)) >= 225.0  # Gray shading lifted to bright paper

    # 2. Truly blank gray-shaded cell with borders must NOT trigger ink
    blank = Image.new("RGB", (80, 48), (155, 155, 155))
    ImageDraw.Draw(blank).rectangle([0, 0, 79, 47], outline=(25, 25, 25), width=4)
    assert cell_has_ink(blank) is False

    # 3. 2-line stacked header splitter separates top & bottom ink bands cleanly
    hdr = Image.new("RGB", (80, 52), (240, 240, 240))
    hdr_d = ImageDraw.Draw(hdr)
    hdr_d.rectangle([15, 6, 65, 16], fill=(35, 35, 35))
    hdr_d.rectangle([18, 34, 62, 44], fill=(35, 35, 35))
    parts = split_two_line_header_crop(hdr)
    assert len(parts) == 2


def test_normalize_numeric_prediction_fixes_ocr_artifacts():
    from app.inference import normalize_numeric_prediction

    assert normalize_numeric_prediction("13,3") == "13.3"
    assert normalize_numeric_prediction("1,70") == "1.70"
    assert normalize_numeric_prediction("1,000.5") == "1,000.5"
    assert normalize_numeric_prediction("141-") == "141"
    assert normalize_numeric_prediction("201.") == "201"
    assert normalize_numeric_prediction("2.22.") == "2.22"
    assert normalize_numeric_prediction("-12.45") == "-12.45"
    assert normalize_numeric_prediction("...") == ""
    assert normalize_numeric_prediction("-") == ""



