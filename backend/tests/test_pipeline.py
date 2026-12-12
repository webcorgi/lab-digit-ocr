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
