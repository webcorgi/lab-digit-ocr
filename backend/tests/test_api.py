"""FastAPI endpoint integration tests (/health, /recognize, /export-xlsx, /feedback)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
from openpyxl import load_workbook
from PIL import Image

from app.config import Settings
from app.main import create_app
from tests.conftest import create_ruled_table_image


def _make_test_client(model_dir: Path, al_dir: Path) -> TestClient:
    cfg = Settings(
        app_name="Test Lab OCR",
        model_dir=model_dir,
        active_learning_dir=al_dir,
        confidence_threshold=0.95,
        max_upload_bytes=5 * 1024 * 1024,
        max_cells_per_image=100,
        allowed_origins=["http://localhost:5173", "https://*.pages.dev"],
        retrain_min_samples=100,
        retrain_target_samples=200,
    )
    return TestClient(create_app(cfg))


def test_health_and_missing_model_503(tmp_path: Path):
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    client = _make_test_client(empty_models, tmp_path / "al")

    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "models_missing"
    assert body["recognizer_loaded"] is False
    assert body["allowed_chars"] == "0123456789.,-"

    png = create_ruled_table_image()
    rec = client.post("/api/v1/recognize", files={"file": ("sheet.png", png, "image/png")})
    assert rec.status_code == 503


def test_recognize_export_and_active_learning_endpoints(temp_onnx_models_dir: Path, tmp_path: Path):
    client = _make_test_client(temp_onnx_models_dir, tmp_path / "al")

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["detector_loaded"] is True
    assert health["recognizer_loaded"] is True

    # 1. Recognize table image
    png = create_ruled_table_image(rows=2, cols=2)
    rec = client.post(
        "/api/v1/recognize",
        files={"file": ("lab_sheet.png", png, "image/png")},
        data={"mode": "table", "confidence_threshold": "0.95"},
    )
    assert rec.status_code == 200
    data = rec.json()
    assert data["total_cells"] == 2
    assert data["cells"][0]["text"] == "-12.45"

    # 2. Export edited result to .xlsx
    export_res = client.post(
        "/api/v1/export-xlsx",
        json={
            "filename": "exp_result.xlsx",
            "rows": data["rows"],
            "cols": data["cols"],
            "confidence_threshold": 0.95,
            "cells": [
                {
                    "row": c["row"],
                    "col": c["col"],
                    "text": c["text"],
                    "confidence": c["confidence"],
                    "needs_review": c["needs_review"],
                    "edited": False,
                    "original_text": c["text"],
                }
                for c in data["cells"]
            ],
        },
    )
    assert export_res.status_code == 200
    assert "spreadsheetml" in export_res.headers["content-type"]
    wb = load_workbook(io.BytesIO(export_res.content))
    assert wb["인식결과"]["B2"].value == -12.45

    # 3. Direct one-shot recognize-to-xlsx endpoint
    direct = client.post(
        "/api/v1/recognize-to-xlsx",
        files={"file": ("lab_sheet.png", png, "image/png")},
    )
    assert direct.status_code == 200
    assert len(direct.content) > 1000

    # 4. Submit Active Learning feedback with valid crop + invalid label rejection
    crop_buf = io.BytesIO()
    Image.new("L", (64, 24), color=240).save(crop_buf, format="PNG")
    crop_uri = "data:image/png;base64," + base64.b64encode(crop_buf.getvalue()).decode("ascii")

    fb = client.post(
        "/api/v1/feedback",
        json={
            "source_filename": "lab_sheet.png",
            "samples": [
                {
                    "cell_id": "r0_c0_0",
                    "original_text": "-12.45",
                    "corrected_text": "-12.48",
                    "confidence": 0.84,
                    "crop_base64": crop_uri,
                },
                {
                    "cell_id": "r0_c1_1",
                    "original_text": "abc",
                    "corrected_text": "INVALID_ALPHA",
                    "confidence": 0.40,
                    "crop_base64": crop_uri,
                },
            ],
        },
    )
    assert fb.status_code == 200
    fb_body = fb.json()
    assert fb_body["saved_count"] == 1
    assert fb_body["rejected_count"] == 1
    assert fb_body["total_accumulated"] == 1
    assert fb_body["retrain_recommended"] is False

    exported_jsonl = client.get("/api/v1/feedback/export")
    assert exported_jsonl.status_code == 200
    assert "-12.48" in exported_jsonl.text


def test_cors_wildcard_supports_cloudflare_pages(temp_onnx_models_dir: Path, tmp_path: Path):
    client = _make_test_client(temp_onnx_models_dir, tmp_path / "al")
    res = client.options(
        "/api/v1/recognize",
        headers={
            "Origin": "https://lab-digit-ocr.pages.dev",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "https://lab-digit-ocr.pages.dev"


def test_batch_excel_export_creates_unique_sheets_and_consolidated_review(temp_onnx_models_dir: Path, tmp_path: Path):
    client = _make_test_client(temp_onnx_models_dir, tmp_path / "al")
    res = client.post(
        "/api/v1/export-xlsx-batch",
        json={
            "filename": "lab_batch.xlsx",
            "sheets": [
                {
                    "sheet_title": "exp_sheet.png",
                    "source_filename": "exp_sheet.png",
                    "confidence_threshold": 0.95,
                    "rows": 1,
                    "cols": 2,
                    "cells": [
                        {"row": 0, "col": 0, "text": "12.5", "confidence": 0.99, "needs_review": False},
                        {"row": 0, "col": 1, "text": "-0.4", "confidence": 0.88, "needs_review": True},
                    ],
                },
                {
                    "sheet_title": "exp_sheet.png",  # duplicate name must auto-deduplicate
                    "source_filename": "exp_sheet.png",
                    "confidence_threshold": 0.95,
                    "rows": 1,
                    "cols": 1,
                    "cells": [
                        {
                            "row": 0,
                            "col": 0,
                            "text": "99.1",
                            "confidence": 0.80,
                            "needs_review": False,
                            "edited": True,
                            "original_text": "99.7",
                        }
                    ],
                },
            ],
        },
    )
    assert res.status_code == 200
    assert "spreadsheetml" in res.headers["content-type"]
    wb = load_workbook(io.BytesIO(res.content))
    assert wb.sheetnames == ["exp_sheet", "exp_sheet_2", "검수필요목록"]
    assert wb["exp_sheet"]["B2"].value == 12.5
    assert wb["exp_sheet"]["C2"].value == -0.4
    assert wb["exp_sheet_2"]["B2"].value == 99.1
    assert wb["검수필요목록"].max_row == 3  # Header + 2 review/edited rows across both sheets


def test_recognize_accepts_manual_rotation_and_returns_upright_preview(temp_onnx_models_dir: Path, tmp_path: Path):
    client = _make_test_client(temp_onnx_models_dir, tmp_path / "al")
    png = create_ruled_table_image(rows=2, cols=2)
    rec = client.post(
        "/api/v1/recognize",
        files={"file": ("rotated_sheet.png", png, "image/png")},
        data={"mode": "table", "rotation": "90"},
    )
    assert rec.status_code == 200
    body = rec.json()
    assert body["applied_rotation"] == 90
    assert body["upright_image_base64"] is not None
    assert body["upright_image_base64"].startswith("data:image/jpeg;base64,")


def test_auth_gate_and_production_hardening(temp_onnx_models_dir: Path, tmp_path: Path):
    cfg = Settings(
        app_name="Prod Lab OCR",
        model_dir=temp_onnx_models_dir,
        active_learning_dir=tmp_path / "al",
        confidence_threshold=0.95,
        max_upload_bytes=5 * 1024 * 1024,
        max_cells_per_image=100,
        allowed_origins=[
            "https://lab.corg.app",
            "https://lab-digit-ocr.pages.dev",
            "https://*.lab-digit-ocr.pages.dev",
        ],
        retrain_min_samples=100,
        retrain_target_samples=200,
        app_env="production",
        app_session_secret="test-session-secret-0123456789abcdef",
        app_access_passcode="lab0",
    )
    client = TestClient(create_app(cfg))

    # Production disables Swagger/OpenAPI docs & attaches security headers
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    health = client.get("/health")
    assert health.status_code == 200
    assert health.headers.get("x-content-type-options") == "nosniff"
    assert health.headers.get("x-frame-options") == "DENY"

    # Strict CORS allows lab.corg.app and rejects unrelated pages.dev origin
    ok_cors = client.options(
        "/api/v1/recognize",
        headers={"Origin": "https://lab.corg.app", "Access-Control-Request-Method": "POST"},
    )
    assert ok_cors.headers.get("access-control-allow-origin") == "https://lab.corg.app"
    bad_cors = client.options(
        "/api/v1/recognize",
        headers={"Origin": "https://evil.pages.dev", "Access-Control-Request-Method": "POST"},
    )
    assert bad_cors.headers.get("access-control-allow-origin") is None

    # Unauthenticated calls to protected routes return 401
    png = create_ruled_table_image(rows=2, cols=2)
    assert client.post("/api/v1/recognize", files={"file": ("s.png", png, "image/png")}).status_code == 401
    assert client.get("/api/v1/auth/verify").status_code == 401
    assert (
        client.post(
            "/api/v1/recognize",
            files={"file": ("s.png", png, "image/png")},
            headers={"Authorization": "Bearer v1.9999999999.deadbeef.tampered"},
        ).status_code
        == 401
    )

    # Wrong passcode returns 401; correct passcode mints signed session token
    assert client.post("/api/v1/auth/login", json={"passcode": "wrong"}).status_code == 401
    login = client.post("/api/v1/auth/login", json={"passcode": "lab0"})
    assert login.status_code == 200
    token = login.json()["token"]
    assert token.startswith("v1.")

    # Valid Bearer token unlocks /auth/verify and /recognize
    assert client.get("/api/v1/auth/verify", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    rec = client.post(
        "/api/v1/recognize",
        files={"file": ("s.png", png, "image/png")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert rec.status_code == 200


def test_excel_export_summary_rows_average_and_stdev(temp_onnx_models_dir: Path, tmp_path: Path):
    client = _make_test_client(temp_onnx_models_dir, tmp_path / "al")
    res = client.post(
        "/api/v1/export-xlsx",
        json={
            "filename": "summary_lab.xlsx",
            "sheet_title": "골든볼",
            "confidence_threshold": 0.95,
            "rows": 4,
            "cols": 3,
            "metadata_lines": ["품종: 골든볼"],
            "include_axis_headers": False,
            "include_summary_rows": True,
            "cells": [
                {"row": 0, "col": 0, "cell_type": "header", "text": "번호"},
                {"row": 0, "col": 1, "cell_type": "header", "text": "과중(g)"},
                {"row": 0, "col": 2, "cell_type": "header", "text": "당도(Brix)"},
                {"row": 1, "col": 0, "cell_type": "number", "text": "1"},
                {"row": 1, "col": 1, "cell_type": "number", "text": "325.9"},
                {"row": 1, "col": 2, "cell_type": "number", "text": "12.5"},
                {"row": 2, "col": 0, "cell_type": "number", "text": "2"},
                {"row": 2, "col": 1, "cell_type": "number", "text": "291.0"},
                {"row": 2, "col": 2, "cell_type": "number", "text": "13.3"},
                {"row": 3, "col": 0, "cell_type": "number", "text": "3"},
                {"row": 3, "col": 1, "cell_type": "number", "text": "289.1"},
                {"row": 3, "col": 2, "cell_type": "empty", "text": ""},
            ],
        },
    )
    assert res.status_code == 200
    wb = load_workbook(io.BytesIO(res.content))
    ws = wb["골든볼"]
    # Row 1: metadata banner, Row 2: header, Rows 3..5: data, Row 6: AVERAGE, Row 7: STDEV
    assert ws["A6"].value == "평균 (AVG)"
    assert ws["B6"].value == "=AVERAGE(B3:B5)"
    assert ws["C6"].value == "=AVERAGE(C3:C5)"
    assert ws["A7"].value == "표준편차 (STDEV)"
    assert ws["B7"].value == "=STDEV(B3:B5)"
    assert ws["C7"].value == "=STDEV(C3:C5)"

    # Batch export also respects include_summary_rows on axis-header numeric sheets
    batch = client.post(
        "/api/v1/export-xlsx-batch",
        json={
            "filename": "batch_summary.xlsx",
            "sheets": [
                {
                    "sheet_title": "Matrix",
                    "source_filename": "m.png",
                    "rows": 2,
                    "cols": 2,
                    "include_axis_headers": True,
                    "include_summary_rows": True,
                    "cells": [
                        {"row": 0, "col": 0, "cell_type": "number", "text": "10"},
                        {"row": 0, "col": 1, "cell_type": "number", "text": "20"},
                        {"row": 1, "col": 0, "cell_type": "number", "text": "30"},
                        {"row": 1, "col": 1, "cell_type": "text", "text": "memo"},
                    ],
                }
            ],
        },
    )
    assert batch.status_code == 200
    bwb = load_workbook(io.BytesIO(batch.content))
    bws = bwb["Matrix"]
    # Row 1: Col headers, Rows 2..3: data, Row 4: AVERAGE, Row 5: STDEV
    assert bws["A4"].value == "평균 (AVG)"
    assert bws["B4"].value == "=AVERAGE(B2:B3)"
    assert bws["C4"].value == "=AVERAGE(C2:C3)"
    assert bws["A5"].value == "표준편차 (STDEV)"
    assert bws["B5"].value == "=STDEV(B2:B3)"
    assert bws["C5"].value is None  # Only 1 numeric value in col C -> no STDEV formula (#DIV/0! avoided)




