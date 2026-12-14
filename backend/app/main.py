"""Stage 2: FastAPI CPU-Only Handwritten Digit OCR -> Excel (.xlsx) Service."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
from PIL import UnidentifiedImageError

from app.active_learning import ActiveLearningStore
from app.charset import ALLOWED_CHARS
from app.config import Settings, get_settings
from app.excel_exporter import build_batch_excel_bytes, build_excel_bytes
from app.inference import LabDigitOCREngine, ModelNotReadyError
from app.preprocessing import load_image_from_bytes
from app.schemas import (
    ExcelBatchExportRequest,
    ExcelCellInput,
    ExcelExportRequest,
    FeedbackBatchRequest,
    FeedbackBatchResponse,
    HealthResponse,
    RecognitionResponse,
)


def _split_cors_origins(origins: list[str]) -> tuple[list[str], str | None]:
    exact: list[str] = []
    regex_parts: list[str] = []
    for origin in origins:
        if "*" in origin:
            escaped = re.escape(origin).replace(r"\*", r"[a-zA-Z0-9-]+")
            regex_parts.append(f"^{escaped}$")
        else:
            exact.append(origin)
    combined_regex = "|".join(regex_parts) if regex_parts else None
    return exact, combined_regex


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description=(
            "Ultra-lightweight CPU-only ONNX handwritten numeric recognition API "
            "(YOLO11 + PARSeq/DigitCRNN) with Excel (.xlsx) export and Active Learning feedback."
        ),
    )

    exact_origins, origin_regex = _split_cors_origins(cfg.allowed_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=exact_origins,
        allow_origin_regex=origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    engine = LabDigitOCREngine(
        model_dir=cfg.model_dir,
        confidence_threshold=cfg.confidence_threshold,
        max_cells=cfg.max_cells_per_image,
    )
    al_store = ActiveLearningStore(
        storage_dir=cfg.active_learning_dir,
        retrain_min=cfg.retrain_min_samples,
        retrain_target=cfg.retrain_target_samples,
    )

    app.state.settings = cfg
    app.state.engine = engine
    app.state.al_store = al_store

    async def _read_validated_image(upload: UploadFile):
        raw = await upload.read(cfg.max_upload_bytes + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="업로드된 파일이 비어 있습니다.")
        if len(raw) > cfg.max_upload_bytes:
            max_mb = cfg.max_upload_bytes // (1024 * 1024)
            raise HTTPException(status_code=413, detail=f"이미지 용량은 최대 {max_mb}MB까지 허용됩니다.")
        try:
            return load_image_from_bytes(raw)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"지원하지 않거나 손상된 이미지 파일입니다: {exc}") from exc

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        al_count = al_store.count_samples()
        return HealthResponse(
            status="ok" if engine.recognizer_loaded else "models_missing",
            detector_loaded=engine.detector_loaded,
            detector_mode="yolo11_onnx" if engine.detector_loaded else "grid_fallback",
            recognizer_loaded=engine.recognizer_loaded,
            recognizer_architecture=engine.recognizer_architecture if engine.recognizer_loaded else None,
            allowed_chars=ALLOWED_CHARS,
            confidence_threshold=cfg.confidence_threshold,
            active_learning_samples=al_count,
            retrain_recommended=al_count >= cfg.retrain_min_samples,
        )

    @app.post("/api/v1/recognize", response_model=RecognitionResponse)
    async def recognize(
        file: UploadFile = File(...),
        mode: Literal["table", "single_sequence", "grid"] = Form("table"),
        confidence_threshold: float | None = Form(None),
    ) -> RecognitionResponse:
        if confidence_threshold is not None and not (0.0 <= confidence_threshold <= 1.0):
            raise HTTPException(status_code=422, detail="confidence_threshold는 0.0~1.0 범위여야 합니다.")

        image = await _read_validated_image(file)
        try:
            return engine.recognize_image(
                image=image,
                mode=mode,
                confidence_threshold=confidence_threshold,
            )
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/export-xlsx")
    def export_xlsx(payload: ExcelExportRequest) -> Response:
        xlsx_bytes = build_excel_bytes(payload)
        safe_name = re.sub(r"[^a-zA-Z0-9가-힣._-]", "_", payload.filename.strip()) or "lab_digits.xlsx"
        if not safe_name.lower().endswith(".xlsx"):
            safe_name += ".xlsx"
        encoded_name = quote(safe_name)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename=\"lab_digits.xlsx\"; filename*=UTF-8''{encoded_name}"
            },
        )

    @app.post("/api/v1/export-xlsx-batch")
    def export_xlsx_batch(payload: ExcelBatchExportRequest) -> Response:
        xlsx_bytes = build_batch_excel_bytes(payload)
        safe_name = re.sub(r"[^a-zA-Z0-9가-힣._-]", "_", payload.filename.strip()) or "lab_digits_batch.xlsx"
        if not safe_name.lower().endswith(".xlsx"):
            safe_name += ".xlsx"
        encoded_name = quote(safe_name)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename=\"lab_digits_batch.xlsx\"; filename*=UTF-8''{encoded_name}"
            },
        )

    @app.post("/api/v1/recognize-to-xlsx")
    async def recognize_to_xlsx(
        file: UploadFile = File(...),
        mode: Literal["table", "single_sequence", "grid"] = Query("table"),
        confidence_threshold: float | None = Query(None, ge=0.0, le=1.0),
    ) -> Response:
        """One-shot endpoint: upload image -> ONNX recognition -> direct `.xlsx` download."""
        image = await _read_validated_image(file)
        try:
            result = engine.recognize_image(
                image=image,
                mode=mode,
                confidence_threshold=confidence_threshold,
                include_all_crops=False,
            )
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        export_req = ExcelExportRequest(
            filename="lab_handwriting_result.xlsx",
            confidence_threshold=result.confidence_threshold,
            rows=result.rows,
            cols=result.cols,
            cells=[
                ExcelCellInput(
                    row=c.row,
                    col=c.col,
                    text=c.text,
                    confidence=c.confidence,
                    needs_review=c.needs_review,
                    edited=False,
                    original_text=c.text,
                )
                for c in result.cells
            ],
        )
        xlsx_bytes = build_excel_bytes(export_req)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="lab_handwriting_result.xlsx"'},
        )

    @app.post("/api/v1/feedback", response_model=FeedbackBatchResponse)
    def submit_feedback(payload: FeedbackBatchRequest) -> FeedbackBatchResponse:
        return al_store.save_batch(payload)

    @app.get("/api/v1/feedback/export", response_class=PlainTextResponse)
    def export_feedback() -> PlainTextResponse:
        content = al_store.read_export_jsonl()
        return PlainTextResponse(
            content=content,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="active_learning_feedback.jsonl"'},
        )

    return app


app = create_app()
