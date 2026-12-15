"""Stage 2: FastAPI CPU-Only Handwritten Lab Table OCR -> Excel (.xlsx) Service."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

from app.active_learning import ActiveLearningStore
from app.auth import (
    SlidingWindowRateLimiter,
    issue_session_token,
    verify_passcode,
    verify_session_token,
)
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
    RecognizeMode,
    RotationOption,
)


class LoginRequest(BaseModel):
    passcode: str = Field(..., min_length=1, max_length=64)


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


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
    is_prod = cfg.app_env == "production"
    app = FastAPI(
        title=cfg.app_name,
        version="2.1.0",
        description=(
            "Ultra-lightweight CPU-only ONNX lab datasheet OCR API "
            "(Auto-Orientation + Adaptive Merged Table + Hybrid Korean PP-OCRv5 & PARSeq-Tiny) "
            "with multi-sheet Excel (.xlsx) export and Active Learning feedback."
        ),
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    exact_origins, origin_regex = _split_cors_origins(cfg.allowed_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=exact_origins,
        allow_origin_regex=origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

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
    login_limiter = SlidingWindowRateLimiter(max_events=15, window_seconds=600)
    recognize_limiter = SlidingWindowRateLimiter(max_events=40, window_seconds=60)

    app.state.settings = cfg
    app.state.engine = engine
    app.state.al_store = al_store

    def require_session(request: Request) -> None:
        if not cfg.app_session_secret:
            return
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
        token = auth[7:].strip()
        if verify_session_token(token, cfg.app_session_secret) is None:
            raise HTTPException(status_code=401, detail="세션이 만료되었거나 올바르지 않습니다. 다시 로그인해 주세요.")

    def check_recognize_rate_limit(request: Request) -> None:
        ip = _client_ip(request)
        limited, retry = recognize_limiter.is_limited(ip)
        if limited:
            raise HTTPException(
                status_code=429,
                detail=f"요청이 너무 많습니다. {retry}초 후 다시 시도해 주세요.",
                headers={"Retry-After": str(retry)},
            )
        recognize_limiter.record(ip)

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
        det_mode = (
            "yolo11_onnx"
            if engine.detector_loaded
            else ("adaptive_table" if engine.korean_ocr_loaded else "grid_fallback")
        )
        return HealthResponse(
            status="ok" if engine.recognizer_loaded else "models_missing",
            detector_loaded=engine.detector_loaded,
            detector_mode=det_mode,
            recognizer_loaded=engine.recognizer_loaded,
            recognizer_architecture=engine.recognizer_architecture if engine.recognizer_loaded else None,
            doc_ori_loaded=engine.doc_ori_loaded,
            text_det_loaded=engine.text_det_loaded,
            korean_ocr_loaded=engine.korean_ocr_loaded,
            allowed_chars=ALLOWED_CHARS,
            confidence_threshold=cfg.confidence_threshold,
            active_learning_samples=al_count,
            retrain_recommended=al_count >= cfg.retrain_min_samples,
        )

    @app.post("/api/v1/auth/login")
    def auth_login(payload: LoginRequest, request: Request) -> dict:
        if not cfg.app_session_secret or not cfg.app_access_passcode:
            raise HTTPException(status_code=503, detail="인증 설정이 활성화되지 않았습니다.")
        ip = _client_ip(request)
        limited, retry = login_limiter.is_limited(ip)
        if limited:
            raise HTTPException(
                status_code=429,
                detail=f"로그인 시도가 너무 많습니다. {retry}초 후 다시 시도해 주세요.",
                headers={"Retry-After": str(retry)},
            )
        if not verify_passcode(payload.passcode, cfg.app_access_passcode):
            login_limiter.record(ip)
            raise HTTPException(status_code=401, detail="비밀번호가 올바르지 않습니다.")
        login_limiter.clear(ip)
        token, exp = issue_session_token(cfg.app_session_secret)
        return {
            "ok": True,
            "token": token,
            "expires_at": datetime.fromtimestamp(exp, tz=timezone.utc).isoformat(),
        }

    @app.get("/api/v1/auth/verify")
    def auth_verify(request: Request) -> dict:
        require_session(request)
        return {"authenticated": True}

    @app.post("/api/v1/recognize", response_model=RecognitionResponse, dependencies=[Depends(require_session), Depends(check_recognize_rate_limit)])
    async def recognize(
        file: UploadFile = File(...),
        mode: RecognizeMode = Form("table"),
        rotation: RotationOption = Form("auto"),
        confidence_threshold: float | None = Form(None),
    ) -> RecognitionResponse:
        if confidence_threshold is not None and not (0.0 <= confidence_threshold <= 1.0):
            raise HTTPException(status_code=422, detail="confidence_threshold는 0.0~1.0 범위여야 합니다.")

        image = await _read_validated_image(file)
        try:
            return engine.recognize_image(
                image=image,
                mode=mode,
                rotation=rotation,
                confidence_threshold=confidence_threshold,
            )
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/export-xlsx", dependencies=[Depends(require_session)])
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

    @app.post("/api/v1/export-xlsx-batch", dependencies=[Depends(require_session)])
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

    @app.post("/api/v1/recognize-to-xlsx", dependencies=[Depends(require_session), Depends(check_recognize_rate_limit)])
    async def recognize_to_xlsx(
        file: UploadFile = File(...),
        mode: RecognizeMode = Query("table"),
        rotation: RotationOption = Query("auto"),
        confidence_threshold: float | None = Query(None, ge=0.0, le=1.0),
    ) -> Response:
        """One-shot endpoint: upload image -> ONNX recognition -> direct `.xlsx` download."""
        image = await _read_validated_image(file)
        try:
            result = engine.recognize_image(
                image=image,
                mode=mode,
                rotation=rotation,
                confidence_threshold=confidence_threshold,
                include_all_crops=False,
            )
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        export_req = ExcelExportRequest(
            filename="lab_handwriting_result.xlsx",
            sheet_title=result.sheet_title_suggestion or "인식결과",
            confidence_threshold=result.confidence_threshold,
            rows=result.rows,
            cols=result.cols,
            metadata_lines=result.metadata_lines,
            detected_date=result.detected_date,
            cells=[
                ExcelCellInput(
                    row=c.row,
                    col=c.col,
                    row_span=c.row_span,
                    col_span=c.col_span,
                    cell_type=c.cell_type,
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

    @app.post("/api/v1/feedback", response_model=FeedbackBatchResponse, dependencies=[Depends(require_session)])
    def submit_feedback(payload: FeedbackBatchRequest) -> FeedbackBatchResponse:
        return al_store.save_batch(payload)

    @app.get("/api/v1/feedback/export", response_class=PlainTextResponse, dependencies=[Depends(require_session)])
    def export_feedback() -> PlainTextResponse:
        content = al_store.read_export_jsonl()
        return PlainTextResponse(
            content=content,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="active_learning_feedback.jsonl"'},
        )

    return app


app = create_app()
