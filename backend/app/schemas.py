"""Pydantic schemas for OCR recognition, Excel export, and Active Learning."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "models_missing"]
    detector_loaded: bool
    detector_mode: Literal["yolo11_onnx", "grid_fallback"]
    recognizer_loaded: bool
    recognizer_architecture: str | None = None
    allowed_chars: str
    confidence_threshold: float
    active_learning_samples: int
    retrain_recommended: bool


class CellResult(BaseModel):
    cell_id: str
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    bbox: list[int] = Field(min_length=4, max_length=4, description="[x1, y1, x2, y2] pixel coordinates")
    text: str
    numeric_value: float | int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    char_confidences: list[float] = Field(default_factory=list)
    needs_review: bool
    review_reason: str | None = None
    crop_base64: str | None = None
    edited: bool = False
    original_text: str | None = None


class RecognitionResponse(BaseModel):
    image_width: int
    image_height: int
    rows: int
    cols: int
    detector_used: Literal["yolo11_onnx", "grid_fallback", "single_sequence"]
    recognizer_architecture: str
    confidence_threshold: float
    total_cells: int
    low_confidence_count: int
    average_confidence: float
    inference_ms: float
    cells: list[CellResult]


class ExcelCellInput(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    text: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_review: bool = False
    edited: bool = False
    original_text: str | None = None


class ExcelExportRequest(BaseModel):
    filename: str = Field(default="lab_handwriting_result.xlsx", max_length=120)
    sheet_title: str = Field(default="인식결과", max_length=31)
    confidence_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    rows: int = Field(ge=0, le=500)
    cols: int = Field(ge=0, le=100)
    cells: list[ExcelCellInput]


class ExcelSheetInput(BaseModel):
    sheet_title: str = Field(default="Sheet", max_length=60)
    source_filename: str = Field(default="", max_length=120)
    confidence_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    rows: int = Field(ge=0, le=500)
    cols: int = Field(ge=0, le=100)
    cells: list[ExcelCellInput]


class ExcelBatchExportRequest(BaseModel):
    filename: str = Field(default="lab_digits_batch.xlsx", max_length=120)
    sheets: list[ExcelSheetInput] = Field(min_length=1, max_length=50)


class FeedbackSampleInput(BaseModel):
    cell_id: str | None = None
    original_text: str = ""
    corrected_text: str = Field(min_length=1, max_length=32)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    crop_base64: str = Field(min_length=20)


class FeedbackBatchRequest(BaseModel):
    source_filename: str | None = None
    samples: list[FeedbackSampleInput] = Field(min_length=1, max_length=300)


class FeedbackBatchResponse(BaseModel):
    saved_count: int
    rejected_count: int
    total_accumulated: int
    retrain_min_samples: int
    retrain_target_samples: int
    retrain_recommended: bool
