"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def _parse_origins(raw: str) -> list[str]:
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or ["http://localhost:5173", "http://127.0.0.1:5173"]


@dataclass(frozen=True)
class Settings:
    app_name: str
    model_dir: Path
    active_learning_dir: Path
    confidence_threshold: float
    max_upload_bytes: int
    max_cells_per_image: int
    allowed_origins: list[str]
    retrain_min_samples: int
    retrain_target_samples: int
    app_env: str = "development"
    app_session_secret: str = ""
    app_access_passcode: str = ""


def get_settings() -> Settings:
    default_models = Path(__file__).resolve().parent.parent / "models"
    default_al = Path(__file__).resolve().parent.parent / "active_learning_data"
    return Settings(
        app_name=os.getenv("APP_NAME", "Lab Handwritten Digit OCR API"),
        model_dir=Path(os.getenv("MODEL_DIR", str(default_models))),
        active_learning_dir=Path(os.getenv("ACTIVE_LEARNING_DIR", str(default_al))),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.95")),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024,
        max_cells_per_image=int(os.getenv("MAX_CELLS_PER_IMAGE", "800")),
        allowed_origins=_parse_origins(
            os.getenv(
                "ALLOWED_ORIGINS",
                "https://lab.corg.app,https://lab-digit-ocr.pages.dev,https://*.lab-digit-ocr.pages.dev,http://localhost:5173,http://127.0.0.1:5173",
            )
        ),
        retrain_min_samples=int(os.getenv("RETRAIN_MIN_SAMPLES", "100")),
        retrain_target_samples=int(os.getenv("RETRAIN_TARGET_SAMPLES", "200")),
        app_env=os.getenv("APP_ENV", "development").strip().lower(),
        app_session_secret=os.getenv("APP_SESSION_SECRET", "").strip(),
        app_access_passcode=os.getenv("APP_ACCESS_PASSCODE", "").strip(),
    )
