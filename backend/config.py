"""Centralized application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Industrial AR Inspection System"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000

    # SQLite locally, PostgreSQL (postgresql+asyncpg://...) in production
    database_url: str = f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'industrial_ar.db').as_posix()}"

    storage_backend: str = "local"
    uploaded_cad_dir: Path = PROJECT_ROOT / "uploaded-cad"
    inspection_results_dir: Path = PROJECT_ROOT / "inspection-results"

    compute_device: str = "cpu"
    onnx_execution_provider: str = "CPUExecutionProvider"
    yolo_model_name: str = "yolo11n.pt"

    cad_linear_deflection: float = 0.25
    cad_angular_deflection: float = 0.35
    cad_render_resolution: int = 512
    cad_num_reference_views: int = 8


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.uploaded_cad_dir.mkdir(parents=True, exist_ok=True)
    settings.inspection_results_dir.mkdir(parents=True, exist_ok=True)
    return settings
