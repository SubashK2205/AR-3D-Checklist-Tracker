"""Object storage abstraction (local filesystem implementation, S3-swap ready)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from backend.config import get_settings

ALLOWED_CAD_EXTENSIONS = {".step", ".stp", ".stl", ".obj"}


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal characters and normalize unsafe symbols."""
    name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "uploaded_assembly.step"


class LocalObjectStorage:
    """Manages uploaded raw CAD files and generated processed mesh/render artifacts."""

    def __init__(self, base_cad_dir: Path | None = None) -> None:
        settings = get_settings()
        self.base_cad_dir = (base_cad_dir or settings.uploaded_cad_dir).resolve()
        self.raw_dir = self.base_cad_dir / "raw"
        self.processed_dir = self.base_cad_dir / "processed"
        self.samples_dir = self.base_cad_dir / "samples"
        for d in (self.raw_dir, self.processed_dir, self.samples_dir):
            d.mkdir(parents=True, exist_ok=True)

    def save_uploaded_cad(self, model_id: str, original_filename: str, content: bytes) -> Path:
        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_CAD_EXTENSIONS:
            raise ValueError(
                f"Unsupported CAD format '{ext}'. Supported formats: {sorted(ALLOWED_CAD_EXTENSIONS)}"
            )
        dest_dir = self.raw_dir / model_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / safe_name
        dest_path.write_bytes(content)
        return dest_path

    def register_existing_cad_file(self, model_id: str, source_path: Path) -> Path:
        safe_name = sanitize_filename(source_path.name)
        dest_dir = self.raw_dir / model_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / safe_name
        if source_path.resolve() != dest_path.resolve():
            shutil.copy2(source_path, dest_path)
        return dest_path

    def get_model_processed_dir(self, model_id: str) -> Path:
        out_dir = self.processed_dir / model_id
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def get_public_artifact_url_prefix(self, model_id: str) -> str:
        return f"/artifacts/processed/{model_id}"
