"""FastAPI application entrypoint for the Industrial AR Inspection System."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router as api_router
from backend.config import get_settings
from backend.database.session import init_db

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    settings.uploaded_cad_dir.mkdir(parents=True, exist_ok=True)
    (settings.uploaded_cad_dir / "processed").mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    await init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "CAD-guided, real-time Augmented Reality assembly inspection and 3D verification backend "
            "(Phase 1 & Phase 2: OpenCASCADE STEP XCAF extraction, GLB/STL/OBJ mesh export, multi-view "
            "reference rendering, and interactive 3D CAD viewer)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    # Serve generated CAD meshes (.glb, .stl, .obj) and rendered reference views (.png, .npy)
    processed_dir = settings.uploaded_cad_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/artifacts/processed", StaticFiles(directory=str(processed_dir)), name="processed_artifacts")

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_viewer() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
