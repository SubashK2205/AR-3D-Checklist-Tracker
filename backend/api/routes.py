"""REST API routes for Projects, CAD Assembly Upload/Processing, and Inspection sessions."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_engine.cad_processing.processor import process_cad_assembly
from ai_engine.cad_processing.sample_generator import generate_gearbox_step
from ai_engine.diagnostics import collect_system_diagnostics
from backend.api.schemas import (
    AnnotationCreateRequest,
    AnnotationOut,
    CADComponentOut,
    CADComponentsListOut,
    CADModelDetailOut,
    CADModelSummaryOut,
    InspectionSessionOut,
    InspectionStartRequest,
    ModelProcessRequest,
    ProjectCreateRequest,
    ProjectResponse,
    SampleAssemblyRequest,
)
from backend.config import get_settings
from backend.database.models import (
    CADComponentRecord,
    CADModelRecord,
    InspectionAnnotation,
    InspectionResult,
    InspectionSession,
    Project,
)
from backend.database.session import get_db_session
from backend.storage.local_storage import ALLOWED_CAD_EXTENSIONS, LocalObjectStorage

router = APIRouter()


def get_storage() -> LocalObjectStorage:
    return LocalObjectStorage()


def _serialize_component(rec: CADComponentRecord) -> CADComponentOut:
    return CADComponentOut(
        component_id=rec.component_id,
        component_index=rec.component_index,
        name=rec.name,
        category=rec.category,
        parent_assembly_id=rec.parent_assembly_id,
        local_transform=rec.local_transform_json,
        world_transform=rec.world_transform_json,
        unity_transform=rec.unity_transform_json,
        bounding_box_local=rec.bounding_box_local_json,
        bounding_box_world=rec.bounding_box_world_json,
        color_rgba=rec.color_rgba_json,
        mesh_glb_url=rec.mesh_glb_url,
        mesh_stl_url=rec.mesh_stl_url,
        mesh_obj_url=rec.mesh_obj_url,
        position_tolerance_mm=rec.position_tolerance_mm,
        orientation_tolerance_deg=rec.orientation_tolerance_deg,
        features=rec.features_json,
    )


def _serialize_model_summary(model: CADModelRecord) -> CADModelSummaryOut:
    return CADModelSummaryOut(
        id=model.id,
        project_id=model.project_id,
        assembly_name=model.assembly_name,
        original_filename=model.original_filename,
        file_format=model.file_format,
        status=model.status,
        error_message=model.error_message,
        units=model.units,
        scale_to_meters=model.scale_to_meters,
        component_count=model.component_count,
        combined_glb_url=model.combined_glb_url,
        created_at=model.created_at,
        processed_at=model.processed_at,
    )


def _serialize_model_detail(model: CADModelRecord) -> CADModelDetailOut:
    return CADModelDetailOut(
        id=model.id,
        project_id=model.project_id,
        assembly_name=model.assembly_name,
        original_filename=model.original_filename,
        file_format=model.file_format,
        status=model.status,
        error_message=model.error_message,
        units=model.units,
        scale_to_meters=model.scale_to_meters,
        component_count=model.component_count,
        combined_glb_url=model.combined_glb_url,
        created_at=model.created_at,
        processed_at=model.processed_at,
        bounding_box=model.bounding_box_json,
        assembly_hierarchy=model.hierarchy_json,
        reference_views=model.reference_views_json,
        components=[_serialize_component(c) for c in model.components],
    )


async def _run_processing_and_persist(
    db: AsyncSession,
    storage: LocalObjectStorage,
    model_rec: CADModelRecord,
    linear_deflection: float | None = None,
    render_resolution: int | None = None,
    num_reference_views: int | None = None,
) -> CADModelRecord:
    settings = get_settings()
    model_rec.status = "PROCESSING"
    model_rec.error_message = ""
    await db.commit()

    out_dir = storage.get_model_processed_dir(model_rec.id)
    public_prefix = storage.get_public_artifact_url_prefix(model_rec.id)

    try:
        manifest = await asyncio.to_thread(
            process_cad_assembly,
            input_file=Path(model_rec.raw_file_path),
            output_dir=out_dir,
            assembly_id=model_rec.id,
            public_url_prefix=public_prefix,
            assembly_name_override=model_rec.assembly_name,
            linear_deflection=linear_deflection or settings.cad_linear_deflection,
            angular_deflection=settings.cad_angular_deflection,
            render_resolution=render_resolution or settings.cad_render_resolution,
            num_reference_views=num_reference_views or settings.cad_num_reference_views,
        )
    except Exception as exc:
        model_rec.status = "FAILED"
        model_rec.error_message = str(exc)
        await db.commit()
        raise HTTPException(status_code=422, detail=f"CAD processing failed: {exc}") from exc

    # Clear any prior components on re-process
    stmt = select(CADModelRecord).options(selectinload(CADModelRecord.components)).where(CADModelRecord.id == model_rec.id)
    res = await db.execute(stmt)
    model_rec = res.scalar_one()
    model_rec.components.clear()
    await db.flush()

    for comp in manifest.components:
        model_rec.components.append(
            CADComponentRecord(
                cad_model_id=model_rec.id,
                component_id=comp.component_id,
                component_index=comp.component_index,
                name=comp.name,
                category=comp.category,
                parent_assembly_id=comp.parent_assembly_id,
                local_transform_json=comp.local_transform.model_dump(),
                world_transform_json=comp.world_transform.model_dump(),
                unity_transform_json=comp.unity_transform,
                bounding_box_local_json=comp.bounding_box_local.model_dump(),
                bounding_box_world_json=comp.bounding_box_world.model_dump(),
                color_rgba_json=comp.color_rgba,
                mesh_glb_url=comp.mesh_glb_path,
                mesh_stl_url=comp.mesh_stl_path,
                mesh_obj_url=comp.mesh_obj_path,
                position_tolerance_mm=comp.position_tolerance_mm,
                orientation_tolerance_deg=comp.orientation_tolerance_deg,
                features_json=comp.features.model_dump(),
            )
        )

    model_rec.status = "READY"
    model_rec.processed_dir = str(out_dir)
    model_rec.combined_glb_url = manifest.combined_glb_path
    model_rec.units = manifest.units
    model_rec.scale_to_meters = manifest.scale_to_meters
    model_rec.component_count = manifest.total_components
    model_rec.bounding_box_json = manifest.bounding_box.model_dump()
    model_rec.hierarchy_json = manifest.assembly_hierarchy
    model_rec.reference_views_json = [v.model_dump() for v in manifest.reference_views]
    model_rec.processed_at = datetime.now(timezone.utc)

    await db.commit()
    stmt_reloaded = (
        select(CADModelRecord)
        .options(selectinload(CADModelRecord.components))
        .where(CADModelRecord.id == model_rec.id)
    )
    return (await db.execute(stmt_reloaded)).scalar_one()


@router.get("/system/status", tags=["System"])
async def system_status() -> dict[str, Any]:
    """Return Phase 1 hardware, Python, CAD, and AI runtime readiness."""
    return await asyncio.to_thread(collect_system_diagnostics)


@router.post("/projects", response_model=ProjectResponse, status_code=201, tags=["Projects"])
async def create_project(
    payload: ProjectCreateRequest,
    db: AsyncSession = Depends(get_db_session),
) -> ProjectResponse:
    project = Project(
        name=payload.name,
        description=payload.description,
        machine_code=payload.machine_code,
    )
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        machine_code=project.machine_code,
        created_at=project.created_at,
    )


@router.get("/projects", response_model=list[ProjectResponse], tags=["Projects"])
async def list_projects(db: AsyncSession = Depends(get_db_session)) -> list[ProjectResponse]:
    res = await db.execute(select(Project).order_by(Project.created_at.desc()))
    return [
        ProjectResponse(
            id=p.id,
            name=p.name,
            description=p.description,
            machine_code=p.machine_code,
            created_at=p.created_at,
        )
        for p in res.scalars().all()
    ]


@router.post("/models/upload", response_model=CADModelDetailOut, status_code=201, tags=["CAD Models"])
async def upload_cad_model(
    file: UploadFile = File(...),
    project_id: str | None = Form(default=None),
    assembly_name: str | None = Form(default=None),
    auto_process: bool = Form(default=True),
    db: AsyncSession = Depends(get_db_session),
    storage: LocalObjectStorage = Depends(get_storage),
) -> CADModelDetailOut:
    """Upload a STEP (.step/.stp), STL (.stl), or OBJ (.obj) CAD assembly and optionally process it."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_CAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {sorted(ALLOWED_CAD_EXTENSIONS)}",
        )

    if project_id:
        proj = await db.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CAD file is empty.")

    model_rec = CADModelRecord(
        project_id=project_id,
        assembly_name=assembly_name.strip() if assembly_name and assembly_name.strip() else Path(file.filename).stem,
        original_filename=file.filename,
        file_format=ext.lstrip(".").upper(),
        raw_file_path="",
        status="UPLOADED",
    )
    db.add(model_rec)
    await db.flush()

    saved_path = storage.save_uploaded_cad(model_rec.id, file.filename, content)
    model_rec.raw_file_path = str(saved_path)
    await db.commit()

    if auto_process:
        model_rec = await _run_processing_and_persist(db=db, storage=storage, model_rec=model_rec)
        return _serialize_model_detail(model_rec)

    stmt = select(CADModelRecord).options(selectinload(CADModelRecord.components)).where(CADModelRecord.id == model_rec.id)
    loaded = (await db.execute(stmt)).scalar_one()
    return _serialize_model_detail(loaded)


@router.post("/models/sample", response_model=CADModelDetailOut, status_code=201, tags=["CAD Models"])
async def load_sample_gearbox(
    payload: SampleAssemblyRequest = SampleAssemblyRequest(),
    db: AsyncSession = Depends(get_db_session),
    storage: LocalObjectStorage = Depends(get_storage),
) -> CADModelDetailOut:
    """Generate (if needed) and process the 7-component Gearbox_001.step benchmark assembly."""
    sample_step = storage.samples_dir / "Gearbox_001.step"
    if not sample_step.exists():
        await asyncio.to_thread(generate_gearbox_step, sample_step, payload.assembly_name)

    model_rec = CADModelRecord(
        project_id=payload.project_id,
        assembly_name=payload.assembly_name,
        original_filename=sample_step.name,
        file_format="STEP",
        raw_file_path="",
        status="UPLOADED",
    )
    db.add(model_rec)
    await db.flush()

    copied_raw = storage.register_existing_cad_file(model_rec.id, sample_step)
    model_rec.raw_file_path = str(copied_raw)
    await db.commit()

    if payload.auto_process:
        model_rec = await _run_processing_and_persist(db=db, storage=storage, model_rec=model_rec)
        return _serialize_model_detail(model_rec)

    stmt = select(CADModelRecord).options(selectinload(CADModelRecord.components)).where(CADModelRecord.id == model_rec.id)
    return _serialize_model_detail((await db.execute(stmt)).scalar_one())


@router.post("/models/process", response_model=CADModelDetailOut, tags=["CAD Models"])
async def process_uploaded_model(
    payload: ModelProcessRequest,
    db: AsyncSession = Depends(get_db_session),
    storage: LocalObjectStorage = Depends(get_storage),
) -> CADModelDetailOut:
    """Process or re-process an uploaded CAD assembly."""
    model_rec = await db.get(CADModelRecord, payload.model_id)
    if not model_rec:
        raise HTTPException(status_code=404, detail=f"CAD model '{payload.model_id}' not found.")

    processed = await _run_processing_and_persist(
        db=db,
        storage=storage,
        model_rec=model_rec,
        linear_deflection=payload.linear_deflection,
        render_resolution=payload.render_resolution,
        num_reference_views=payload.num_reference_views,
    )
    return _serialize_model_detail(processed)


@router.get("/models", response_model=list[CADModelSummaryOut], tags=["CAD Models"])
async def list_cad_models(db: AsyncSession = Depends(get_db_session)) -> list[CADModelSummaryOut]:
    res = await db.execute(select(CADModelRecord).order_by(CADModelRecord.created_at.desc()))
    return [_serialize_model_summary(m) for m in res.scalars().all()]


@router.get("/models/{model_id}", response_model=CADModelDetailOut, tags=["CAD Models"])
async def get_cad_model(
    model_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> CADModelDetailOut:
    stmt = (
        select(CADModelRecord)
        .options(selectinload(CADModelRecord.components))
        .where(CADModelRecord.id == model_id)
    )
    model_rec = (await db.execute(stmt)).scalar_one_or_none()
    if not model_rec:
        raise HTTPException(status_code=404, detail=f"CAD model '{model_id}' not found.")
    return _serialize_model_detail(model_rec)


@router.get("/models/{model_id}/components", response_model=CADComponentsListOut, tags=["CAD Models"])
async def get_model_components(
    model_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> CADComponentsListOut:
    """Retrieve standardized component list for Unity AR application and Web 3D viewer."""
    stmt = (
        select(CADModelRecord)
        .options(selectinload(CADModelRecord.components))
        .where(CADModelRecord.id == model_id)
    )
    model_rec = (await db.execute(stmt)).scalar_one_or_none()
    if not model_rec:
        raise HTTPException(status_code=404, detail=f"CAD model '{model_id}' not found.")

    return CADComponentsListOut(
        model_id=model_rec.id,
        assembly_name=model_rec.assembly_name,
        status=model_rec.status,
        units=model_rec.units,
        scale_to_meters=model_rec.scale_to_meters,
        component_count=model_rec.component_count,
        combined_glb_url=model_rec.combined_glb_url,
        components=[_serialize_component(c) for c in model_rec.components],
    )


@router.post("/inspection/start", response_model=InspectionSessionOut, status_code=201, tags=["Inspection"])
async def start_inspection(
    payload: InspectionStartRequest,
    db: AsyncSession = Depends(get_db_session),
) -> InspectionSessionOut:
    model_rec = await db.get(CADModelRecord, payload.cad_model_id)
    if not model_rec:
        raise HTTPException(status_code=404, detail=f"CAD model '{payload.cad_model_id}' not found.")
    if model_rec.status != "READY":
        raise HTTPException(status_code=400, detail=f"CAD model '{payload.cad_model_id}' is not READY.")

    session = InspectionSession(
        project_id=payload.project_id or model_rec.project_id,
        cad_model_id=payload.cad_model_id,
        inspector_name=payload.inspector_name,
        device_platform=payload.device_platform,
        status="ACTIVE",
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return InspectionSessionOut(
        id=session.id,
        project_id=session.project_id,
        cad_model_id=session.cad_model_id,
        inspector_name=session.inspector_name,
        device_platform=session.device_platform,
        status=session.status,
        started_at=session.started_at,
    )


@router.get("/inspection/{inspection_id}/results", tags=["Inspection"])
async def get_inspection_results(
    inspection_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    stmt = (
        select(InspectionSession)
        .options(
            selectinload(InspectionSession.results),
            selectinload(InspectionSession.annotations),
        )
        .where(InspectionSession.id == inspection_id)
    )
    session = (await db.execute(stmt)).scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection '{inspection_id}' not found.")

    return {
        "inspection_id": session.id,
        "cad_model_id": session.cad_model_id,
        "status": session.status,
        "device_platform": session.device_platform,
        "started_at": session.started_at,
        "results": [
            {
                "component_id": r.component_id,
                "component_name": r.component_name,
                "status": r.status,
                "confidence": r.confidence,
                "alignment_quality": r.alignment_quality,
                "visibility_confidence": r.visibility_confidence,
                "visualization": r.visualization,
                "timestamp": r.recorded_at.isoformat(),
                **r.payload_json,
            }
            for r in session.results
        ],
        "annotations": [
            {
                "id": a.id,
                "component_id": a.component_id,
                "override_status": a.override_status,
                "note": a.note,
                "author": a.author,
                "created_at": a.created_at.isoformat(),
            }
            for a in session.annotations
        ],
    }


@router.post("/inspection/{inspection_id}/annotations", response_model=AnnotationOut, status_code=201, tags=["Inspection"])
async def create_annotation(
    inspection_id: str,
    payload: AnnotationCreateRequest,
    db: AsyncSession = Depends(get_db_session),
) -> AnnotationOut:
    session = await db.get(InspectionSession, inspection_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection '{inspection_id}' not found.")

    ann = InspectionAnnotation(
        inspection_id=inspection_id,
        component_id=payload.component_id,
        override_status=payload.override_status,
        note=payload.note,
        author=payload.author,
    )
    db.add(ann)
    await db.commit()
    await db.refresh(ann)
    return AnnotationOut(
        id=ann.id,
        inspection_id=ann.inspection_id,
        component_id=ann.component_id,
        override_status=ann.override_status,
        note=ann.note,
        author=ann.author,
        created_at=ann.created_at,
    )
