"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    machine_code: str = ""


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: str
    machine_code: str
    created_at: datetime


class ModelProcessRequest(BaseModel):
    model_id: str
    linear_deflection: float | None = None
    render_resolution: int | None = None
    num_reference_views: int | None = None


class SampleAssemblyRequest(BaseModel):
    project_id: str | None = None
    assembly_name: str = "Gearbox_001"
    auto_process: bool = True


class CADComponentOut(BaseModel):
    component_id: str
    component_index: int
    name: str
    category: str
    parent_assembly_id: str
    local_transform: dict[str, Any]
    world_transform: dict[str, Any]
    unity_transform: dict[str, Any]
    bounding_box_local: dict[str, Any]
    bounding_box_world: dict[str, Any]
    color_rgba: list[float]
    mesh_glb_url: str
    mesh_stl_url: str
    mesh_obj_url: str
    position_tolerance_mm: float
    orientation_tolerance_deg: float
    features: dict[str, Any]


class CADModelSummaryOut(BaseModel):
    id: str
    project_id: str | None
    assembly_name: str
    original_filename: str
    file_format: str
    status: str
    error_message: str
    units: str
    scale_to_meters: float
    component_count: int
    combined_glb_url: str
    created_at: datetime
    processed_at: datetime | None


class CADModelDetailOut(CADModelSummaryOut):
    bounding_box: dict[str, Any]
    assembly_hierarchy: dict[str, Any]
    reference_views: list[dict[str, Any]]
    components: list[CADComponentOut]


class CADComponentsListOut(BaseModel):
    model_id: str
    assembly_name: str
    status: str
    units: str
    scale_to_meters: float
    component_count: int
    combined_glb_url: str
    components: list[CADComponentOut]


class InspectionStartRequest(BaseModel):
    cad_model_id: str
    project_id: str | None = None
    inspector_name: str = "Inspector"
    device_platform: str = "Android"


class InspectionSessionOut(BaseModel):
    id: str
    project_id: str | None
    cad_model_id: str
    inspector_name: str
    device_platform: str
    status: str
    started_at: datetime


class AnnotationCreateRequest(BaseModel):
    component_id: str | None = None
    override_status: str | None = None
    note: str = Field(..., min_length=1)
    author: str = "Inspector"


class AnnotationOut(BaseModel):
    id: str
    inspection_id: str
    component_id: str | None
    override_status: str | None
    note: str
    author: str
    created_at: datetime
