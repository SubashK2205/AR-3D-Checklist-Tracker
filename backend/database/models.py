"""SQLAlchemy 2.0 ORM models (PostgreSQL and SQLite compatible)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10].upper()}"


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("PRJ"))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    machine_code: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    cad_models: Mapped[list[CADModelRecord]] = relationship(
        "CADModelRecord", back_populates="project", cascade="all, delete-orphan"
    )
    inspections: Mapped[list[InspectionSession]] = relationship(
        "InspectionSession", back_populates="project", cascade="all, delete-orphan"
    )


class CADModelRecord(Base):
    __tablename__ = "cad_models"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("CAD"))
    project_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True
    )
    assembly_name: Mapped[str] = mapped_column(String(200), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(20), nullable=False)
    raw_file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    processed_dir: Mapped[str] = mapped_column(String(500), default="")
    combined_glb_url: Mapped[str] = mapped_column(String(500), default="")
    status: Mapped[str] = mapped_column(String(32), default="UPLOADED")  # UPLOADED, PROCESSING, READY, FAILED
    error_message: Mapped[str] = mapped_column(Text, default="")
    units: Mapped[str] = mapped_column(String(16), default="mm")
    scale_to_meters: Mapped[float] = mapped_column(Float, default=0.001)
    component_count: Mapped[int] = mapped_column(Integer, default=0)
    bounding_box_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    hierarchy_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    reference_views_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project | None] = relationship("Project", back_populates="cad_models")
    components: Mapped[list[CADComponentRecord]] = relationship(
        "CADComponentRecord",
        back_populates="cad_model",
        cascade="all, delete-orphan",
        order_by="CADComponentRecord.component_index",
    )


class CADComponentRecord(Base):
    __tablename__ = "cad_components"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cad_model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("cad_models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    component_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    component_index: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(64), default="part")
    parent_assembly_id: Mapped[str] = mapped_column(String(100), default="")
    local_transform_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    world_transform_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    unity_transform_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    bounding_box_local_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    bounding_box_world_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    color_rgba_json: Mapped[list[float]] = mapped_column(JSON, default=list)
    mesh_glb_url: Mapped[str] = mapped_column(String(500), default="")
    mesh_stl_url: Mapped[str] = mapped_column(String(500), default="")
    mesh_obj_url: Mapped[str] = mapped_column(String(500), default="")
    position_tolerance_mm: Mapped[float] = mapped_column(Float, default=3.0)
    orientation_tolerance_deg: Mapped[float] = mapped_column(Float, default=8.0)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    cad_model: Mapped[CADModelRecord] = relationship("CADModelRecord", back_populates="components")


class InspectionSession(Base):
    __tablename__ = "inspection_sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("INS"))
    project_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True
    )
    cad_model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("cad_models.id", ondelete="CASCADE"), nullable=False
    )
    inspector_name: Mapped[str] = mapped_column(String(120), default="Inspector")
    device_platform: Mapped[str] = mapped_column(String(32), default="Android")
    status: Mapped[str] = mapped_column(String(32), default="ACTIVE")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project | None] = relationship("Project", back_populates="inspections")
    results: Mapped[list[InspectionResult]] = relationship(
        "InspectionResult", back_populates="session", cascade="all, delete-orphan"
    )
    annotations: Mapped[list[InspectionAnnotation]] = relationship(
        "InspectionAnnotation", back_populates="session", cascade="all, delete-orphan"
    )


class InspectionResult(Base):
    __tablename__ = "inspection_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    inspection_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("inspection_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    component_id: Mapped[str] = mapped_column(String(100), nullable=False)
    component_name: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    alignment_quality: Mapped[float] = mapped_column(Float, default=0.0)
    visibility_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    visualization: Mapped[str] = mapped_column(String(32), default="GREY")
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    session: Mapped[InspectionSession] = relationship("InspectionSession", back_populates="results")


class InspectionAnnotation(Base):
    __tablename__ = "inspection_annotations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("ANN"))
    inspection_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("inspection_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    component_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    override_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    author: Mapped[str] = mapped_column(String(120), default="Inspector")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    session: Mapped[InspectionSession] = relationship("InspectionSession", back_populates="annotations")
