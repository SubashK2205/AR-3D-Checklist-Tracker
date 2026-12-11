"""Standardized CAD Assembly & Component schemas and coordinate frame math.

Conventions:
- Internal CAD frame: Right-handed, units normalized to millimeters (mm) with explicit
  scale_to_meters (0.001 for mm) stored in AssemblyManifest.
- OpenCV Camera frame: Right-handed (+X right, +Y down, +Z forward along optical axis).
- Unity World/AR frame: Left-handed (+X right, +Y up, +Z forward).
  Conversion matrix S = diag(1, -1, 1, 1) (or Z-flip depending on CAD Z-up vs Y-up)
  is provided via helper functions so Unity and Python never silently mismatch handedness.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.spatial.transform import Rotation


class InspectionStatus(str, Enum):
    """Core inspection statuses from Section 1.1 of the specification."""

    PRESENT = "PRESENT"
    MISSING = "MISSING"
    MISPLACED = "MISPLACED"
    MISALIGNED = "MISALIGNED"
    EXTRA = "EXTRA"
    OCCLUDED = "OCCLUDED"
    UNCERTAIN = "UNCERTAIN"
    NOT_VERIFIABLE = "NOT_VERIFIABLE"


class Vector3D(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def to_list(self) -> list[float]:
        return [self.x, self.y, self.z]


class QuaternionXYZW(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0


class BoundingBox3D(BaseModel):
    min_pt: Vector3D
    max_pt: Vector3D
    center: Vector3D
    extents: Vector3D
    diagonal: float


class Transform3D(BaseModel):
    """Full 3D rigid transformation in right-handed CAD coordinates + Unity conversion."""

    position: Vector3D = Field(default_factory=Vector3D)
    rotation_quaternion: QuaternionXYZW = Field(default_factory=QuaternionXYZW)
    rotation_euler_deg: Vector3D = Field(default_factory=Vector3D)
    scale: Vector3D = Field(default_factory=lambda: Vector3D(x=1.0, y=1.0, z=1.0))
    matrix_4x4: list[list[float]] = Field(
        default_factory=lambda: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> Transform3D:
        """Decompose a 4x4 homogeneous transform matrix into translation, quaternion, and Euler angles."""
        mat = np.asarray(mat, dtype=np.float64)
        pos = mat[:3, 3]
        rot_block = mat[:3, :3].copy()

        sx = float(np.linalg.norm(rot_block[:, 0])) or 1.0
        sy = float(np.linalg.norm(rot_block[:, 1])) or 1.0
        sz = float(np.linalg.norm(rot_block[:, 2])) or 1.0
        rot_norm = rot_block / np.array([sx, sy, sz])

        if np.linalg.det(rot_norm) < 0:
            sz = -sz
            rot_norm[:, 2] *= -1.0

        # Orthonormalize via SVD to guard against floating-point drift from CAD files
        u, _, vt = np.linalg.svd(rot_norm)
        r_ortho = u @ vt
        if np.linalg.det(r_ortho) < 0:
            u[:, -1] *= -1.0
            r_ortho = u @ vt

        import warnings

        rot = Rotation.from_matrix(r_ortho)
        quat = rot.as_quat()  # [x, y, z, w]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            euler = rot.as_euler("xyz", degrees=True)

        return cls(
            position=Vector3D(
                x=round(float(pos[0]), 6),
                y=round(float(pos[1]), 6),
                z=round(float(pos[2]), 6),
            ),
            rotation_quaternion=QuaternionXYZW(
                x=round(float(quat[0]), 6),
                y=round(float(quat[1]), 6),
                z=round(float(quat[2]), 6),
                w=round(float(quat[3]), 6),
            ),
            rotation_euler_deg=Vector3D(
                x=round(float(euler[0]), 4),
                y=round(float(euler[1]), 4),
                z=round(float(euler[2]), 4),
            ),
            scale=Vector3D(x=round(sx, 6), y=round(sy, 6), z=round(sz, 6)),
            matrix_4x4=[[round(float(v), 7) for v in row] for row in mat.tolist()],
        )

    def to_unity_meters(self, unit_scale_to_meters: float = 0.001) -> dict[str, Any]:
        """Convert right-handed CAD transform (Z-up, mm) into Unity left-handed (Y-up, meters).

        Mapping:
          Unity_X =  CAD_X * s
          Unity_Y =  CAD_Z * s
          Unity_Z =  CAD_Y * s
        Notice swapping Y and Z flips handedness cleanly from right-handed Z-up to left-handed Y-up!
        """
        mat = np.asarray(self.matrix_4x4, dtype=np.float64)
        # Permutation matrix P swaps Y and Z (det(P) = -1 -> handedness flip RH Z-up -> LH Y-up)
        perm = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        r_cad = mat[:3, :3]
        t_cad = mat[:3, 3] * unit_scale_to_meters

        r_unity = perm @ r_cad @ perm.T
        t_unity = perm @ t_cad

        u, _, vt = np.linalg.svd(r_unity)
        r_ortho = u @ vt
        if np.linalg.det(r_ortho) < 0:
            u[:, -1] *= -1.0
            r_ortho = u @ vt

        quat = Rotation.from_matrix(r_ortho).as_quat()
        return {
            "coordinate_frame": "unity_left_handed_y_up",
            "units": "meters",
            "position": {
                "x": round(float(t_unity[0]), 6),
                "y": round(float(t_unity[1]), 6),
                "z": round(float(t_unity[2]), 6),
            },
            "rotation_quaternion": {
                "x": round(float(quat[0]), 6),
                "y": round(float(quat[1]), 6),
                "z": round(float(quat[2]), 6),
                "w": round(float(quat[3]), 6),
            },
        }


class ComponentFeatures(BaseModel):
    """Distinctive 3D geometric features extracted from a CAD component."""

    vertex_count: int
    face_count: int
    surface_area: float
    volume: float
    centroid: Vector3D
    principal_axes: list[list[float]]
    sharp_edge_count: int = 0
    keypoints_3d: list[list[float]] = Field(
        default_factory=list,
        description="Distinctive 3D landmarks in assembly coordinates for PnP verification.",
    )
    symmetry_hint: str = "asymmetric"


class ComponentMetadata(BaseModel):
    """Standardized internal representation of a single CAD component (Section 5.2)."""

    component_id: str
    component_index: int
    name: str
    category: str = "part"
    parent_assembly_id: str
    local_transform: Transform3D
    world_transform: Transform3D
    unity_transform: dict[str, Any]
    units: str = "mm"
    scale_to_meters: float = 0.001
    bounding_box_local: BoundingBox3D
    bounding_box_world: BoundingBox3D
    color_rgba: list[float] = Field(default_factory=lambda: [0.65, 0.70, 0.78, 1.0])
    mesh_glb_path: str
    mesh_stl_path: str
    mesh_obj_path: str
    position_tolerance_mm: float = 3.0
    orientation_tolerance_deg: float = 8.0
    features: ComponentFeatures


class ReferenceViewMetadata(BaseModel):
    """Rendered CAD reference view metadata with exact intrinsics and extrinsics for Phase 4 PnP."""

    view_id: str
    label: str
    azimuth_deg: float
    elevation_deg: float
    width: int
    height: int
    image_path: str
    depth_npy_path: str
    segmentation_mask_path: str
    camera_intrinsics_K: list[list[float]]
    T_camera_from_cad: list[list[float]]
    T_cad_from_camera: list[list[float]]
    visible_component_ids: list[str]
    visible_pixel_counts: dict[str, int]


class AssemblyManifest(BaseModel):
    """Complete processed CAD assembly manifest."""

    assembly_id: str
    assembly_name: str
    source_filename: str
    source_format: str
    coordinate_frame: str = "cad_right_handed_z_up"
    units: str = "mm"
    scale_to_meters: float = 0.001
    total_components: int
    bounding_box: BoundingBox3D
    combined_glb_path: str
    components: list[ComponentMetadata]
    assembly_hierarchy: dict[str, Any]
    reference_views: list[ReferenceViewMetadata]


def compute_bounding_box(vertices: np.ndarray) -> BoundingBox3D:
    """Compute axis-aligned 3D bounding box from (N, 3) vertices."""
    if vertices.size == 0:
        zero = Vector3D()
        return BoundingBox3D(min_pt=zero, max_pt=zero, center=zero, extents=zero, diagonal=0.0)
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extents = vmax - vmin
    diag = float(np.linalg.norm(extents))
    return BoundingBox3D(
        min_pt=Vector3D(x=round(float(vmin[0]), 4), y=round(float(vmin[1]), 4), z=round(float(vmin[2]), 4)),
        max_pt=Vector3D(x=round(float(vmax[0]), 4), y=round(float(vmax[1]), 4), z=round(float(vmax[2]), 4)),
        center=Vector3D(x=round(float(center[0]), 4), y=round(float(center[1]), 4), z=round(float(center[2]), 4)),
        extents=Vector3D(x=round(float(extents[0]), 4), y=round(float(extents[1]), 4), z=round(float(extents[2]), 4)),
        diagonal=round(math.sqrt(max(diag * diag, 0.0)), 4),
    )
