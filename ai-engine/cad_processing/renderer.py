"""Headless offscreen multi-view CAD reference renderer (RGB + Depth + Component Mask).

Uses a deterministic OpenCV/NumPy Z-buffer rasterizer so it runs reliably inside FastAPI
worker threads on Windows without requiring an OpenGL window or GPU context, while producing:
1. Shaded RGB reference image with sharp-edge crease overlays (ideal for SuperPoint/LightGlue).
2. Exact float32 metric depth buffer (.npy) in OpenCV camera coordinates (+Z forward) so 2D
   keypoints back-project directly to 3D CAD coordinates for solvePnPRansac.
3. Exact per-pixel component segmentation mask (.png) and per-component visibility pixel counts
   for occlusion/visibility evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ai_engine.cad_processing.schemas import ReferenceViewMetadata


@dataclass
class RenderableComponent:
    component_id: str
    component_index: int  # 1-based index used in segmentation mask (0 = background)
    vertices_world: np.ndarray  # (V, 3) float64 in CAD coordinates
    faces: np.ndarray  # (F, 3) int32
    color_rgb: tuple[float, float, float]  # [0..1]


def build_look_at_opencv_camera(
    eye: np.ndarray,
    target: np.ndarray,
    up_world: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64),
) -> tuple[np.ndarray, np.ndarray]:
    """Build T_camera_from_cad and T_cad_from_camera in OpenCV camera convention (+X right, +Y down, +Z forward)."""
    forward = target - eye
    norm_f = np.linalg.norm(forward)
    if norm_f < 1e-9:
        forward = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        forward = forward / norm_f

    # Guard against gimbal lock when viewing directly along +-Z
    if abs(float(np.dot(forward, up_world))) > 0.99:
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    right = np.cross(forward, up_world)
    right = right / (np.linalg.norm(right) + 1e-12)

    # In OpenCV camera coordinates, +Z is forward, +X is right, so +Y = Z x X points DOWN
    down = np.cross(forward, right)
    down = down / (np.linalg.norm(down) + 1e-12)

    t_cam_from_cad = np.eye(4, dtype=np.float64)
    t_cam_from_cad[0, :3] = right
    t_cam_from_cad[1, :3] = down
    t_cam_from_cad[2, :3] = forward
    t_cam_from_cad[:3, 3] = -t_cam_from_cad[:3, :3] @ eye

    t_cad_from_cam = np.linalg.inv(t_cam_from_cad)
    return t_cam_from_cad, t_cad_from_cam


def build_intrinsics(width: int, height: int, fov_deg: float = 45.0) -> np.ndarray:
    """Build 3x3 pinhole camera intrinsic matrix K."""
    fy = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    fx = fy
    cx = width * 0.5
    cy = height * 0.5
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def render_single_view(
    components: list[RenderableComponent],
    t_cam_from_cad: np.ndarray,
    k_matrix: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize all CAD components into RGB (uint8 HxWx3), Depth (float32 HxW), and Mask (uint16 HxW).

    Uses vectorized camera transformation, backface culling, depth-sorted triangle batching,
    and true barycentric per-triangle Z-buffering for crisp occlusion accuracy.
    """
    rgb_buf = np.full((height, width, 3), 242, dtype=np.uint8)
    # Subtle vertical studio gradient background
    grad = np.linspace(246, 226, height, dtype=np.uint8)[:, None, None]
    rgb_buf[:] = np.broadcast_to(grad, (height, width, 3))

    depth_buf = np.full((height, width), np.inf, dtype=np.float32)
    mask_buf = np.zeros((height, width), dtype=np.uint16)

    if not components:
        depth_buf[np.isinf(depth_buf)] = 0.0
        return rgb_buf, depth_buf, mask_buf

    fx, fy = float(k_matrix[0, 0]), float(k_matrix[1, 1])
    cx, cy = float(k_matrix[0, 2]), float(k_matrix[1, 2])
    r_mat = t_cam_from_cad[:3, :3]
    t_vec = t_cam_from_cad[:3, 3]

    # Collect all visible front-facing triangles across components
    all_pts_2d: list[np.ndarray] = []
    all_z_verts: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    all_comp_idx: list[np.ndarray] = []

    # Two directional studio lights in camera coordinates (+X right, +Y down, +Z forward)
    light_key = np.array([-0.45, -0.65, -0.61], dtype=np.float64)
    light_key /= np.linalg.norm(light_key)
    light_fill = np.array([0.55, 0.20, -0.81], dtype=np.float64)
    light_fill /= np.linalg.norm(light_fill)

    for comp in components:
        if comp.faces.size == 0 or comp.vertices_world.size == 0:
            continue

        v_cam = (comp.vertices_world @ r_mat.T) + t_vec  # (V, 3)
        tri_cam = v_cam[comp.faces]  # (F, 3, 3)

        # Keep triangles strictly in front of near plane
        z0 = tri_cam[:, 0, 2]
        z1 = tri_cam[:, 1, 2]
        z2 = tri_cam[:, 2, 2]
        in_front = (z0 > 1e-2) & (z1 > 1e-2) & (z2 > 1e-2)
        if not np.any(in_front):
            continue

        tri_cam = tri_cam[in_front]
        e1 = tri_cam[:, 1] - tri_cam[:, 0]
        e2 = tri_cam[:, 2] - tri_cam[:, 0]
        normals = np.cross(e1, e2)
        norm_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid_n = norm_len[:, 0] > 1e-12
        if not np.any(valid_n):
            continue

        tri_cam = tri_cam[valid_n]
        normals = normals[valid_n] / norm_len[valid_n]

        # Ensure outward/camera-facing shading (CAD shells or open surfaces can have either winding)
        view_dirs = tri_cam.mean(axis=1)
        view_dirs /= np.linalg.norm(view_dirs, axis=1, keepdims=True) + 1e-12
        dot_view = np.sum(normals * view_dirs, axis=1)
        # Flip normals facing away so two-sided CAD surfaces render cleanly, and cull degenerate slivers
        normals[dot_view > 0] *= -1.0

        # Project vertices to image pixels
        zs = tri_cam[:, :, 2]  # (F, 3)
        us = (fx * (tri_cam[:, :, 0] / zs)) + cx
        vs = (fy * (tri_cam[:, :, 1] / zs)) + cy

        # Frustum cull in 2D
        in_bounds = (
            (us.max(axis=1) >= 0)
            & (us.min(axis=1) < width)
            & (vs.max(axis=1) >= 0)
            & (vs.min(axis=1) < height)
        )
        if not np.any(in_bounds):
            continue

        us = us[in_bounds]
        vs = vs[in_bounds]
        zs = zs[in_bounds]
        normals = normals[in_bounds]

        # Studio diffuse + ambient + rim lighting
        diff_key = np.clip(-normals @ light_key, 0.0, 1.0)
        diff_fill = np.clip(-normals @ light_fill, 0.0, 1.0)
        intensity = np.clip(0.28 + 0.56 * diff_key + 0.22 * diff_fill, 0.15, 1.05)

        base_rgb = np.array(comp.color_rgb, dtype=np.float64)[None, :] * 255.0
        shaded = np.clip(base_rgb * intensity[:, None], 0, 255).astype(np.uint8)

        pts_2d = np.stack([us, vs], axis=-1).astype(np.float32)  # (F, 3, 2)
        all_pts_2d.append(pts_2d)
        all_z_verts.append(zs.astype(np.float32))
        all_colors.append(shaded)
        all_comp_idx.append(np.full(len(shaded), comp.component_index, dtype=np.uint16))

    if not all_pts_2d:
        depth_buf[np.isinf(depth_buf)] = 0.0
        return rgb_buf, depth_buf, mask_buf

    pts_2d_arr = np.concatenate(all_pts_2d, axis=0)
    z_verts_arr = np.concatenate(all_z_verts, axis=0)
    colors_arr = np.concatenate(all_colors, axis=0)
    comp_idx_arr = np.concatenate(all_comp_idx, axis=0)

    # Barycentric triangle Z-buffer rasterizer
    x0, y0 = pts_2d_arr[:, 0, 0], pts_2d_arr[:, 0, 1]
    x1, y1 = pts_2d_arr[:, 1, 0], pts_2d_arr[:, 1, 1]
    x2, y2 = pts_2d_arr[:, 2, 0], pts_2d_arr[:, 2, 1]

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    non_deg = np.abs(denom) > 1e-4

    min_x = np.clip(np.floor(pts_2d_arr[:, :, 0].min(axis=1)).astype(np.int32), 0, width - 1)
    max_x = np.clip(np.ceil(pts_2d_arr[:, :, 0].max(axis=1)).astype(np.int32), 0, width - 1)
    min_y = np.clip(np.floor(pts_2d_arr[:, :, 1].min(axis=1)).astype(np.int32), 0, height - 1)
    max_y = np.clip(np.ceil(pts_2d_arr[:, :, 1].max(axis=1)).astype(np.int32), 0, height - 1)

    valid_indices = np.where(non_deg & (max_x >= min_x) & (max_y >= min_y))[0]

    for idx in valid_indices:
        bx0, bx1 = int(min_x[idx]), int(max_x[idx])
        by0, by1 = int(min_y[idx]), int(max_y[idx])

        px = np.arange(bx0, bx1 + 1, dtype=np.float32) + 0.5
        py = np.arange(by0, by1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(px, py)

        inv_d = 1.0 / float(denom[idx])
        ax, ay = float(x0[idx]), float(y0[idx])
        bx, by = float(x1[idx]), float(y1[idx])
        cx_t, cy_t = float(x2[idx]), float(y2[idx])

        w0 = ((by - cy_t) * (gx - cx_t) + (cx_t - bx) * (gy - cy_t)) * inv_d
        w1 = ((cy_t - ay) * (gx - cx_t) + (ax - cx_t) * (gy - cy_t)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        # Perspective-correct depth interpolation: 1/z = w0/z0 + w1/z1 + w2/z2
        za, zb, zc = float(z_verts_arr[idx, 0]), float(z_verts_arr[idx, 1]), float(z_verts_arr[idx, 2])
        inv_z = w0 * (1.0 / za) + w1 * (1.0 / zb) + w2 * (1.0 / zc)
        z_interp = 1.0 / np.maximum(inv_z, 1e-6)

        sub_depth = depth_buf[by0 : by1 + 1, bx0 : bx1 + 1]
        closer = inside & (z_interp < sub_depth)
        if not np.any(closer):
            continue

        sub_depth[closer] = z_interp[closer]
        sub_rgb = rgb_buf[by0 : by1 + 1, bx0 : bx1 + 1]
        sub_rgb[closer] = colors_arr[idx]
        sub_mask = mask_buf[by0 : by1 + 1, bx0 : bx1 + 1]
        sub_mask[closer] = comp_idx_arr[idx]

    # Overlay crisp silhouette / component-boundary & depth-discontinuity edges for SuperPoint matching
    valid_depth = ~np.isinf(depth_buf)
    depth_clean = np.where(valid_depth, depth_buf, 0.0).astype(np.float32)

    # Component boundary contours + depth crease edges
    mask_f = mask_buf.astype(np.float32)
    gx_m = cv2.Sobel(mask_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_m = cv2.Sobel(mask_f, cv2.CV_32F, 0, 1, ksize=3)
    comp_edges = (np.abs(gx_m) + np.abs(gy_m)) > 0.1

    if np.any(valid_depth):
        d_scale = max(float(depth_clean[valid_depth].max()), 1.0)
        gx_d = cv2.Sobel(depth_clean / d_scale, cv2.CV_32F, 1, 0, ksize=3)
        gy_d = cv2.Sobel(depth_clean / d_scale, cv2.CV_32F, 0, 1, ksize=3)
        depth_edges = np.hypot(gx_d, gy_d) > 0.045
    else:
        depth_edges = np.zeros_like(comp_edges)

    edge_pixels = (comp_edges | depth_edges) & valid_depth
    rgb_buf[edge_pixels] = (rgb_buf[edge_pixels].astype(np.float32) * 0.42).astype(np.uint8)

    return rgb_buf, depth_clean, mask_buf


CANONICAL_VIEWPOINTS: list[tuple[str, str, float, float]] = [
    ("view_00_iso_ne", "Isometric Front-Right", 35.0, 28.0),
    ("view_01_iso_nw", "Isometric Front-Left", 145.0, 28.0),
    ("view_02_iso_sw", "Isometric Rear-Left", 215.0, 28.0),
    ("view_03_iso_se", "Isometric Rear-Right", 325.0, 28.0),
    ("view_04_front", "Front Elevation", 90.0, 10.0),
    ("view_05_right", "Right Elevation", 0.0, 10.0),
    ("view_06_top", "Top Plan", 90.0, 82.0),
    ("view_07_low_oblique", "Low Inspection Angle", 55.0, -12.0),
]


def render_reference_views(
    components: list[RenderableComponent],
    assembly_center: np.ndarray,
    assembly_diagonal: float,
    output_dir: Path,
    relative_url_prefix: str,
    resolution: int = 512,
    num_views: int = 8,
    fov_deg: float = 42.0,
) -> list[ReferenceViewMetadata]:
    """Render canonical multi-viewpoint reference images, depth maps, and component masks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    width = height = int(resolution)
    k_mat = build_intrinsics(width, height, fov_deg=fov_deg)

    radius = max(assembly_diagonal * 1.45, 50.0)
    idx_to_comp_id = {c.component_index: c.component_id for c in components}

    views_meta: list[ReferenceViewMetadata] = []
    selected_views = CANONICAL_VIEWPOINTS[: max(1, min(num_views, len(CANONICAL_VIEWPOINTS)))]

    for view_id, label, azim_deg, elev_deg in selected_views:
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        offset = np.array(
            [
                radius * math.cos(el) * math.cos(az),
                radius * math.cos(el) * math.sin(az),
                radius * math.sin(el),
            ],
            dtype=np.float64,
        )
        eye = assembly_center + offset
        t_cam_from_cad, t_cad_from_cam = build_look_at_opencv_camera(eye, assembly_center)

        rgb, depth, mask = render_single_view(
            components=components,
            t_cam_from_cad=t_cam_from_cad,
            k_matrix=k_mat,
            width=width,
            height=height,
        )

        img_filename = f"{view_id}.png"
        depth_filename = f"{view_id}_depth.npy"
        mask_filename = f"{view_id}_mask.png"

        # Save BGR for OpenCV imwrite
        cv2.imwrite(str(output_dir / img_filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(str(output_dir / depth_filename), depth)
        cv2.imwrite(str(output_dir / mask_filename), mask)

        unique_vals, counts = np.unique(mask, return_counts=True)
        visible_counts: dict[str, int] = {}
        for val, cnt in zip(unique_vals.tolist(), counts.tolist()):
            if val == 0:
                continue
            cid = idx_to_comp_id.get(int(val))
            if cid and cnt >= 12:
                visible_counts[cid] = int(cnt)

        views_meta.append(
            ReferenceViewMetadata(
                view_id=view_id,
                label=label,
                azimuth_deg=azim_deg,
                elevation_deg=elev_deg,
                width=width,
                height=height,
                image_path=f"{relative_url_prefix}/{img_filename}",
                depth_npy_path=f"{relative_url_prefix}/{depth_filename}",
                segmentation_mask_path=f"{relative_url_prefix}/{mask_filename}",
                camera_intrinsics_K=[[round(float(x), 6) for x in row] for row in k_mat.tolist()],
                T_camera_from_cad=[[round(float(x), 7) for x in row] for row in t_cam_from_cad.tolist()],
                T_cad_from_camera=[[round(float(x), 7) for x in row] for row in t_cad_from_cam.tolist()],
                visible_component_ids=sorted(visible_counts.keys()),
                visible_pixel_counts=visible_counts,
            )
        )

    return views_meta
