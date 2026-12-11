"""End-to-end Phase 2 CAD Assembly Preprocessing Pipeline.

Converts uploaded STEP (.step/.stp), STL (.stl), or OBJ (.obj) CAD assemblies into:
1. Standardized AssemblyManifest JSON with stable Component IDs, hierarchy, and transforms
2. Per-component local meshes in GLB, STL, and OBJ formats + combined world-space assembly.glb
3. Canonical multi-viewpoint reference renders (RGB PNG + float32 depth NPY + segmentation mask PNG)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from ai_engine.cad_processing.renderer import RenderableComponent, render_reference_views
from ai_engine.cad_processing.schemas import (
    AssemblyManifest,
    ComponentMetadata,
    Transform3D,
    compute_bounding_box,
)
from ai_engine.cad_processing.step_parser import (
    ExtractedRawComponent,
    _infer_category,
    parse_mesh_assembly,
    parse_step_assembly,
)


def process_cad_assembly(
    input_file: Path,
    output_dir: Path,
    assembly_id: str,
    public_url_prefix: str,
    assembly_name_override: str | None = None,
    linear_deflection: float = 0.25,
    angular_deflection: float = 0.35,
    render_resolution: int = 512,
    num_reference_views: int = 8,
) -> AssemblyManifest:
    """Run full CAD extraction, mesh export, feature computation, and multi-view reference rendering."""
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    meshes_dir = output_dir / "components"
    renders_dir = output_dir / "reference_views"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    ext = input_file.suffix.lower()
    if ext in {".step", ".stp"}:
        detected_name, hierarchy, raw_components = parse_step_assembly(
            file_path=input_file,
            default_assembly_name=assembly_name_override,
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
        )
        source_format = "STEP"
    elif ext in {".stl", ".obj"}:
        detected_name, hierarchy, raw_components = parse_mesh_assembly(
            file_path=input_file,
            default_assembly_name=assembly_name_override,
        )
        source_format = ext.lstrip(".").upper()
    else:
        raise ValueError(f"Unsupported CAD file extension: '{ext}'")

    if not raw_components:
        raise ValueError(f"No extractable 3D components found in '{input_file.name}'.")

    assembly_name = assembly_name_override or detected_name
    scene = trimesh.Scene()
    all_world_vertices: list[np.ndarray] = []
    renderables: list[RenderableComponent] = []
    component_metadatas: list[ComponentMetadata] = []

    url_base = public_url_prefix.rstrip("/")

    for raw in raw_components:
        tmesh_local = trimesh.Trimesh(vertices=raw.vertices_local, faces=raw.faces, process=False)
        rgba_255 = np.clip(np.array(raw.color_rgba) * 255.0, 0, 255).astype(np.uint8)
        tmesh_local.visual.face_colors = np.tile(rgba_255, (len(raw.faces), 1))

        glb_rel = f"components/{raw.component_id}.glb"
        stl_rel = f"components/{raw.component_id}.stl"
        obj_rel = f"components/{raw.component_id}.obj"

        tmesh_local.export(str(output_dir / glb_rel), file_type="glb")
        tmesh_local.export(str(output_dir / stl_rel), file_type="stl")
        tmesh_local.export(str(output_dir / obj_rel), file_type="obj")

        # Add to combined assembly glTF 2.0 scene with its exact world transform and node name = component_id
        scene.add_geometry(
            tmesh_local,
            node_name=raw.component_id,
            geom_name=f"{raw.component_id}_geom",
            transform=raw.world_matrix,
        )

        r_w = raw.world_matrix[:3, :3]
        t_w = raw.world_matrix[:3, 3]
        verts_world = (raw.vertices_local @ r_w.T) + t_w
        all_world_vertices.append(verts_world)

        bbox_local = compute_bounding_box(raw.vertices_local)
        bbox_world = compute_bounding_box(verts_world)

        local_tf = Transform3D.from_matrix(raw.local_matrix)
        world_tf = Transform3D.from_matrix(raw.world_matrix)
        unity_tf = world_tf.to_unity_meters(unit_scale_to_meters=0.001)

        _, pos_tol, ori_tol = _infer_category(raw.name)

        component_metadatas.append(
            ComponentMetadata(
                component_id=raw.component_id,
                component_index=raw.component_index,
                name=raw.name,
                category=raw.category,
                parent_assembly_id=raw.parent_assembly_id,
                local_transform=local_tf,
                world_transform=world_tf,
                unity_transform=unity_tf,
                units="mm",
                scale_to_meters=0.001,
                bounding_box_local=bbox_local,
                bounding_box_world=bbox_world,
                color_rgba=raw.color_rgba,
                mesh_glb_path=f"{url_base}/{glb_rel}",
                mesh_stl_path=f"{url_base}/{stl_rel}",
                mesh_obj_path=f"{url_base}/{obj_rel}",
                position_tolerance_mm=pos_tol,
                orientation_tolerance_deg=ori_tol,
                features=raw.features,
            )
        )

        renderables.append(
            RenderableComponent(
                component_id=raw.component_id,
                component_index=raw.component_index,
                vertices_world=verts_world,
                faces=raw.faces,
                color_rgb=(raw.color_rgba[0], raw.color_rgba[1], raw.color_rgba[2]),
            )
        )

    combined_glb_rel = "assembly.glb"
    scene.export(str(output_dir / combined_glb_rel), file_type="glb")

    merged_world = np.concatenate(all_world_vertices, axis=0)
    assembly_bbox = compute_bounding_box(merged_world)
    assy_center = np.array(assembly_bbox.center.to_list(), dtype=np.float64)

    ref_views = render_reference_views(
        components=renderables,
        assembly_center=assy_center,
        assembly_diagonal=assembly_bbox.diagonal,
        output_dir=renders_dir,
        relative_url_prefix=f"{url_base}/reference_views",
        resolution=render_resolution,
        num_views=num_reference_views,
    )

    manifest = AssemblyManifest(
        assembly_id=assembly_id,
        assembly_name=assembly_name,
        source_filename=input_file.name,
        source_format=source_format,
        coordinate_frame="cad_right_handed_z_up",
        units="mm",
        scale_to_meters=0.001,
        total_components=len(component_metadatas),
        bounding_box=assembly_bbox,
        combined_glb_path=f"{url_base}/{combined_glb_rel}",
        components=component_metadatas,
        assembly_hierarchy=hierarchy,
        reference_views=ref_views,
    )

    (output_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
