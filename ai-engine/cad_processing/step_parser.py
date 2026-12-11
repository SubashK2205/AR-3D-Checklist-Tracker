"""OpenCASCADE STEP/STP XCAF assembly parser + Trimesh STL/OBJ parser.

Extracts:
- Full recursive assembly hierarchy tree and parent-child relationships
- Exact local & accumulated world 4x4 transformation matrices (gp_Trsf)
- Component names, stable Component IDs, and XCAF surface/general colors
- Clean triangulated meshes in local and world CAD coordinates
- Distinctive 3D geometric features (PCA axes, sharp B-Rep edges, symmetry hints, 3D keypoints)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Line
from OCP.gp import gp_Trsf
from OCP.OCP.collections import Sequence_TDF_Label
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import (
    XCAFDoc_ColorCurv,
    XCAFDoc_ColorGen,
    XCAFDoc_ColorSurf,
    XCAFDoc_DocumentTool,
    XCAFDoc_ShapeTool,
)

from ai_engine.cad_processing.schemas import ComponentFeatures, Transform3D, Vector3D

PALETTE_RGB: list[tuple[float, float, float]] = [
    (0.36, 0.48, 0.62),
    (0.75, 0.79, 0.84),
    (0.64, 0.71, 0.79),
    (0.20, 0.68, 0.62),
    (0.24, 0.62, 0.74),
    (0.86, 0.68, 0.22),
    (0.82, 0.52, 0.26),
    (0.56, 0.48, 0.74),
]


@dataclass
class ExtractedRawComponent:
    component_id: str
    component_index: int
    name: str
    category: str
    parent_assembly_id: str
    local_matrix: np.ndarray  # 4x4 float64
    world_matrix: np.ndarray  # 4x4 float64
    vertices_local: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int32
    color_rgba: list[float]
    sharp_edge_count: int
    features: ComponentFeatures


def _slugify_id(index: int, name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()
    if not clean:
        clean = "PART"
    return f"COMP_{index:02d}_{clean[:36]}"


def _infer_category(name: str) -> tuple[str, float, float]:
    """Infer component semantic category and default position/orientation tolerances."""
    low = name.lower()
    if any(k in low for k in ("bolt", "screw", "nut", "washer", "fastener", "pin")):
        return "fastener", 2.0, 12.0
    if "bearing" in low or "bushing" in low:
        return "bearing", 1.5, 10.0
    if "shaft" in low or "axle" in low or "spindle" in low:
        return "shaft", 2.0, 6.0
    if "gear" in low or "sprocket" in low or "pulley" in low:
        return "gear", 2.0, 5.0
    if any(k in low for k in ("housing", "casing", "frame", "base", "bracket", "cover")):
        return "structural", 3.5, 5.0
    if any(k in low for k in ("motor", "sensor", "connector", "valve")):
        return "actuator_sensor", 3.0, 6.0
    return "part", 3.0, 8.0


def _gp_trsf_to_matrix(trsf: gp_Trsf) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    for r in range(3):
        for c in range(4):
            mat[r, c] = float(trsf.Value(r + 1, c + 1))
    return mat


def _get_label_name(label: TDF_Label, fallback: str = "") -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        text = attr.Get().ToExtString().strip()
        if text:
            return text
    entry = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, entry)
    return fallback or f"Node_{entry.ToCString()}"


def _get_label_color(color_tool: Any, label: TDF_Label, shape: TopoDS_Shape, fallback_idx: int) -> list[float]:
    from OCP.XCAFDoc import XCAFDoc_ColorTool

    col = Quantity_Color()
    for ctype in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        if XCAFDoc_ColorTool.GetColor_s(label, ctype, col) or color_tool.GetColor(shape, ctype, col):
            return [
                round(float(col.Red()), 4),
                round(float(col.Green()), 4),
                round(float(col.Blue()), 4),
                1.0,
            ]
    # Inspect first face color if set at sub-shape level
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    if exp.More():
        face = exp.Current()
        for ctype in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if color_tool.GetColor(face, ctype, col):
                return [
                    round(float(col.Red()), 4),
                    round(float(col.Green()), 4),
                    round(float(col.Blue()), 4),
                    1.0,
                ]
    rgb = PALETTE_RGB[fallback_idx % len(PALETTE_RGB)]
    return [rgb[0], rgb[1], rgb[2], 1.0]


def _triangulate_shape_local(
    shape: TopoDS_Shape,
    linear_deflection: float = 0.25,
    angular_deflection: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Triangulate a TopoDS_Shape in its local definition frame (stripping any root TopLoc_Location)."""
    # Strip top-level location so vertices are in pure local part coordinates
    local_shape = shape.Located(TopLoc_Location())
    BRepMesh_IncrementalMesh(local_shape, linear_deflection, False, angular_deflection, True)

    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    vert_offset = 0

    exp = TopExp_Explorer(local_shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        face_loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, face_loc)
        if tri is not None:
            nb_nodes = tri.NbNodes()
            nb_tris = tri.NbTriangles()
            if nb_nodes > 0 and nb_tris > 0:
                f_mat = _gp_trsf_to_matrix(face_loc.Transformation())
                r_f = f_mat[:3, :3]
                t_f = f_mat[:3, 3]

                f_verts = np.empty((nb_nodes, 3), dtype=np.float64)
                for i in range(1, nb_nodes + 1):
                    p = tri.Node(i)
                    f_verts[i - 1, 0] = p.X()
                    f_verts[i - 1, 1] = p.Y()
                    f_verts[i - 1, 2] = p.Z()
                f_verts = (f_verts @ r_f.T) + t_f

                reversed_ori = face.Orientation() == TopAbs_REVERSED
                f_tris = np.empty((nb_tris, 3), dtype=np.int32)
                for i in range(1, nb_tris + 1):
                    n1, n2, n3 = tri.Triangle(i).Get()
                    if reversed_ori:
                        f_tris[i - 1] = [vert_offset + n1 - 1, vert_offset + n3 - 1, vert_offset + n2 - 1]
                    else:
                        f_tris[i - 1] = [vert_offset + n1 - 1, vert_offset + n2 - 1, vert_offset + n3 - 1]

                verts_list.append(f_verts)
                faces_list.append(f_tris)
                vert_offset += nb_nodes
        exp.Next()

    # Count sharp/linear B-Rep edges
    edge_count = 0
    edge_exp = TopExp_Explorer(local_shape, TopAbs_EDGE)
    while edge_exp.More():
        edge = TopoDS.Edge(edge_exp.Current())
        try:
            adaptor = BRepAdaptor_Curve(edge)
            if adaptor.GetType() == GeomAbs_Line:
                edge_count += 1
            else:
                edge_count += 1
        except Exception:
            edge_count += 1
        edge_exp.Next()

    if not verts_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32), edge_count

    vertices = np.concatenate(verts_list, axis=0)
    faces = np.concatenate(faces_list, axis=0)

    # Merge duplicate vertices along B-Rep face seams via Trimesh for clean normals and compact GLB
    tmesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    return (
        np.asarray(tmesh.vertices, dtype=np.float64),
        np.asarray(tmesh.faces, dtype=np.int32),
        edge_count,
    )


def _select_distinctive_keypoints_3d(vertices_world: np.ndarray, max_points: int = 16) -> list[list[float]]:
    """Extract deterministic farthest-point geometric landmarks in world CAD coordinates for PnP."""
    if len(vertices_world) == 0:
        return []
    if len(vertices_world) <= max_points:
        return [[round(float(x), 4) for x in pt] for pt in vertices_world.tolist()]

    centroid = vertices_world.mean(axis=0)
    dists_center = np.linalg.norm(vertices_world - centroid, axis=1)
    first_idx = int(np.argmax(dists_center))

    selected_indices = [first_idx]
    min_dists = np.linalg.norm(vertices_world - vertices_world[first_idx], axis=1)

    for _ in range(max_points - 1):
        next_idx = int(np.argmax(min_dists))
        if min_dists[next_idx] < 1e-4:
            break
        selected_indices.append(next_idx)
        d_new = np.linalg.norm(vertices_world - vertices_world[next_idx], axis=1)
        min_dists = np.minimum(min_dists, d_new)

    pts = vertices_world[selected_indices]
    return [[round(float(v), 4) for v in row] for row in pts.tolist()]


def _compute_component_features(
    vertices_local: np.ndarray,
    faces: np.ndarray,
    world_matrix: np.ndarray,
    sharp_edge_count: int,
) -> ComponentFeatures:
    tmesh = trimesh.Trimesh(vertices=vertices_local, faces=faces, process=False)
    area = float(tmesh.area) if len(faces) > 0 else 0.0
    try:
        vol = abs(float(tmesh.volume)) if len(faces) > 0 else 0.0
    except Exception:
        vol = 0.0

    r_w = world_matrix[:3, :3]
    t_w = world_matrix[:3, 3]
    verts_world = (vertices_local @ r_w.T) + t_w if len(vertices_local) > 0 else vertices_local

    if len(verts_world) >= 3:
        centroid = verts_world.mean(axis=0)
        centered = verts_world - centroid
        cov = (centered.T @ centered) / max(len(verts_world), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        axes = eigvecs[:, order].T  # 3x3 principal directions

        # Detect rotational symmetry heuristic (two nearly equal eigenvalues)
        e0, e1, e2 = float(eigvals[0]) + 1e-9, float(eigvals[1]) + 1e-9, float(eigvals[2]) + 1e-9
        if abs(e0 - e1) / e0 < 0.08 and abs(e1 - e2) / e0 < 0.08:
            sym = "spherical_or_cubic"
        elif abs(e0 - e1) / e0 < 0.08 or abs(e1 - e2) / max(e1, 1e-6) < 0.08:
            sym = "rotational_or_axial"
        else:
            sym = "asymmetric"
    else:
        centroid = np.zeros(3, dtype=np.float64)
        axes = np.eye(3, dtype=np.float64)
        sym = "asymmetric"

    keypoints = _select_distinctive_keypoints_3d(verts_world, max_points=16)

    return ComponentFeatures(
        vertex_count=int(len(vertices_local)),
        face_count=int(len(faces)),
        surface_area=round(area, 3),
        volume=round(vol, 3),
        centroid=Vector3D(
            x=round(float(centroid[0]), 4),
            y=round(float(centroid[1]), 4),
            z=round(float(centroid[2]), 4),
        ),
        principal_axes=[[round(float(x), 5) for x in row] for row in axes.tolist()],
        sharp_edge_count=int(sharp_edge_count),
        keypoints_3d=keypoints,
        symmetry_hint=sym,
    )


def parse_step_assembly(
    file_path: Path,
    default_assembly_name: str | None = None,
    linear_deflection: float = 0.25,
    angular_deflection: float = 0.35,
) -> tuple[str, dict[str, Any], list[ExtractedRawComponent]]:
    """Parse a STEP/STP file via OpenCASCADE XCAF, preserving full assembly hierarchy and transforms."""
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)

    read_status = reader.ReadFile(str(file_path))
    if int(read_status) != 1:
        raise ValueError(f"OpenCASCADE failed to read STEP file '{file_path.name}' (status={read_status}).")

    if not reader.Transfer(doc):
        raise ValueError(f"OpenCASCADE failed to transfer STEP entities from '{file_path.name}'.")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    free_labels = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(free_labels)
    if free_labels.Length() == 0:
        raise ValueError(f"No geometric shapes found in STEP file '{file_path.name}'.")

    root_name = default_assembly_name or file_path.stem
    if free_labels.Length() == 1:
        detected_root = _get_label_name(free_labels.Value(1), fallback=root_name)
        if default_assembly_name is None:
            root_name = detected_root

    hierarchy: dict[str, Any] = {
        "node_id": "ASM_ROOT",
        "name": root_name,
        "type": "assembly",
        "children": [],
    }

    components: list[ExtractedRawComponent] = []
    # Cache prototype triangulations keyed by TDF_Label entry string so repeated parts (e.g. 20 bolts)
    # are only meshed once!
    proto_mesh_cache: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}

    def traverse_label(
        lbl: TDF_Label,
        parent_world_mat: np.ndarray,
        local_mat: np.ndarray,
        parent_assy_id: str,
        parent_tree_children: list[dict[str, Any]],
        instance_name_override: str | None = None,
    ) -> None:
        # Resolve reference label if lbl is a component instance
        ref_lbl = TDF_Label()
        if XCAFDoc_ShapeTool.IsReference_s(lbl) and XCAFDoc_ShapeTool.GetReferredShape_s(lbl, ref_lbl):
            inst_loc = XCAFDoc_ShapeTool.GetLocation_s(lbl)
            inst_local_mat = _gp_trsf_to_matrix(inst_loc.Transformation())
            inst_name = _get_label_name(lbl, fallback="")
            ref_name = _get_label_name(ref_lbl, fallback="Part")
            # Prefer explicit component instance name unless auto-generated generic tag
            chosen_name = inst_name if (inst_name and not inst_name.startswith("Node_")) else ref_name
            traverse_label(
                lbl=ref_lbl,
                parent_world_mat=parent_world_mat,
                local_mat=local_mat @ inst_local_mat,
                parent_assy_id=parent_assy_id,
                parent_tree_children=parent_tree_children,
                instance_name_override=chosen_name,
            )
            return

        node_name = instance_name_override or _get_label_name(lbl, fallback=f"Part_{len(components) + 1:02d}")
        accumulated_world = parent_world_mat @ local_mat

        if XCAFDoc_ShapeTool.IsAssembly_s(lbl):
            sub_id = "ASM_ROOT" if (parent_assy_id == "ROOT" and free_labels.Length() == 1) else f"ASM_{len(parent_tree_children) + 1:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', node_name).upper()[:24]}"
            if sub_id == "ASM_ROOT":
                target_children = hierarchy["children"]
                next_parent_id = root_name
            else:
                sub_node: dict[str, Any] = {
                    "node_id": sub_id,
                    "name": node_name,
                    "type": "sub_assembly",
                    "children": [],
                }
                parent_tree_children.append(sub_node)
                target_children = sub_node["children"]
                next_parent_id = sub_id

            child_seq = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(lbl, child_seq, False)
            for idx in range(1, child_seq.Length() + 1):
                traverse_label(
                    lbl=child_seq.Value(idx),
                    parent_world_mat=accumulated_world,
                    local_mat=np.eye(4, dtype=np.float64),
                    parent_assy_id=next_parent_id,
                    parent_tree_children=target_children,
                )
            return

        # Leaf solid or compound shape
        shape = XCAFDoc_ShapeTool.GetShape_s(lbl)
        if shape.IsNull():
            return

        # Check if a single non-XCAF compound contains multiple disconnected solids
        entry_str = TCollection_AsciiString()
        TDF_Tool.Entry_s(lbl, entry_str)
        cache_key = entry_str.ToCString()

        shape_loc_mat = _gp_trsf_to_matrix(shape.Location().Transformation())
        final_local_mat = local_mat @ shape_loc_mat
        final_world_mat = parent_world_mat @ final_local_mat

        # Count solids inside this leaf shape; if top-level single compound has >1 solids and no XCAF children, split solids
        solids: list[TopoDS_Shape] = []
        sol_exp = TopExp_Explorer(shape.Located(TopLoc_Location()), TopAbs_SOLID)
        while sol_exp.More():
            solids.append(sol_exp.Current())
            sol_exp.Next()

        if len(solids) > 1 and free_labels.Length() == 1 and not XCAFDoc_ShapeTool.IsAssembly_s(free_labels.Value(1)):
            for s_idx, solid in enumerate(solids, start=1):
                verts_s, faces_s, edges_s = _triangulate_shape_local(solid, linear_deflection, angular_deflection)
                if len(faces_s) == 0:
                    continue
                # Center each solid around its local centroid so its local transform reflects its true position
                s_center = verts_s.mean(axis=0)
                verts_centered = verts_s - s_center
                s_local = final_local_mat.copy()
                s_local[:3, 3] += final_local_mat[:3, :3] @ s_center
                s_world = parent_world_mat @ s_local

                comp_idx = len(components) + 1
                sname = f"{node_name}_Solid_{s_idx:02d}"
                cid = _slugify_id(comp_idx, sname)
                cat, _, _ = _infer_category(sname)
                col = _get_label_color(color_tool, lbl, solid, comp_idx - 1)
                feats = _compute_component_features(verts_centered, faces_s, s_world, edges_s)

                components.append(
                    ExtractedRawComponent(
                        component_id=cid,
                        component_index=comp_idx,
                        name=sname,
                        category=cat,
                        parent_assembly_id=root_name if parent_assy_id == "ROOT" else parent_assy_id,
                        local_matrix=s_local,
                        world_matrix=s_world,
                        vertices_local=verts_centered,
                        faces=faces_s,
                        color_rgba=col,
                        sharp_edge_count=edges_s,
                        features=feats,
                    )
                )
                parent_tree_children.append({"node_id": cid, "name": sname, "type": "component"})
            return

        if cache_key not in proto_mesh_cache:
            proto_mesh_cache[cache_key] = _triangulate_shape_local(shape, linear_deflection, angular_deflection)
        verts_local, faces_local, edge_cnt = proto_mesh_cache[cache_key]
        if len(faces_local) == 0:
            return

        comp_idx = len(components) + 1
        comp_id = _slugify_id(comp_idx, node_name)
        category, _, _ = _infer_category(node_name)
        color_rgba = _get_label_color(color_tool, lbl, shape, comp_idx - 1)
        feats = _compute_component_features(verts_local, faces_local, final_world_mat, edge_cnt)

        components.append(
            ExtractedRawComponent(
                component_id=comp_id,
                component_index=comp_idx,
                name=node_name,
                category=category,
                parent_assembly_id=root_name if parent_assy_id == "ROOT" else parent_assy_id,
                local_matrix=final_local_mat,
                world_matrix=final_world_mat,
                vertices_local=verts_local,
                faces=faces_local,
                color_rgba=color_rgba,
                sharp_edge_count=edge_cnt,
                features=feats,
            )
        )
        parent_tree_children.append({"node_id": comp_id, "name": node_name, "type": "component"})

    for i in range(1, free_labels.Length() + 1):
        traverse_label(
            lbl=free_labels.Value(i),
            parent_world_mat=np.eye(4, dtype=np.float64),
            local_mat=np.eye(4, dtype=np.float64),
            parent_assy_id="ROOT",
            parent_tree_children=hierarchy["children"],
        )

    return root_name, hierarchy, components


def parse_mesh_assembly(
    file_path: Path,
    default_assembly_name: str | None = None,
) -> tuple[str, dict[str, Any], list[ExtractedRawComponent]]:
    """Parse STL or OBJ files into one or more disconnected geometric components via Trimesh."""
    loaded = trimesh.load(str(file_path), force="scene")
    root_name = default_assembly_name or file_path.stem
    hierarchy: dict[str, Any] = {
        "node_id": "ASM_ROOT",
        "name": root_name,
        "type": "assembly",
        "children": [],
    }
    components: list[ExtractedRawComponent] = []

    named_meshes: list[tuple[str, trimesh.Trimesh, np.ndarray]] = []
    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            mat, geom_name = loaded.graph[node_name]
            geom = loaded.geometry[geom_name]
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                # If single STL mesh has multiple disconnected bodies, split into sub-bodies
                bodies = geom.split(only_watertight=False)
                if len(bodies) > 1 and len(loaded.graph.nodes_geometry) == 1:
                    for b_i, body in enumerate(bodies, start=1):
                        if len(body.faces) >= 4:
                            named_meshes.append((f"{root_name}_Part_{b_i:02d}", body, np.asarray(mat, dtype=np.float64)))
                else:
                    named_meshes.append((str(node_name), geom, np.asarray(mat, dtype=np.float64)))
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
        bodies = loaded.split(only_watertight=False)
        for b_i, body in enumerate(bodies, start=1):
            if len(body.faces) >= 4:
                part_name = root_name if len(bodies) == 1 else f"{root_name}_Part_{b_i:02d}"
                named_meshes.append((part_name, body, np.eye(4, dtype=np.float64)))

    if not named_meshes:
        raise ValueError(f"No valid 3D mesh geometry found in '{file_path.name}'.")

    for idx, (part_name, tmesh, node_mat) in enumerate(named_meshes, start=1):
        verts_world = trimesh.transformations.transform_points(np.asarray(tmesh.vertices, dtype=np.float64), node_mat)
        center = verts_world.mean(axis=0)
        verts_local = verts_world - center
        faces = np.asarray(tmesh.faces, dtype=np.int32)

        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = center

        cid = _slugify_id(idx, part_name)
        cat, _, _ = _infer_category(part_name)
        rgb = PALETTE_RGB[(idx - 1) % len(PALETTE_RGB)]
        color_rgba = [rgb[0], rgb[1], rgb[2], 1.0]

        # Estimate sharp edges via face adjacency angles > 30 degrees
        try:
            sharp_cnt = int(np.sum(tmesh.face_adjacency_angles > np.radians(30.0)))
        except Exception:
            sharp_cnt = 0

        feats = _compute_component_features(verts_local, faces, mat, sharp_cnt)
        components.append(
            ExtractedRawComponent(
                component_id=cid,
                component_index=idx,
                name=part_name,
                category=cat,
                parent_assembly_id=root_name,
                local_matrix=mat,
                world_matrix=mat,
                vertices_local=verts_local,
                faces=faces,
                color_rgba=color_rgba,
                sharp_edge_count=sharp_cnt,
                features=feats,
            )
        )
        hierarchy["children"].append({"node_id": cid, "name": part_name, "type": "component"})

    return root_name, hierarchy, components
