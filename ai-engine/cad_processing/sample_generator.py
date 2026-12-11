"""Synthetic multi-component industrial STEP assembly generator (Gearbox_001.step).

Creates an authentic 7-component OpenCASCADE XCAF STEP assembly matching Section 5.2:
  1. Main_Housing      — Flanged open-top gearbox housing with shaft bores & bolt holes
  2. Input_Shaft       — Stepped drive shaft with keyway boss (rotated along X axis)
  3. Output_Shaft      — Offset stepped output shaft (rotated along X axis)
  4. Bearing_A         — Annular ball-bearing ring on Input_Shaft journal
  5. Bearing_B         — Annular ball-bearing ring on Output_Shaft journal
  6. Mounting_Bolt_01  — Hex-head mounting bolt in front-left flange ear
  7. Mounting_Bolt_02  — Hex-head mounting bolt in rear-right flange ear
"""

from __future__ import annotations

import math
from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Quaternion, gp_Trsf, gp_Vec
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_DocumentTool


def _make_main_housing() -> TopoDS_Shape:
    """Create a flanged open-top gearbox housing centered around X=0, Y=0, base at Z=0."""
    # Base mounting flange: 150 x 110 x 12 mm
    flange = BRepPrimAPI_MakeBox(gp_Pnt(-75.0, -55.0, 0.0), 150.0, 110.0, 12.0).Shape()
    # Main body block: 116 x 84 x 68 mm sitting on flange
    body = BRepPrimAPI_MakeBox(gp_Pnt(-58.0, -42.0, 12.0), 116.0, 84.0, 68.0).Shape()
    shell = BRepAlgoAPI_Fuse(flange, body).Shape()

    # Hollow internal inspection cavity: 96 x 64 x 58 mm opening through the top
    cavity = BRepPrimAPI_MakeBox(gp_Pnt(-48.0, -32.0, 22.0), 96.0, 64.0, 62.0).Shape()
    shell = BRepAlgoAPI_Cut(shell, cavity).Shape()

    # Input shaft bore along X at Y=-12, Z=46 (radius 15 mm through left wall)
    ax_in = gp_Ax2(gp_Pnt(-65.0, -12.0, 46.0), gp_Dir(1.0, 0.0, 0.0))
    bore_in = BRepPrimAPI_MakeCylinder(ax_in, 15.0, 30.0).Shape()
    shell = BRepAlgoAPI_Cut(shell, bore_in).Shape()

    # Output shaft bore along X at Y=+14, Z=46 (radius 17 mm through right wall)
    ax_out = gp_Ax2(gp_Pnt(35.0, 14.0, 46.0), gp_Dir(1.0, 0.0, 0.0))
    bore_out = BRepPrimAPI_MakeCylinder(ax_out, 17.0, 30.0).Shape()
    shell = BRepAlgoAPI_Cut(shell, bore_out).Shape()

    # Mounting bolt holes at flange corners
    for bx, by in [(-63.0, -43.0), (63.0, 43.0), (-63.0, 43.0), (63.0, -43.0)]:
        hole_ax = gp_Ax2(gp_Pnt(bx, by, -2.0), gp_Dir(0.0, 0.0, 1.0))
        hole = BRepPrimAPI_MakeCylinder(hole_ax, 5.2, 18.0).Shape()
        shell = BRepAlgoAPI_Cut(shell, hole).Shape()

    return shell


def _make_stepped_shaft(
    main_radius: float,
    main_length: float,
    gear_radius: float,
    gear_width: float,
) -> TopoDS_Shape:
    """Create a stepped shaft + integral gear collar along local +Z axis (centered at Z=0)."""
    ax_main = gp_Ax2(gp_Pnt(0.0, 0.0, -main_length * 0.5), gp_Dir(0.0, 0.0, 1.0))
    shaft = BRepPrimAPI_MakeCylinder(ax_main, main_radius, main_length).Shape()

    ax_gear = gp_Ax2(gp_Pnt(0.0, 0.0, -gear_width * 0.5), gp_Dir(0.0, 0.0, 1.0))
    collar = BRepPrimAPI_MakeCylinder(ax_gear, gear_radius, gear_width).Shape()
    combined = BRepAlgoAPI_Fuse(shaft, collar).Shape()

    # Keyway lug on shaft end so rotational alignment is geometrically observable
    key_lug = BRepPrimAPI_MakeBox(
        gp_Pnt(main_radius - 1.5, -2.5, main_length * 0.15),
        4.0,
        5.0,
        main_length * 0.30,
    ).Shape()
    combined = BRepAlgoAPI_Fuse(combined, key_lug).Shape()
    return combined


def _make_annular_bearing(outer_radius: float, inner_radius: float, width: float) -> TopoDS_Shape:
    """Create a hollow annular bearing ring centered at local origin along +Z."""
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, -width * 0.5), gp_Dir(0.0, 0.0, 1.0))
    outer = BRepPrimAPI_MakeCylinder(ax, outer_radius, width).Shape()
    ax_cut = gp_Ax2(gp_Pnt(0.0, 0.0, -width * 0.5 - 1.0), gp_Dir(0.0, 0.0, 1.0))
    inner = BRepPrimAPI_MakeCylinder(ax_cut, inner_radius, width + 2.0).Shape()
    return BRepAlgoAPI_Cut(outer, inner).Shape()


def _make_hex_bolt(head_flat_radius: float = 8.5, head_height: float = 6.5, shank_radius: float = 4.8, shank_len: float = 16.0) -> TopoDS_Shape:
    """Create a hex-head bolt with shank extending along -Z and hex head sitting on Z>=0."""
    pts = [
        gp_Pnt(
            head_flat_radius * math.cos(math.radians(60.0 * i)),
            head_flat_radius * math.sin(math.radians(60.0 * i)),
            0.0,
        )
        for i in range(6)
    ]
    wire_builder = BRepBuilderAPI_MakeWire()
    for i in range(6):
        wire_builder.Add(BRepBuilderAPI_MakeEdge(pts[i], pts[(i + 1) % 6]).Edge())
    face = BRepBuilderAPI_MakeFace(wire_builder.Wire()).Face()
    hex_head = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, head_height)).Shape()

    shank_ax = gp_Ax2(gp_Pnt(0.0, 0.0, -shank_len), gp_Dir(0.0, 0.0, 1.0))
    shank = BRepPrimAPI_MakeCylinder(shank_ax, shank_radius, shank_len + 1.0).Shape()
    return BRepAlgoAPI_Fuse(hex_head, shank).Shape()


def _build_trsf(tx: float, ty: float, tz: float, rot_axis: tuple[float, float, float] | None = None, rot_deg: float = 0.0) -> TopLoc_Location:
    trsf = gp_Trsf()
    if rot_axis is not None and abs(rot_deg) > 1e-6:
        q = gp_Quaternion(gp_Vec(*rot_axis), math.radians(rot_deg))
        trsf.SetRotation(q)
    trsf.SetTranslationPart(gp_Vec(tx, ty, tz))
    return TopLoc_Location(trsf)


def generate_gearbox_step(output_path: Path, assembly_name: str = "Gearbox_001") -> Path:
    """Generate the 7-component Gearbox_001.step assembly and write it to output_path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    assy_label = shape_tool.NewShape()
    TDataStd_Name.Set_s(assy_label, TCollection_ExtendedString(assembly_name))

    # Build prototype part definitions: (name, shape, rgb_color, placement_location)
    bolt_proto_shape = _make_hex_bolt()
    bolt_proto_label = shape_tool.AddShape(bolt_proto_shape, False)
    TDataStd_Name.Set_s(bolt_proto_label, TCollection_ExtendedString("M10_Hex_Bolt_Proto"))
    bolt_color = Quantity_Color(0.85, 0.68, 0.22, Quantity_TOC_RGB)
    color_tool.SetColor(bolt_proto_label, bolt_color, XCAFDoc_ColorGen)
    color_tool.SetColor(bolt_proto_label, bolt_color, XCAFDoc_ColorSurf)

    part_specs: list[tuple[str, TopoDS_Shape | None, tuple[float, float, float], TopLoc_Location, object | None]] = [
        (
            "Main_Housing",
            _make_main_housing(),
            (0.36, 0.46, 0.58),
            _build_trsf(0.0, 0.0, 0.0),
            None,
        ),
        (
            "Input_Shaft",
            _make_stepped_shaft(main_radius=9.0, main_length=95.0, gear_radius=19.0, gear_width=16.0),
            (0.76, 0.79, 0.84),
            _build_trsf(-28.0, -12.0, 46.0, rot_axis=(0.0, 1.0, 0.0), rot_deg=90.0),
            None,
        ),
        (
            "Output_Shaft",
            _make_stepped_shaft(main_radius=11.0, main_length=95.0, gear_radius=24.0, gear_width=18.0),
            (0.66, 0.72, 0.78),
            _build_trsf(28.0, 14.0, 46.0, rot_axis=(0.0, 1.0, 0.0), rot_deg=90.0),
            None,
        ),
        (
            "Bearing_A",
            _make_annular_bearing(outer_radius=14.8, inner_radius=9.1, width=10.0),
            (0.20, 0.68, 0.62),
            _build_trsf(-52.0, -12.0, 46.0, rot_axis=(0.0, 1.0, 0.0), rot_deg=90.0),
            None,
        ),
        (
            "Bearing_B",
            _make_annular_bearing(outer_radius=16.8, inner_radius=11.1, width=11.0),
            (0.20, 0.68, 0.62),
            _build_trsf(52.0, 14.0, 46.0, rot_axis=(0.0, 1.0, 0.0), rot_deg=90.0),
            None,
        ),
        (
            "Mounting_Bolt_01",
            None,
            (0.85, 0.68, 0.22),
            _build_trsf(-63.0, -43.0, 12.0),
            bolt_proto_label,
        ),
        (
            "Mounting_Bolt_02",
            None,
            (0.85, 0.68, 0.22),
            _build_trsf(63.0, 43.0, 12.0),
            bolt_proto_label,
        ),
    ]

    for comp_name, shape_obj, rgb, loc, existing_proto_lbl in part_specs:
        if existing_proto_lbl is not None:
            proto_lbl = existing_proto_lbl
        else:
            proto_lbl = shape_tool.AddShape(shape_obj, False)
            TDataStd_Name.Set_s(proto_lbl, TCollection_ExtendedString(f"{comp_name}_Solid"))
            qcol = Quantity_Color(rgb[0], rgb[1], rgb[2], Quantity_TOC_RGB)
            color_tool.SetColor(proto_lbl, qcol, XCAFDoc_ColorGen)
            color_tool.SetColor(proto_lbl, qcol, XCAFDoc_ColorSurf)

        inst_lbl = shape_tool.AddComponent(assy_label, proto_lbl, loc)
        TDataStd_Name.Set_s(inst_lbl, TCollection_ExtendedString(comp_name))

    shape_tool.UpdateAssemblies()

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    writer.Transfer(doc, STEPControl_AsIs)
    status = writer.Write(str(output_path))
    if int(status) != 1:  # IFSelect_RetDone == 1
        raise RuntimeError(f"STEPCAFControl_Writer failed with status {status}")

    return output_path
