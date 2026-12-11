"""End-to-end Phase 1 & Phase 2 automated test suite."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
import trimesh

from ai_engine.cad_processing.processor import process_cad_assembly
from ai_engine.cad_processing.sample_generator import generate_gearbox_step
from ai_engine.diagnostics import collect_system_diagnostics
from backend.database.session import init_db
from backend.main import app


def test_phase1_environment_diagnostics() -> None:
    report = collect_system_diagnostics()
    assert report["phase_1_ready"] is True
    assert report["libraries"]["torch"]["installed"] is True
    assert report["libraries"]["onnxruntime"]["installed"] is True
    assert "CPUExecutionProvider" in report["libraries"]["onnxruntime"]["providers"]
    assert report["libraries"]["opencv"]["installed"] is True
    assert report["libraries"]["opencascade_ocp"]["installed"] is True
    assert report["libraries"]["trimesh"]["installed"] is True


def test_phase2_gearbox_step_extraction_and_depth_backprojection(tmp_path: Path) -> None:
    step_file = generate_gearbox_step(tmp_path / "Gearbox_001.step")
    assert step_file.exists() and step_file.stat().st_size > 10_000

    out_dir = tmp_path / "processed_gearbox"
    manifest = process_cad_assembly(
        input_file=step_file,
        output_dir=out_dir,
        assembly_id="TEST_GEARBOX",
        public_url_prefix="/artifacts/processed/TEST_GEARBOX",
        render_resolution=256,
        num_reference_views=4,
    )

    assert manifest.total_components == 7
    names = [c.name for c in manifest.components]
    assert names == [
        "Main_Housing",
        "Input_Shaft",
        "Output_Shaft",
        "Bearing_A",
        "Bearing_B",
        "Mounting_Bolt_01",
        "Mounting_Bolt_02",
    ]

    # Check Input_Shaft world transform (-28, -12, 46) mm & 90 deg Y-rotation, plus Unity left-handed meters
    input_shaft = next(c for c in manifest.components if c.name == "Input_Shaft")
    assert pytest.approx(input_shaft.world_transform.position.x, abs=1e-3) == -28.0
    assert pytest.approx(input_shaft.world_transform.position.y, abs=1e-3) == -12.0
    assert pytest.approx(input_shaft.world_transform.position.z, abs=1e-3) == 46.0
    assert pytest.approx(input_shaft.world_transform.rotation_euler_deg.y, abs=1e-2) == 90.0

    # Unity left-handed Y-up meters: (CAD_X*0.001, CAD_Z*0.001, CAD_Y*0.001)
    u_pos = input_shaft.unity_transform["position"]
    assert pytest.approx(u_pos["x"], abs=1e-5) == -0.028
    assert pytest.approx(u_pos["y"], abs=1e-5) == 0.046
    assert pytest.approx(u_pos["z"], abs=1e-5) == -0.012

    # Check exported GLB, STL, OBJ meshes and 3D landmarks
    for comp in manifest.components:
        assert (out_dir / "components" / f"{comp.component_id}.glb").stat().st_size > 100
        assert (out_dir / "components" / f"{comp.component_id}.stl").stat().st_size > 100
        assert (out_dir / "components" / f"{comp.component_id}.obj").stat().st_size > 100
        assert len(comp.features.keypoints_3d) >= 8

    # Verify depth map back-projects valid foreground pixels into assembly bounding box (Phase 4 PnP readiness)
    v0 = manifest.reference_views[0]
    depth_map = np.load(out_dir / "reference_views" / f"{v0.view_id}_depth.npy")
    assert depth_map.shape == (256, 256)
    ys, xs = np.where(depth_map > 0.0)
    assert len(xs) > 500

    # Back-project median foreground pixel to CAD world space and confirm it lies inside assembly AABB
    mid = len(xs) // 2
    u_px, v_px = float(xs[mid]) + 0.5, float(ys[mid]) + 0.5
    z_cam = float(depth_map[ys[mid], xs[mid]])
    k_mat = np.array(v0.camera_intrinsics_K, dtype=np.float64)
    t_cad_from_cam = np.array(v0.T_cad_from_camera, dtype=np.float64)

    x_cam = (u_px - k_mat[0, 2]) * z_cam / k_mat[0, 0]
    y_cam = (v_px - k_mat[1, 2]) * z_cam / k_mat[1, 1]
    p_cad = (t_cad_from_cam @ np.array([x_cam, y_cam, z_cam, 1.0]))[:3]

    bmin = manifest.bounding_box.min_pt
    bmax = manifest.bounding_box.max_pt
    margin = 2.0
    assert (bmin.x - margin) <= p_cad[0] <= (bmax.x + margin)
    assert (bmin.y - margin) <= p_cad[1] <= (bmax.y + margin)
    assert (bmin.z - margin) <= p_cad[2] <= (bmax.z + margin)


@pytest.mark.asyncio
async def test_fastapi_end_to_end_upload_and_stl_multibody(tmp_path: Path) -> None:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from backend.api.routes import get_storage
    from backend.database.models import Base
    from backend.database.session import get_db_session
    from backend.storage.local_storage import LocalObjectStorage

    test_db_url = f"sqlite+aiosqlite:///{(tmp_path / 'test_ar.db').as_posix()}"
    test_engine = create_async_engine(test_db_url, future=True)
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    test_session_maker = async_sessionmaker(bind=test_engine, class_=AsyncSession, expire_on_commit=False)
    test_storage = LocalObjectStorage(base_cad_dir=tmp_path / "uploaded-cad")

    async def _override_db():
        async with test_session_maker() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_storage] = lambda: test_storage

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Viewer HTML & System Status
            viewer_resp = await client.get("/")
            assert viewer_resp.status_code == 200
            assert "INDUSTRIAL AR INSPECTION" in viewer_resp.text

            sys_resp = await client.get("/system/status")
            assert sys_resp.status_code == 200
            assert sys_resp.json()["phase_1_ready"] is True

            # 2. Create project
            proj_resp = await client.post(
                "/projects",
                json={
                    "name": "Gearbox Line A",
                    "description": "End-of-line AR assembly verification",
                    "machine_code": "GBX-001",
                },
            )
            assert proj_resp.status_code == 201
            project_id = proj_resp.json()["id"]

            # 3. Load & process sample Gearbox_001.step
            sample_resp = await client.post(
                "/models/sample",
                json={"project_id": project_id, "assembly_name": "Gearbox_001", "auto_process": True},
            )
            assert sample_resp.status_code == 201
            sample_data = sample_resp.json()
            model_id = sample_data["id"]
            assert sample_data["status"] == "READY"
            assert sample_data["component_count"] == 7

            # 4. Query Unity/Web component manifest endpoint
            comps_resp = await client.get(f"/models/{model_id}/components")
            assert comps_resp.status_code == 200
            comps_payload = comps_resp.json()
            assert comps_payload["component_count"] == 7
            assert (test_storage.processed_dir / model_id / "assembly.glb").exists()

            # 5. Upload a 2-body STL assembly and verify automatic multi-body decomposition
            box_a = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
            box_b = trimesh.creation.box(extents=[15.0, 15.0, 30.0])
            box_b.apply_translation([60.0, 0.0, 0.0])
            combined_stl_bytes = trimesh.util.concatenate([box_a, box_b]).export(file_type="stl")

            stl_resp = await client.post(
                "/models/upload",
                data={"project_id": project_id, "assembly_name": "DualBlock_STL", "auto_process": "true"},
                files={"file": ("dual_block.stl", combined_stl_bytes, "application/octet-stream")},
            )
            assert stl_resp.status_code == 201
            assert stl_resp.json()["component_count"] == 2

            # 6. Start inspection session & add manual annotation
            ins_resp = await client.post(
                "/inspection/start",
                json={"cad_model_id": model_id, "inspector_name": "Subash", "device_platform": "Android"},
            )
            assert ins_resp.status_code == 201
            ins_id = ins_resp.json()["id"]

            ann_resp = await client.post(
                f"/inspection/{ins_id}/annotations",
                json={
                    "component_id": "COMP_04_BEARING_A",
                    "override_status": "MISSING",
                    "note": "Verified Bearing_A absent during bench test",
                },
            )
            assert ann_resp.status_code == 201
    finally:
        app.dependency_overrides.clear()
        await test_engine.dispose()
