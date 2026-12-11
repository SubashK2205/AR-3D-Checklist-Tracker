# Industrial AR Inspection & 3D Assembly Verification System

CAD-guided, real-time Augmented Reality assembly inspection and 3D verification system for **Android (ARCore)** and **iOS (ARKit)** using Unity AR Foundation, OpenCASCADE 8.0, OpenCV, and FastAPI.

## Current Milestone Status (Phases 1 & 2 Complete)

- **Phase 1 — Development Environment & Hardware Diagnostics**
  - Managed Python 3.12 virtual environment via `uv` ([pyproject.toml](pyproject.toml)).
  - Configured for CPU / ONNX Runtime (`CPUExecutionProvider`) + PyTorch CPU, OpenCV 5.1, OpenCASCADE (`cadquery-ocp 8.0`), Trimesh, and FastAPI.
  - Automated runtime readiness check: `uv run python -m ai_engine.diagnostics` and `GET /system/status`.
- **Phase 2 — Multi-Format CAD Assembly Processing & 3D Viewer**
  - OpenCASCADE XCAF `.step` / `.stp` assembly hierarchy extractor + `.stl` / `.obj` multi-body parser ([step_parser.py](ai-engine/cad_processing/step_parser.py), [processor.py](ai-engine/cad_processing/processor.py)).
  - Synthetic 7-component benchmark assembly generator (`Gearbox_001.step`) ([sample_generator.py](ai-engine/cad_processing/sample_generator.py)).
  - Standardized component export in `.glb`, `.stl`, and `.obj` with right-handed CAD (`mm`) and left-handed Unity (`meters`) transforms, 3D PnP landmark keypoints, and 8 multi-view RGB + `float32` depth + occlusion segmentation renders ([renderer.py](ai-engine/cad_processing/renderer.py)).
  - Interactive WebGL 3D CAD Assembly & Red Ghost Workbench ([index.html](backend/static/index.html)) and cross-platform Unity C# runtime loader ([CADAssemblyLoader.cs](mobile-app/UnityProject/Assets/Scripts/CAD/CADAssemblyLoader.cs)).

---

## Quickstart

### 1. Launch the FastAPI Backend & Interactive 3D CAD Workbench

```powershell
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://127.0.0.1:8000** in your browser to:
1. Click **Load Sample Gearbox_001.step** (or upload any `.step`, `.stp`, `.stl`, or `.obj` assembly).
2. Inspect extracted component IDs, 3D transforms, tolerances, and multi-view PnP reference renders.
3. Click **Simulate Missing Part Ghost** to preview the pulsing 3D **Red Ghost** (`MISSING`), `PRESENT`, `MISALIGNED`, and `OCCLUDED` overlays.

Interactive Swagger API docs are available at **http://127.0.0.1:8000/docs**.

### 2. Run Diagnostics & Automated Tests

```powershell
uv run python -m ai_engine.diagnostics
uv run pytest -v
```

### 3. Connect Unity (Android ARCore / iOS ARKit)

Follow [PHASE1_2_UNITY_SETUP.md](mobile-app/UnityProject/PHASE1_2_UNITY_SETUP.md) to attach `CADAssemblyLoader.cs` in Unity and stream processed CAD assemblies directly into your AR scene.
