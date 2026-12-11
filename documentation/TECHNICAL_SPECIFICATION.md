# INDUSTRIAL AR INSPECTION & 3D ASSEMBLY VERIFICATION SYSTEM
## Final Technical Requirements, Architecture and Implementation Guide

**Project type:** CAD-guided, real-time Augmented Reality assembly inspection  
**Target platforms:** Android and iOS  
**Inspection method:** Live RGB smartphone camera  
**CAD input:** STEP, STP, STL and supported 3D formats  
**Primary objective:** Detect missing, misplaced, incorrectly oriented and incorrectly assembled machine components by comparing the physical machine with its uploaded CAD assembly.

---

## 1. Core Inspection Statuses

| Status | Meaning | AR visualization |
|---|---|---|
| `PRESENT` | Component detected in its expected position | Green |
| `MISSING` | Expected component absent and sufficiently visible | Red transparent 3D ghost |
| `MISPLACED` | Component detected away from its expected position | Red/yellow warning |
| `MISALIGNED` | Component detected but incorrectly oriented | Yellow |
| `EXTRA` | Component detected but not present in the expected CAD assembly | Orange |
| `OCCLUDED` | Component is hidden by another object | Grey |
| `UNCERTAIN` | Detection or alignment confidence is insufficient | Grey |
| `NOT_VERIFIABLE` | Component cannot be verified from the available camera view | Grey |

> **Core Engineering Principle:** Never classify a component as `MISSING` simply because an AI detector did not detect it. Always evaluate visibility, occlusion, camera alignment confidence, and repeated temporal observations first.

---

## 2. Architecture Summary

- **Mobile Client (`mobile-app/UnityProject`)**: Unity + AR Foundation (ARCore on Android, ARKit on iOS) handling live RGB camera tracking, intrinsics/extrinsics streaming, CAD assembly overlay, and 3D red ghost rendering of missing components.
- **CAD & AI Engine (`ai-engine/`)**:
  - `cad_processing/`: OpenCASCADE (`OCP`) STEP XCAF assembly hierarchy parser, component local/world transformation extractor, mesh triangulator (GLB/OBJ/STL), geometric feature & sharp-edge extractor, and multi-viewpoint reference + depth renderer.
  - `alignment/`: SuperPoint + LightGlue 2D-3D matching + OpenCV `solvePnPRansac` and `solvePnPRefineLM`.
  - `detection/`: YOLO11 (CPU/ONNX Runtime locally; GPU in production) + optional SAM 2.1 & DINOv2.
  - `verification/`: Visibility/occlusion z-buffer checks, geometric tolerance checks, and multi-frame temporal confirmation.
- **Backend (`backend/`)**: FastAPI REST + WebSocket coordinator, SQLAlchemy async ORM (SQLite locally, PostgreSQL in production), local/S3 object storage, and interactive WebGL 3D CAD Assembly Viewer.

---

## 3. Coordinate Frame Standard

- **CAD Canonical Units**: Millimeters (`mm`) stored in metadata, normalized/scaled consistently (`meters = mm * 0.001` for Unity AR world space).
- **Handedness Conversion**:
  - OpenCASCADE / CAD & OpenCV Camera math: Right-handed (`P_camera = T_camera_from_CAD * P_CAD`).
  - Unity World / AR Foundation: Left-handed (`Y-up, Z-forward`). Conversion matrices explicitly flip handedness at the API/Unity boundary and tag every payload with `coordinate_frame` and `units`.

---

## 4. Development Phases

- **Phase 1**: Environment setup (`uv`, Python 3.12, CPU PyTorch/ONNX, OpenCV, OpenCASCADE `OCP`, FastAPI, Git, hardware verification).
- **Phase 2**: CAD processing (STEP XCAF assembly hierarchy extraction, component IDs & transforms, GLB/STL mesh export, multi-view reference + depth rendering, interactive 3D CAD viewer & Unity C# loader).
- **Phase 3**: Cross-platform AR camera (Unity AR Foundation, ARCore, ARKit, frame/intrinsics/pose capture).
- **Phase 4**: CAD-to-camera alignment (SuperPoint + LightGlue + OpenCV PnP + RANSAC + LM refinement).
- **Phase 5**: AI component detection (YOLO11 fine-tuning + tracking + optional SAM 2.1).
- **Phase 6**: Visibility-aware verification engine & temporal confirmation.
- **Phase 7**: AR warning interface & red transparent 3D ghost overlays.
- **Phase 8**: Reporting, history, and Android/iOS deployment.
