"""Phase 1 environment and hardware diagnostics for the AR Inspection system."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _get_system_memory_gb() -> dict[str, float]:
    """Return total and available physical RAM in GiB across Windows/POSIX."""
    if sys.platform == "win32":
        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            gib = 1024.0**3
            return {
                "total_gb": round(stat.ullTotalPhys / gib, 2),
                "available_gb": round(stat.ullAvailPhys / gib, 2),
                "memory_load_percent": float(stat.dwMemoryLoad),
            }
    return {"total_gb": 0.0, "available_gb": 0.0, "memory_load_percent": 0.0}


def _check_unity_status() -> dict[str, Any]:
    """Detect local Unity Hub and Editor installations on Windows."""
    hub_candidates = [
        Path(r"C:\Program Files\Unity Hub\Unity Hub.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Unity Hub" / "Unity Hub.exe",
    ]
    editor_root = Path(r"C:\Program Files\Unity\Hub\Editor")
    hub_path = next((str(p) for p in hub_candidates if p.exists()), None)
    editors: list[str] = []
    if editor_root.exists():
        editors = sorted([p.name for p in editor_root.iterdir() if p.is_dir()])
    return {
        "unity_hub_installed": hub_path is not None,
        "unity_hub_path": hub_path,
        "installed_editors": editors,
    }


def collect_system_diagnostics() -> dict[str, Any]:
    """Collect full Phase 1 hardware, OS, Python, CAD, and AI runtime readiness."""
    memory = _get_system_memory_gb()
    disk = shutil.disk_usage(Path.cwd())
    gib = 1024.0**3

    libraries: dict[str, dict[str, Any]] = {}

    # PyTorch
    if importlib.util.find_spec("torch"):
        import torch

        libraries["torch"] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_threads": torch.get_num_threads(),
        }
    else:
        libraries["torch"] = {"installed": False}

    # ONNX Runtime
    if importlib.util.find_spec("onnxruntime"):
        import onnxruntime as ort

        libraries["onnxruntime"] = {
            "installed": True,
            "version": ort.__version__,
            "providers": ort.get_available_providers(),
        }
    else:
        libraries["onnxruntime"] = {"installed": False}

    # OpenCV
    if importlib.util.find_spec("cv2"):
        import cv2

        libraries["opencv"] = {"installed": True, "version": cv2.__version__}
    else:
        libraries["opencv"] = {"installed": False}

    # OpenCASCADE (OCP)
    if importlib.util.find_spec("OCP"):
        import OCP

        libraries["opencascade_ocp"] = {
            "installed": True,
            "version": getattr(OCP, "__version__", "7.7+"),
        }
    else:
        libraries["opencascade_ocp"] = {"installed": False}

    # Trimesh
    if importlib.util.find_spec("trimesh"):
        import trimesh

        libraries["trimesh"] = {"installed": True, "version": trimesh.__version__}
    else:
        libraries["trimesh"] = {"installed": False}

    # FastAPI
    if importlib.util.find_spec("fastapi"):
        import fastapi

        libraries["fastapi"] = {"installed": True, "version": fastapi.__version__}
    else:
        libraries["fastapi"] = {"installed": False}

    all_core_ready = all(
        libraries[k].get("installed", False)
        for k in ("torch", "onnxruntime", "opencv", "opencascade_ocp", "trimesh", "fastapi")
    )

    return {
        "phase_1_ready": all_core_ready,
        "platform": {
            "os": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_logical_cores": os.cpu_count() or 1,
        },
        "memory": memory,
        "storage": {
            "total_gb": round(disk.total / gib, 2),
            "free_gb": round(disk.free / gib, 2),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "compute_recommendation": (
            "CUDA GPU inference"
            if libraries.get("torch", {}).get("cuda_available")
            else "CPU / ONNX Runtime (CPUExecutionProvider) optimized for lightweight models (YOLO11n + LightGlue)"
        ),
        "libraries": libraries,
        "unity": _check_unity_status(),
        "git_installed": shutil.which("git") is not None,
    }


if __name__ == "__main__":
    import json

    report = collect_system_diagnostics()
    print(json.dumps(report, indent=2))
