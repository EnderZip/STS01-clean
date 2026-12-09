"""Dynamic ONNX Runtime execution provider loader and low-VRAM manager.

Resolves onnxruntime-gpu (CUDA) and onnxruntime-directml (DirectML) namespace
collisions by loading isolated backends from .ort_backends/ and manages memory arena
options for low-VRAM GPUs.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from sts01.config.settings import STS01Settings, get_settings

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
BACKENDS_DIR = WORKSPACE_ROOT / ".ort_backends"
CUDA_BACKEND_DIR = BACKENDS_DIR / "cuda"
DIRECTML_BACKEND_DIR = BACKENDS_DIR / "directml"


class RuntimeManager:
    """Manages isolated ONNX Runtime environments and session factories."""

    _active_backend: str | None = None

    @classmethod
    def activate_backend(cls, provider: str) -> None:
        """Dynamically configure sys.path for the requested execution provider."""
        provider_upper = provider.upper()
        target_dir: Path | None = None

        if "CUDA" in provider_upper and CUDA_BACKEND_DIR.is_dir():
            target_dir = CUDA_BACKEND_DIR
        elif ("DML" in provider_upper or "DIRECTML" in provider_upper) and DIRECTML_BACKEND_DIR.is_dir():
            target_dir = DIRECTML_BACKEND_DIR

        # Remove competing isolated backend paths from sys.path
        for candidate in [CUDA_BACKEND_DIR, DIRECTML_BACKEND_DIR]:
            candidate_str = str(candidate)
            while candidate_str in sys.path:
                sys.path.remove(candidate_str)

        if target_dir is not None:
            sys.path.insert(0, str(target_dir))
            cls._active_backend = target_dir.name
        else:
            cls._active_backend = "default"

    @classmethod
    def get_ort_module(cls, provider: str = "CPU") -> Any:
        """Import or return onnxruntime module under active path configuration."""
        cls.activate_backend(provider)
        try:
            import onnxruntime as ort
            return ort
        except ImportError as exc:
            print(f"[!] Warning: Could not import onnxruntime: {exc}. Retrying standard...")
            import onnxruntime as ort
            return ort


def detect_available_providers() -> list[str]:
    """Detect available execution providers without crashing."""
    available = ["CPUExecutionProvider"]
    try:
        # Check NVIDIA GPU presence via nvidia-smi
        res = subprocess.run(["nvidia-smi"], capture_output=True, check=False)
        has_nvidia = res.returncode == 0
    except Exception:
        has_nvidia = False

    if has_nvidia:
        available.insert(0, "CUDAExecutionProvider")

    # DirectML is available on Windows (NVIDIA, AMD, Intel)
    if os.name == "nt":
        available.insert(1 if has_nvidia else 0, "DmlExecutionProvider")

    return available


def get_default_execution_provider() -> str:
    """Return CUDA if NVIDIA GPU is detected, else DirectML on Windows, else CPU."""
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, check=False)
        if res.returncode == 0:
            return "CUDA"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "CUDA"
    except Exception:
        pass
    return "DirectML" if os.name == "nt" else "CPU"


def get_configured_providers(settings: STS01Settings | None = None) -> list[str]:
    """Map user settings to ordered onnxruntime provider preference list."""
    cfg = settings or get_settings()
    if not cfg.gpu_enabled:
        return ["CPUExecutionProvider"]

    prov = cfg.execution_provider.upper()
    if "CUDA" in prov:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif "DIRECTML" in prov or "DML" in prov:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_inference_session(
    model_path: str | Path,
    settings: STS01Settings | None = None,
    preferred_providers: Sequence[str] | None = None,
) -> Any:
    """Create an ONNX Runtime InferenceSession with low-VRAM optimizations."""
    cfg = settings or get_settings()
    model_path_str = str(model_path)
    if not os.path.isfile(model_path_str):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path_str}")

    providers = list(preferred_providers or get_configured_providers(cfg))
    primary_provider = providers[0] if providers else "CPU"
    ort = RuntimeManager.get_ort_module(primary_provider)

    options = ort.SessionOptions()
    if cfg.low_vram:
        # Prevent ORT memory caching/pre-allocation to protect 6GB VRAM GPUs
        options.enable_mem_pattern = False
        options.enable_cpu_mem_arena = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Attempt to load with requested providers, fall back gracefully to CPU on error
    try:
        session = ort.InferenceSession(model_path_str, sess_options=options, providers=providers)
        return session
    except Exception as exc:
        print(f"[!] Warning: Failed loading with providers {providers}: {exc}")
        print("[*] Falling back to CPUExecutionProvider...")
        session = ort.InferenceSession(
            model_path_str, sess_options=options, providers=["CPUExecutionProvider"]
        )
        return session


def cleanup_session(session: Any) -> None:
    """Immediately destroy an ONNX session and purge VRAM cache."""
    if session is not None:
        try:
            del session
        except Exception:
            pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

