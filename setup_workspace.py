"""STS-01 Workspace Setup & Hardware Isolation Script.

Automates the complete STS-01 environment initialization:
1. Standard Windows virtual environment (.venv) creation (win_amd64)
2. STS-01 editable package & dependencies installation (pip install -e .)
3. Model checkpoints relocation & organization (HTDemucs & Mel-Band RoFormer)
4. Isolated ONNX Runtime CUDA and DirectML backends installation (.ort_backends/)
5. Hardware diagnostics (NVIDIA GPU / DirectML / CPU)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Sequence

WORKSPACE_ROOT = Path(__file__).resolve().parent
VENV_DIR = WORKSPACE_ROOT / ".venv"
WEIGHTS_DIR = WORKSPACE_ROOT / "weights"
HTDEMUCS_TARGET = WEIGHTS_DIR / "htdemucs_ft"
MELBAND_TARGET = WEIGHTS_DIR / "melband_roformer"
BACKENDS_DIR = WORKSPACE_ROOT / ".ort_backends"
CUDA_BACKEND_DIR = BACKENDS_DIR / "cuda"
DIRECTML_BACKEND_DIR = BACKENDS_DIR / "directml"

HTDEMUCS_FILES = [
    "htdemucs_ft_drums.onnx",
    "htdemucs_ft_bass.onnx",
    "htdemucs_ft_other.onnx",
    "htdemucs_ft_vocals.onnx",
    "htdemucs_ft_drums_fp16weights.onnx",
    "htdemucs_ft_bass_fp16weights.onnx",
    "htdemucs_ft_other_fp16weights.onnx",
    "htdemucs_ft_vocals_fp16weights.onnx",
]

MELBAND_FILES = [
    "MelBandRoformer_fp32.safetensors",
    "MelBandRoformer_fp16.safetensors",
    "MelBandRoformer_fp32.onnx",
    "MelBandRoformer_fp16.onnx",
]

RUNTIME_DIRS = ["weights", "export", "exports", "uploads", "cache", "assets/previews"]


def ensure_runtime_dirs() -> None:
    """Create standard STS-01 runtime directories if missing."""
    for folder_name in RUNTIME_DIRS:
        (WORKSPACE_ROOT / folder_name).mkdir(parents=True, exist_ok=True)


def find_standard_windows_python() -> Path:
    """Find a standard Windows (win_amd64) Python binary, avoiding MSYS2/MinGW."""
    # 1. If currently running standard Windows python, use it
    curr_platform = sysconfig.get_platform()
    if "mingw" not in curr_platform and "msys" not in curr_platform:
        return Path(sys.executable)

    # 2. Check candidate standard Windows Python installations
    user_home = Path.home()
    search_paths = [
        Path("C:/packman-repo/python/3.10.5-1-windows-x86_64/python.exe"),
        user_home / "AppData/Local/Programs/Python/Python311/python.exe",
        user_home / "AppData/Local/Programs/Python/Python310/python.exe",
        user_home / "AppData/Local/Programs/Python/Python312/python.exe",
        Path("C:/Program Files/Python311/python.exe"),
        Path("C:/Program Files/Python310/python.exe"),
        Path("C:/Program Files/Python312/python.exe"),
        Path("C:/Python311/python.exe"),
        Path("C:/Python310/python.exe"),
    ]
    for p in search_paths:
        if p.is_file():
            print(f"[i] Located standard Windows Python at: {p}")
            return p

    # Fallback to current sys.executable
    return Path(sys.executable)


def get_venv_python(venv_dir: Path) -> Path | None:
    """Find standard python executable inside venv (prioritizing Scripts/python.exe)."""
    scripts_py = venv_dir / "Scripts" / "python.exe"
    if scripts_py.is_file():
        return scripts_py

    # Check if this is an incompatible MSYS2/MinGW venv
    bin_py = venv_dir / "bin" / "python3.exe"
    if bin_py.is_file():
        print("[!] Detected non-standard MSYS2/MinGW virtual environment in .venv.")
        return None

    return None


def ensure_virtualenv(venv_dir: Path = VENV_DIR, recreate: bool = False) -> Path:
    """Step 1: Ensure a standard Windows virtual environment (.venv) exists."""
    print("=== [1/5] Initializing Standard Virtual Environment (.venv) ===")

    # If running inside standard venv already, reuse it
    if sys.prefix != sys.base_prefix and not recreate:
        curr_platform = sysconfig.get_platform()
        if "mingw" not in curr_platform:
            print(f"[+] Operating inside active standard venv: {sys.prefix}")
            return Path(sys.executable)

    if recreate and venv_dir.exists():
        print(f"[*] Removing existing environment at {venv_dir}...")
        shutil.rmtree(venv_dir, ignore_errors=True)

    venv_python = get_venv_python(venv_dir)
    if venv_python is not None and not recreate:
        print(f"[+] Standard virtual environment already exists at: {venv_dir}")
        print(f"    Interpreter: {venv_python}")
        return venv_python

    # If an old incompatible venv existed, clean it up
    if venv_dir.exists():
        print("[*] Replacing incompatible virtual environment with standard Windows venv...")
        shutil.rmtree(venv_dir, ignore_errors=True)

    std_python = find_standard_windows_python()
    print(f"[*] Creating standard venv using {std_python} at {venv_dir}...")
    subprocess.run([str(std_python), "-m", "venv", str(venv_dir)], check=True)

    venv_python = get_venv_python(venv_dir)
    if venv_python is None:
        raise RuntimeError(f"Failed to find Scripts/python.exe inside created venv at {venv_dir}")

    print(f"[+] Standard virtual environment created successfully.")
    print(f"    Interpreter: {venv_python}")
    return venv_python


def install_dependencies(venv_python: Path, skip_pip: bool = False) -> None:
    """Step 2: Install project dependencies into standard virtual environment."""
    print("\n=== [2/5] Installing Dependencies (pip install -e .) ===")
    if skip_pip:
        print("[i] Skipping pip installation (--skip-pip specified).")
        return

    # Ensure modern packaging toolchain if network is available
    print("[*] Ensuring modern pip, setuptools, and wheel...")
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        check=False,
    )

    cmd = [str(venv_python), "-m", "pip", "install", "-e", "."]
    print(f"[*] Executing: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        print("[+] STS-01 and core dependencies installed successfully.")
    except subprocess.CalledProcessError as exc:
        print(f"[!] Warning: Dependency installation returned exit code {exc.returncode}.")
        print("[*] Falling back to setup.py develop for offline editable link...")
        subprocess.run([str(venv_python), "setup.py", "develop", "--no-deps"], check=False)
        print("[i] Core packages will finish installing once network is available.")


def find_source_dir(candidate_names: Sequence[str]) -> Path | None:
    """Search candidate directories in current and parent directory."""
    search_roots = [WORKSPACE_ROOT, WORKSPACE_ROOT.parent]
    for root in search_roots:
        for name in candidate_names:
            candidate = root / name
            if candidate.is_dir():
                return candidate
    return None


def relocate_weights(copy_mode: bool = False, skip_models: bool = False) -> None:
    """Step 3: Scan, organize, and optionally download missing ONNX model weights into ./weights/."""
    print("\n=== [3/5] Scanning and Organizing Model Checkpoints ===")
    HTDEMUCS_TARGET.mkdir(parents=True, exist_ok=True)
    MELBAND_TARGET.mkdir(parents=True, exist_ok=True)

    # 1. HTDemucs
    htdemucs_src = find_source_dir(["htdemucs-ft-onnx", "htdemucs_ft_onnx", "htdemucs"])
    if htdemucs_src and htdemucs_src != HTDEMUCS_TARGET:
        print(f"[*] Found HTDemucs source at: {htdemucs_src}")
        for fname in HTDEMUCS_FILES:
            src_file = htdemucs_src / fname
            dst_file = HTDEMUCS_TARGET / fname
            if src_file.is_file() and not dst_file.exists():
                print(f"  -> {'Copying' if copy_mode else 'Moving'} {fname} to {HTDEMUCS_TARGET}")
                if copy_mode:
                    shutil.copy2(src_file, dst_file)
                else:
                    shutil.move(str(src_file), str(dst_file))
    else:
        print(f"[i] Checking {HTDEMUCS_TARGET} for existing HTDemucs weights...")

    # 2. MelBandRoformer
    melband_src = find_source_dir([
        "MelBandRoFormer_comfy", "MelBandRoFormer", "melbandroformer", "melband"
    ])
    if melband_src and melband_src != MELBAND_TARGET:
        print(f"[*] Found MelBandRoFormer source at: {melband_src}")
        for fname in MELBAND_FILES:
            src_file = melband_src / fname
            dst_file = MELBAND_TARGET / fname
            if src_file.is_file() and not dst_file.exists():
                print(f"  -> {'Copying' if copy_mode else 'Moving'} {fname} to {MELBAND_TARGET}")
                if copy_mode:
                    shutil.copy2(src_file, dst_file)
                else:
                    shutil.move(str(src_file), str(dst_file))
    else:
        print(f"[i] Checking {MELBAND_TARGET} for existing Mel-Band weights...")

    from sts01.models.downloader import are_models_downloaded, download_models

    if are_models_downloaded(WEIGHTS_DIR):
        print("[+] All required Mel-Band & HTDemucs ONNX weights are ready.")
        return

    if skip_models:
        print("[i] Missing ONNX model weights (--skip-models specified).")
        print("    Download them later from the app UI ('Download Models') or by re-running setup.bat.")
        return

    print("[*] Downloading missing ONNX model weights from HuggingFace...")
    last_pct = {"val": -1}

    def _progress(frac: float, msg: str) -> None:
        pct = int(frac * 100)
        if pct >= last_pct["val"] + 5 or msg.startswith(("Verified", "Installed", "Downloading")):
            last_pct["val"] = pct
            print(f"    [{pct:3d}%] {msg}")

    try:
        download_models(weights_dir=WEIGHTS_DIR, progress_cb=_progress)
        print("[+] ONNX model weights downloaded successfully.")
    except Exception as exc:
        print(f"[!] Warning: Automatic model download failed: {exc}")
        print("    You can retry later from the app UI ('Download Models') or by re-running setup.bat.")


CUDA_RUNTIME_PACKAGES = [
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cudnn-cu12",
]


def _has_cuda_runtime_dlls(target_dir: Path) -> bool:
    """Return True if CUDA 12 and cuDNN 9 runtime DLLs are available locally or on PATH."""
    local_cudnn = target_dir / "nvidia" / "cudnn" / "bin" / "cudnn64_9.dll"
    local_cudart = target_dir / "nvidia" / "cuda_runtime" / "bin" / "cudart64_12.dll"
    if local_cudnn.is_file() and local_cudart.is_file():
        return True

    cuda_path = os.environ.get("CUDA_PATH", "")
    cuda_bin = Path(cuda_path) / "bin" if cuda_path else None
    has_cudart = bool(shutil.which("cudart64_12.dll")) or bool(cuda_bin and (cuda_bin / "cudart64_12.dll").is_file())
    has_cudnn = bool(shutil.which("cudnn64_9.dll")) or bool(cuda_bin and (cuda_bin / "cudnn64_9.dll").is_file())
    return has_cudart and has_cudnn


def install_isolated_backend(
    name: str,
    package_name: str,
    target_dir: Path,
    venv_python: Path,
    marker_dll: str | None = None,
    reinstall: bool = False,
) -> bool:
    """Install an ONNX Runtime package into an isolated directory without deps."""
    target_dir.mkdir(parents=True, exist_ok=True)
    ort_pkg_dir = target_dir / "onnxruntime"
    marker_ok = (
        (ort_pkg_dir / "capi" / marker_dll).is_file()
        if (marker_dll and os.name == "nt")
        else ort_pkg_dir.exists()
    )
    if not reinstall and marker_ok:
        print(f"[+] Isolated {name} backend already installed in: {target_dir}")
        return True

    print(f"[*] Installing isolated {name} backend ({package_name}) -> {target_dir}...")
    cmd = [
        str(venv_python),
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--no-deps",
        "--target",
        str(target_dir),
        package_name,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"[+] Successfully installed {package_name} in {target_dir}")
        return True
    except subprocess.CalledProcessError as exc:
        print(f"[!] Warning: Failed standard install for {package_name}. Retrying with platform win_amd64...")
        # Fallback with explicit win_amd64 platform flags
        py_ver = f"{sys.version_info.major}{sys.version_info.minor}"
        fallback_cmd = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--no-deps",
            "--target",
            str(target_dir),
            "--platform",
            "win_amd64",
            "--only-binary=:all:",
            "--python-version",
            py_ver,
            package_name,
        ]
        try:
            subprocess.run(fallback_cmd, check=True, capture_output=True, text=True)
            print(f"[+] Successfully installed {package_name} using platform flags.")
            return True
        except subprocess.CalledProcessError as fallback_exc:
            print(f"[!] Failed to install {package_name}:\n{fallback_exc.stderr or exc.stderr}")
            return False


def install_cuda_runtime_libs(
    target_dir: Path,
    venv_python: Path,
    reinstall: bool = False,
) -> bool:
    """Install CUDA 12 / cuDNN 9 pip runtime DLLs into the isolated CUDA backend directory."""
    if not reinstall and _has_cuda_runtime_dlls(target_dir):
        print("[+] CUDA 12 / cuDNN 9 runtime DLLs already available.")
        return True

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Installing CUDA 12 / cuDNN 9 runtime libraries -> {target_dir}...")
    cmd = [
        str(venv_python),
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--no-deps",
        "--target",
        str(target_dir),
        *CUDA_RUNTIME_PACKAGES,
    ]
    try:
        subprocess.run(cmd, check=True)
        print("[+] CUDA 12 / cuDNN 9 runtime libraries installed successfully.")
        return True
    except subprocess.CalledProcessError as exc:
        print(f"[!] Warning: Failed to install CUDA runtime libraries (exit {exc.returncode}).")
        print("    Install CUDA Toolkit 12.x + cuDNN 9.x manually, or retry with setup_cuda.bat.")
        return False


def verify_ort_backend(name: str, expected_ep: str, venv_python: Path) -> bool:
    """Verify an isolated ONNX Runtime backend exposes and runs the expected ExecutionProvider."""
    code = (
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from sts01.core.runtime import RuntimeManager\n"
        f"ort = RuntimeManager.get_ort_module({name!r})\n"
        "eps = ort.get_available_providers()\n"
        f"assert {expected_ep!r} in eps, f'Missing EP: {{eps}}'\n"
        "m = Path(ort.__file__).parent / 'datasets' / 'mul_1.onnx'\n"
        "if m.is_file():\n"
        f"    s = ort.InferenceSession(str(m), providers=[{expected_ep!r}, 'CPUExecutionProvider'])\n"
        f"    assert {expected_ep!r} in s.get_providers(), f'Session EP fallback: {{s.get_providers()}}'\n"
        "    inp = s.get_inputs()[0]\n"
        "    out = s.run(None, {inp.name: np.ones((3, 2), dtype=np.float32)})[0]\n"
        "    assert out.shape == (3, 2)\n"
    )
    res = subprocess.run([str(venv_python), "-c", code], capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[+] Verified {name} backend: {expected_ep} ready (live inference OK).")
        return True
    detail = (res.stderr or res.stdout).strip().splitlines()
    reason = detail[-1] if detail else f"{expected_ep} not available"
    print(f"[!] Warning: {name} backend verification failed ({reason}).")
    return False


def setup_ort_backends(
    venv_python: Path,
    backend: str = "all",
    skip_pip: bool = False,
    skip_cuda_libs: bool = False,
    reinstall: bool = False,
) -> None:
    """Step 4: Set up and verify isolated CUDA and/or DirectML ONNX Runtime backends."""
    print("\n=== [4/5] Setting Up Isolated ONNX Runtime Backends ===")
    BACKENDS_DIR.mkdir(parents=True, exist_ok=True)

    if backend == "cpu":
        print("[i] CPU-only backend selected; skipping GPU backend setup.")
        return

    want_cuda = backend in ("all", "cuda")
    want_dml = backend in ("all", "directml")

    if skip_pip:
        print("[i] Skipping isolated backend pip install (--skip-pip flag specified).")
    else:
        if want_cuda:
            install_isolated_backend(
                "CUDA",
                "onnxruntime-gpu",
                CUDA_BACKEND_DIR,
                venv_python,
                marker_dll="onnxruntime_providers_cuda.dll",
                reinstall=reinstall,
            )
            if not skip_cuda_libs:
                install_cuda_runtime_libs(CUDA_BACKEND_DIR, venv_python, reinstall=reinstall)
        if want_dml:
            install_isolated_backend(
                "DirectML",
                "onnxruntime-directml",
                DIRECTML_BACKEND_DIR,
                venv_python,
                marker_dll="DirectML.dll",
                reinstall=reinstall,
            )

    if want_cuda:
        verify_ort_backend("CUDA", "CUDAExecutionProvider", venv_python)
    if want_dml:
        verify_ort_backend("DirectML", "DmlExecutionProvider", venv_python)


def check_gpu_diagnostics() -> None:
    """Step 5: Print detected hardware diagnostics for CUDA, DirectML, and FFmpeg."""
    print("\n=== [5/5] Hardware Diagnostics & Launch Information ===")
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True
        )
        gpu_info = smi.stdout.strip()
        print(f"[+] NVIDIA GPU Detected: {gpu_info}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[i] No NVIDIA GPU detected via nvidia-smi (DirectML / CPU can be used).")

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        print(f"[+] FFmpeg Detected: {ffmpeg_path}")
    else:
        print("[!] Warning: FFmpeg not found on PATH (needed for MP3/OGG export and YouTube links).")
        print("    Install with: winget install Gyan.FFmpeg")

    print("\n[+] Setup complete! To launch STS-01:")
    print("    - Native Desktop GUI:  start_native.bat")
    print("    - Web Server (8080):   start_web.bat   (http://127.0.0.1:8080)")


def main() -> None:
    """Main CLI entry point for workspace setup."""
    parser = argparse.ArgumentParser(
        description="STS-01 All-In-One Workspace Setup & Hardware Isolation Script"
    )
    parser.add_argument(
        "--backend",
        choices=["all", "cuda", "directml", "cpu"],
        default="all",
        help="GPU acceleration backend(s) to set up (default: all)",
    )
    parser.add_argument(
        "--copy", action="store_true", help="Copy model files instead of moving them"
    )
    parser.add_argument(
        "--skip-pip", action="store_true", help="Skip pip package installations"
    )
    parser.add_argument(
        "--skip-models", action="store_true", help="Skip automatic ONNX model download"
    )
    parser.add_argument(
        "--skip-cuda-libs",
        action="store_true",
        help="Skip installing pip CUDA 12 / cuDNN 9 runtime libraries",
    )
    parser.add_argument(
        "--reinstall-backends",
        action="store_true",
        help="Force reinstall isolated CUDA / DirectML backends",
    )
    parser.add_argument(
        "--recreate-venv", action="store_true", help="Force recreate standard .venv directory"
    )
    parser.add_argument(
        "--no-pause", action="store_true", help="Do not pause at exit (used by setup.bat)"
    )
    args = parser.parse_args()

    # Step 0: Ensure runtime directories exist
    ensure_runtime_dirs()

    # Step 1: Standard Windows venv creation
    venv_python = ensure_virtualenv(recreate=args.recreate_venv)

    # Step 2: Install project dependencies
    install_dependencies(venv_python, skip_pip=args.skip_pip)

    # Step 3: Relocate & organize (or download) model checkpoints
    relocate_weights(copy_mode=args.copy, skip_models=args.skip_models)

    # Step 4: Install & verify isolated ORT backends
    setup_ort_backends(
        venv_python,
        backend=args.backend,
        skip_pip=args.skip_pip,
        skip_cuda_libs=args.skip_cuda_libs,
        reinstall=args.reinstall_backends,
    )

    # Step 5: Hardware diagnostics
    check_gpu_diagnostics()


if __name__ == "__main__":
    main()
