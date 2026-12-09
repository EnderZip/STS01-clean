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
]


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


def relocate_weights(copy_mode: bool = False) -> None:
    """Step 3: Scan and relocate HTDemucs and MelBandRoFormer weights into ./weights/."""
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

    missing_htdemucs = [
        f for f in ["htdemucs_ft_drums.onnx", "htdemucs_ft_bass.onnx",
                    "htdemucs_ft_other.onnx", "htdemucs_ft_vocals.onnx"]
        if not (HTDEMUCS_TARGET / f).exists()
    ]
    if missing_htdemucs:
        print(f"[!] Warning: Missing primary HTDemucs models: {missing_htdemucs}")
    else:
        print("[+] HTDemucs specialist models ready.")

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

    missing_melband = [
        f for f in ["MelBandRoformer_fp32.safetensors"]
        if not (MELBAND_TARGET / f).exists()
    ]
    if missing_melband:
        print(f"[!] Warning: Missing primary Mel-Band weights: {missing_melband}")
    else:
        print("[+] Mel-Band RoFormer checkpoints ready.")


def install_isolated_backend(name: str, package_name: str, target_dir: Path, venv_python: Path) -> bool:
    """Install an ONNX Runtime package into an isolated directory without deps."""
    target_dir.mkdir(parents=True, exist_ok=True)
    ort_pkg_dir = target_dir / "onnxruntime"
    if ort_pkg_dir.exists():
        print(f"[+] Isolated {name} backend already installed in: {target_dir}")
        return True

    print(f"[*] Installing isolated {name} backend ({package_name}) -> {target_dir}...")
    cmd = [
        str(venv_python),
        "-m",
        "pip",
        "install",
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


def setup_ort_backends(venv_python: Path, skip_pip: bool = False) -> None:
    """Step 4: Set up isolated CUDA and DirectML directories to resolve namespace collisions."""
    print("\n=== [4/5] Setting Up Isolated ONNX Runtime Backends ===")
    BACKENDS_DIR.mkdir(parents=True, exist_ok=True)

    if skip_pip:
        print("[i] Skipping isolated backend pip install (--skip-pip flag specified).")
        return

    # CUDA Backend (onnxruntime-gpu)
    install_isolated_backend("CUDA", "onnxruntime-gpu", CUDA_BACKEND_DIR, venv_python)

    # DirectML Backend (onnxruntime-directml)
    install_isolated_backend("DirectML", "onnxruntime-directml", DIRECTML_BACKEND_DIR, venv_python)


def check_gpu_diagnostics() -> None:
    """Step 5: Print detected hardware diagnostics for CUDA and DirectML."""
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

    print("\n[+] Setup complete! To launch STS-01:")
    print("    1. Activate environment:  .\\.venv\\Scripts\\activate")
    print("    2. Launch Web Server:     python main.py --port 8080")
    print("    3. Launch Desktop GUI:    python main.py --native")


def main() -> None:
    """Main CLI entry point for workspace setup."""
    parser = argparse.ArgumentParser(
        description="STS-01 All-In-One Workspace Setup & Hardware Isolation Script"
    )
    parser.add_argument(
        "--copy", action="store_true", help="Copy model files instead of moving them"
    )
    parser.add_argument(
        "--skip-pip", action="store_true", help="Skip pip package installations"
    )
    parser.add_argument(
        "--recreate-venv", action="store_true", help="Force recreate standard .venv directory"
    )
    args = parser.parse_args()

    # Step 1: Standard Windows venv creation
    venv_python = ensure_virtualenv(recreate=args.recreate_venv)

    # Step 2: Install project dependencies
    install_dependencies(venv_python, skip_pip=args.skip_pip)

    # Step 3: Relocate & organize model checkpoints
    relocate_weights(copy_mode=args.copy)

    # Step 4: Install isolated ORT backends
    setup_ort_backends(venv_python, skip_pip=args.skip_pip)

    # Step 5: Hardware diagnostics
    check_gpu_diagnostics()


if __name__ == "__main__":
    main()
