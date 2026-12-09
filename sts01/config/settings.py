"""Persistent configuration manager for STS-01 workstation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

CONFIG_PATH = Path("settings.json")
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXPORT_DIR = str((WORKSPACE_ROOT / "export").resolve())

SeparationMode = Literal["cascaded", "parallel", "melband_only", "htdemucs_only"]
ExecutionProvider = Literal["CUDA", "DirectML", "CPU"]
PrecisionType = Literal["fp32", "fp16"]
LanguageCode = Literal["en", "vi"]
AudioFormat = Literal["wav_16", "wav_24", "wav_32f", "flac", "mp3", "mp3_320", "ogg"]


@dataclass
class STS01Settings:
    """Dataclass holding all user preferences and hardware settings."""

    separation_mode: SeparationMode = "cascaded"
    gpu_enabled: bool = True
    execution_provider: ExecutionProvider = "CUDA"
    precision: PrecisionType = "fp32"
    low_vram: bool = True
    overlap: float = 0.25
    language: LanguageCode = "en"
    output_format: AudioFormat = "mp3_320"
    output_dir: str = field(default_factory=lambda: DEFAULT_EXPORT_DIR)
    weights_dir: str = "weights"
    export_ceiling: float = 0.99
    last_input_path: str = ""
    export_include_whitespace: bool = False

    def validate(self) -> None:
        """Ensure settings remain within valid physical ranges."""
        self.overlap = max(0.1, min(0.5, float(self.overlap)))
        self.export_ceiling = max(0.5, min(1.0, float(self.export_ceiling)))
        if self.separation_mode not in ["cascaded", "parallel", "melband_only", "htdemucs_only"]:
            self.separation_mode = "cascaded"
        if self.execution_provider not in ["CUDA", "DirectML", "CPU"]:
            self.execution_provider = "CUDA"
        if self.precision not in ["fp32", "fp16"]:
            self.precision = "fp32"
        if self.language not in ["en", "vi"]:
            self.language = "en"


_ACTIVE_SETTINGS: STS01Settings | None = None


def get_settings() -> STS01Settings:
    """Retrieve active configuration singleton, loading from disk if present."""
    global _ACTIVE_SETTINGS
    if _ACTIVE_SETTINGS is None:
        from sts01.core.runtime import get_default_execution_provider
        def_prov = get_default_execution_provider()
        if CONFIG_PATH.is_file():
            try:
                with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not data.get("execution_provider") or (def_prov == "CUDA" and data.get("execution_provider") == "DirectML"):
                    data["execution_provider"] = def_prov
                if not data.get("output_format") or data.get("output_format") == "wav_24":
                    data["output_format"] = "mp3_320"
                _ACTIVE_SETTINGS = STS01Settings(**data)
            except Exception as exc:
                print(f"[!] Warning: Failed to parse {CONFIG_PATH}: {exc}. Using defaults.")
                _ACTIVE_SETTINGS = STS01Settings(execution_provider=def_prov)
        else:
            _ACTIVE_SETTINGS = STS01Settings(execution_provider=def_prov)
        _ACTIVE_SETTINGS.validate()
    return _ACTIVE_SETTINGS


def save_settings(settings: STS01Settings | None = None) -> None:
    """Save given or active settings to persistent JSON file."""
    global _ACTIVE_SETTINGS
    target = settings or _ACTIVE_SETTINGS or STS01Settings()
    target.validate()
    _ACTIVE_SETTINGS = target
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(asdict(target), f, indent=2)
    except Exception as exc:
        print(f"[!] Failed to save settings to {CONFIG_PATH}: {exc}")

