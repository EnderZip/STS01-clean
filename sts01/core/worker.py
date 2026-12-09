"""Subprocess worker for isolated execution provider separation.

Ensures clean separation runs with dedicated onnxruntime wheels (CUDA / DirectML / CPU)
without C++ pybind11 type collisions in the main GUI process.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="STS-01 Subprocess Separation Worker")
    parser.add_argument("--config", required=True, help="Path to JSON run config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fp:
        cfg = json.load(fp)

    provider = cfg.get("provider", "CUDA")
    from sts01.core.runtime import RuntimeManager
    RuntimeManager.activate_backend(provider)

    from sts01.config.settings import STS01Settings
    settings = STS01Settings(
        gpu_enabled=cfg.get("gpu_enabled", True),
        execution_provider=provider,
        precision=cfg.get("precision", "fp16"),
        overlap=float(cfg.get("overlap", 0.25)),
        low_vram=bool(cfg.get("low_vram", False)),
    )

    from sts01.core.pipeline import SeparationPipeline

    def _prog(frac: float, msg: str) -> None:
        print(f"PROGRESS:{frac:.3f}:{msg}", flush=True)

    pipeline = SeparationPipeline(settings=settings)
    stems = pipeline.run(
        audio_input=cfg["audio_input"],
        progress_cb=_prog,
        selected_stems=cfg.get("selected_stems"),
        feed_melband_instrumental=cfg.get("feed_melband_instrumental", True),
        start_sec=cfg.get("start_sec", 0.0),
        end_sec=cfg.get("end_sec", 0.0),
    )

    out_file = cfg["output_stems_file"]
    np.savez_compressed(out_file, **stems)
    print(f"DONE:{out_file}", flush=True)


if __name__ == "__main__":
    main()

