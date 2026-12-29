"""Model weight discovery and download manager for first-time setup."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Callable

# Model files mapped to their HuggingFace direct download URLs
MODEL_REGISTRY: list[tuple[str, str, str]] = [
    (
        "melband_roformer",
        "MelBandRoformer_fp16.onnx",
        "https://huggingface.co/audiojs/mel-roformer/resolve/main/mel-roformer.fp16.onnx",
    ),
    (
        "htdemucs_ft",
        "htdemucs_ft_vocals_fp16weights.onnx",
        "https://huggingface.co/StemSplitio/htdemucs-ft-onnx/resolve/main/htdemucs_ft_vocals_fp16weights.onnx",
    ),
    (
        "htdemucs_ft",
        "htdemucs_ft_drums_fp16weights.onnx",
        "https://huggingface.co/StemSplitio/htdemucs-ft-onnx/resolve/main/htdemucs_ft_drums_fp16weights.onnx",
    ),
    (
        "htdemucs_ft",
        "htdemucs_ft_bass_fp16weights.onnx",
        "https://huggingface.co/StemSplitio/htdemucs-ft-onnx/resolve/main/htdemucs_ft_bass_fp16weights.onnx",
    ),
    (
        "htdemucs_ft",
        "htdemucs_ft_other_fp16weights.onnx",
        "https://huggingface.co/StemSplitio/htdemucs-ft-onnx/resolve/main/htdemucs_ft_other_fp16weights.onnx",
    ),
    (
        "htdemucs_6s",
        "htdemucs_6s_fp16weights.onnx",
        "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx",
    ),
    (
        "htdemucs_6s",
        "htdemucs_6s.onnx",
        "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx",
    ),
]


def _is_valid_weight(path: Path) -> bool:
    """Return True if weight file exists and is larger than a Git LFS pointer stub."""
    return path.is_file() and path.stat().st_size > 1000


def are_models_downloaded(weights_dir: Path | str = "weights") -> bool:
    """Return True if required MelBand and HTDemucs model files exist."""
    base = Path(weights_dir)
    mel_ok = (
        _is_valid_weight(base / "melband_roformer" / "MelBandRoformer_fp16.onnx")
        or _is_valid_weight(base / "melband_roformer" / "mel-roformer.fp16.onnx")
        or _is_valid_weight(base / "melband_roformer" / "MelBandRoformer_fp32.onnx")
    )
    ht_base = base / "htdemucs_ft"
    ht_stems = ("vocals", "drums", "bass", "other")
    ht_ok = all(
        _is_valid_weight(ht_base / f"htdemucs_ft_{s}_fp16weights.onnx")
        or _is_valid_weight(ht_base / f"htdemucs_ft_{s}.onnx")
        for s in ht_stems
    )
    return mel_ok and ht_ok


def download_models(
    weights_dir: Path | str = "weights",
    progress_cb: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> None:
    """Download missing ONNX model weights with progress reporting."""
    base = Path(weights_dir)
    total_files = len(MODEL_REGISTRY)

    for i, (folder, fname, url) in enumerate(MODEL_REGISTRY):
        if is_cancelled and is_cancelled():
            raise InterruptedError("Model download cancelled.")

        target_dir = base / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / fname

        # If already exists, skip
        if dest.is_file() and dest.stat().st_size > 1000:
            if progress_cb:
                frac = (i + 1) / total_files
                progress_cb(frac, f"Verified {fname}")
            continue

        part_dest = dest.with_suffix(".part")
        if progress_cb:
            progress_cb(i / total_files, f"Downloading {fname}...")

        req = urllib.request.Request(url, headers={"User-Agent": "STS-01-DAW/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp, open(part_dest, "wb") as f_out:
                meta = resp.info()
                file_size = int(meta.get("Content-Length", 0))
                downloaded = 0
                block_size = 65536

                while True:
                    if is_cancelled and is_cancelled():
                        raise InterruptedError("Model download cancelled.")
                    buffer = resp.read(block_size)
                    if not buffer:
                        break
                    f_out.write(buffer)
                    downloaded += len(buffer)
                    if file_size > 0 and progress_cb:
                        sub_frac = downloaded / file_size
                        file_mb = downloaded / (1024 * 1024)
                        tot_mb = file_size / (1024 * 1024)
                        overall_frac = (i + sub_frac) / total_files
                        progress_cb(overall_frac, f"{fname} ({file_mb:.1f}/{tot_mb:.1f} MB)")
        except BaseException:
            part_dest.unlink(missing_ok=True)
            raise

        if part_dest.is_file():
            os.replace(part_dest, dest)

        if progress_cb:
            progress_cb((i + 1) / total_files, f"Installed {fname}")

