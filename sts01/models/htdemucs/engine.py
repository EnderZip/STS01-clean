"""HTDemucs FT 4-Specialist ONNX overlap-add inference engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from sts01.config.settings import STS01Settings, get_settings
from sts01.core.runtime import cleanup_session, create_inference_session

SAMPLE_RATE = 44100
N_SAMPLES = 343980  # 7.8 seconds @ 44.1 kHz
N_CHANNELS = 2
ALL_STEMS = ["drums", "bass", "other", "vocals"]
ALL_STEMS_6S = ["drums", "bass", "other", "vocals", "guitar", "piano"]


def make_hanning_window(segment_len: int, overlap_frac: float = 0.25) -> np.ndarray:
    """Construct smooth transition window using half-Hanning taper."""
    transition_len = int(segment_len * overlap_frac)
    window = np.ones(segment_len, dtype=np.float32)
    if transition_len > 0:
        hann_taper = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, transition_len, dtype=np.float32)))
        window[:transition_len] = hann_taper
        window[-transition_len:] = hann_taper[::-1]
    return window


class HTDemucsEngine:
    """Manages chunked inference across HTDemucs FT specialist ONNX models."""

    def __init__(self, weights_dir: Path | str | None = None, settings: STS01Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.weights_dir = Path(weights_dir or self.settings.weights_dir) / "htdemucs_ft"

    def get_model_path(self, stem: str) -> Path:
        """Resolve model path honoring FP16 vs FP32 precision with automatic fallback."""
        fp16_path = self.weights_dir / f"htdemucs_ft_{stem}_fp16weights.onnx"
        fp32_path = self.weights_dir / f"htdemucs_ft_{stem}.onnx"
        candidates = [fp16_path, fp32_path] if self.settings.precision == "fp16" else [fp32_path, fp16_path]
        for cand in candidates:
            if cand.is_file() and cand.stat().st_size > 1000:
                return cand
        return candidates[0]

    def get_model_6s_path(self) -> Path | None:
        """Resolve path to HTDemucs 6s ONNX model."""
        base_6s = self.weights_dir.parent / "htdemucs_6s"
        candidates = (
            ["htdemucs_6s_fp16weights.onnx", "htdemucs_6s.onnx"]
            if self.settings.precision == "fp16"
            else ["htdemucs_6s.onnx", "htdemucs_6s_fp16weights.onnx"]
        )
        for cand in candidates:
            p = base_6s / cand
            if p.is_file():
                return p
        return None

    def separate_6s(
        self,
        mix: np.ndarray,
        sample_rate: int = 44100,
        stems_to_run: Sequence[str] | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run chunked overlap-add inference using HTDemucs 6s model."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"HTDemucs requires {SAMPLE_RATE} Hz, got {sample_rate} Hz.")
        if mix.ndim != 2 or mix.shape[0] != N_CHANNELS:
            raise ValueError(f"Expected (2, samples) stereo audio, got shape {mix.shape}")

        model_path = self.get_model_6s_path()
        if not model_path or not model_path.is_file():
            raise FileNotFoundError(f"Missing HTDemucs 6s model weights at: {model_path or 'weights/htdemucs_6s'}")

        requested = [s for s in (stems_to_run or ALL_STEMS_6S) if s in ALL_STEMS_6S]
        total_len = mix.shape[1]
        overlap_frac = self.settings.overlap
        overlap = int(N_SAMPLES * overlap_frac)
        stride = N_SAMPLES - overlap
        n_chunks = max(1, (total_len + stride - 1) // stride)
        window = make_hanning_window(N_SAMPLES, overlap_frac)

        out: dict[str, np.ndarray] = {
            s: np.zeros((N_CHANNELS, total_len), dtype=np.float32) for s in requested
        }
        weight = np.zeros(total_len, dtype=np.float32)
        session = create_inference_session(model_path, self.settings)

        try:
            for chunk_idx in range(n_chunks):
                if is_cancelled and is_cancelled():
                    raise InterruptedError("Separation cancelled by user")
                start = chunk_idx * stride
                end = min(start + N_SAMPLES, total_len)
                chunk_len = end - start

                chunk = mix[:, start:end]
                if chunk.shape[1] < N_SAMPLES:
                    chunk = np.pad(chunk, ((0, 0), (0, N_SAMPLES - chunk.shape[1])), mode="constant")

                x_input = np.ascontiguousarray(chunk[np.newaxis, ...], dtype=np.float32)
                w = window[:chunk_len]

                ort_out = session.run(["stems"], {"mix": x_input})[0][0]  # shape: (6, 2, N_SAMPLES)
                for stem in requested:
                    row = ALL_STEMS_6S.index(stem)
                    out[stem][:, start:end] += ort_out[row, :, :chunk_len] * w

                weight[start:end] += w
                if progress_cb:
                    progress_cb(chunk_idx + 1, n_chunks, ",".join(requested))

            weight = np.maximum(weight, 1e-8)
            for stem in requested:
                out[stem] /= weight
        finally:
            if self.settings.low_vram:
                cleanup_session(session)

        return out

    def separate(
        self,
        mix: np.ndarray,
        sample_rate: int = 44100,
        stems_to_run: Sequence[str] | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run chunked overlap-add stem separation.

        Args:
            mix: Audio array of shape (2, samples), float32 in [-1, 1].
            sample_rate: Audio sample rate (must be 44100).
            stems_to_run: Specific stems to compute. If None, computes all available.
            progress_cb: Optional callback func(chunk_idx, total_chunks, current_stem).

        Returns:
            Dictionary mapping stem name -> np.ndarray of shape (2, samples).
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"HTDemucs requires {SAMPLE_RATE} Hz, got {sample_rate} Hz.")
        if mix.ndim != 2 or mix.shape[0] != N_CHANNELS:
            raise ValueError(f"Expected (2, samples) stereo audio, got shape {mix.shape}")

        active_stems = [s for s in (stems_to_run or ALL_STEMS) if s in ALL_STEMS]
        total_len = mix.shape[1]
        overlap_frac = self.settings.overlap
        overlap = int(N_SAMPLES * overlap_frac)
        stride = N_SAMPLES - overlap
        n_chunks = max(1, (total_len + stride - 1) // stride)
        window = make_hanning_window(N_SAMPLES, overlap_frac)

        # Pre-allocate output arrays
        out: dict[str, np.ndarray] = {
            s: np.zeros((N_CHANNELS, total_len), dtype=np.float32) for s in active_stems
        }

        # Sequential processing per specialist for minimal VRAM usage
        # This keeps at most 1 specialist model in memory at a time
        total_steps = len(active_stems) * n_chunks
        step_counter = 0

        for stem in active_stems:
            model_path = self.get_model_path(stem)
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing HTDemucs model for {stem} at: {model_path}")

            session = create_inference_session(model_path, self.settings)
            weight = np.zeros(total_len, dtype=np.float32)
            target_row = ALL_STEMS.index(stem)

            try:
                for chunk_idx in range(n_chunks):
                    if is_cancelled and is_cancelled():
                        raise InterruptedError("Separation cancelled by user")
                    start = chunk_idx * stride
                    end = min(start + N_SAMPLES, total_len)
                    chunk_len = end - start

                    chunk = mix[:, start:end]
                    if chunk.shape[1] < N_SAMPLES:
                        chunk = np.pad(chunk, ((0, 0), (0, N_SAMPLES - chunk.shape[1])), mode="constant")

                    # ONNX expects [batch, channels, samples] -> [1, 2, 343980]
                    x_input = np.ascontiguousarray(chunk[np.newaxis, ...], dtype=np.float32)
                    w = window[:chunk_len]

                    # Specialist forward pass
                    ort_out = session.run(["stems"], {"mix": x_input})[0][0]  # shape: (4, 2, N_SAMPLES)
                    out[stem][:, start:end] += ort_out[target_row, :, :chunk_len] * w
                    weight[start:end] += w

                    step_counter += 1
                    if progress_cb:
                        progress_cb(step_counter, total_steps, stem)

                weight = np.maximum(weight, 1e-8)
                out[stem] /= weight
            finally:
                if self.settings.low_vram:
                    cleanup_session(session)

        return out

