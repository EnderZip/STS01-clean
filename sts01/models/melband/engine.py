"""Mel-Band RoFormer ONNX Runtime inference engine with boundary STFT/iSTFT.

Runs Kimberley Jensen's Mel-Band RoFormer ONNX vocal isolation model
(phuongnse/mel-roformer-kim-onnx) via ONNX Runtime.
Input contract: mix_spec [1, 4, 1025, 801] (Left_re, Left_im, Right_re, Right_im)
Output contract: stems_spec [1, 4, 1025, 801] (Vocal spectrogram)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from sts01.config.settings import STS01Settings, get_settings
from sts01.core.runtime import cleanup_session, create_inference_session

SAMPLE_RATE = 44100
N_SAMPLES = 352800  # 8.0s @ 44.1 kHz
N_FFT = 2048
HOP_LENGTH = 441
WIN_LENGTH = 2048
N_CHANNELS = 2


def make_hanning_window(segment_len: int, overlap_frac: float = 0.25) -> np.ndarray:
    """Generate smooth Hanning crossfade window."""
    transition_len = int(segment_len * overlap_frac)
    window = np.ones(segment_len, dtype=np.float32)
    if transition_len > 0:
        hann_taper = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, transition_len, dtype=np.float32)))
        window[:transition_len] = hann_taper
        window[-transition_len:] = hann_taper[::-1]
    return window


class MelBandEngine:
    """Chunked overlap-add runner for Mel-Band RoFormer ONNX model."""

    def __init__(self, weights_dir: Path | str | None = None, settings: STS01Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.weights_dir = Path(weights_dir or self.settings.weights_dir) / "melband_roformer"
        self._stft_window = torch.hann_window(WIN_LENGTH, periodic=True)

    def get_onnx_path(self) -> Path:
        """Resolve Mel-Band RoFormer ONNX model based on active precision setting."""
        prec = self.settings.precision
        onnx_path = self.weights_dir / f"MelBandRoformer_{prec}.onnx"
        if onnx_path.is_file():
            return onnx_path

        # Fallback to alternate precision if selected precision not found
        alt_prec = "fp16" if prec == "fp32" else "fp32"
        alt_path = self.weights_dir / f"MelBandRoformer_{alt_prec}.onnx"
        if alt_path.is_file():
            return alt_path

        # Check for original download filename
        kim_path = self.weights_dir / "mel-roformer.fp16.onnx"
        if kim_path.is_file():
            return kim_path

        raise FileNotFoundError(
            f"Mel-Band RoFormer ONNX model not found in {self.weights_dir}. "
            "Please ensure MelBandRoformer_fp16.onnx or mel-roformer.fp16.onnx is placed in weights/melband_roformer/."
        )

    def separate(
        self,
        mix: np.ndarray,
        sample_rate: int = 44100,
        progress_cb: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, np.ndarray]:
        """Separate mix into 'vocals' and 'instrumental' using Mel-Band RoFormer ONNX.

        Args:
            mix: Audio array of shape (2, samples), float32 in [-1, 1].
            sample_rate: Sample rate (must be 44100).
            progress_cb: Optional progress callback func(chunk, total, stem).

        Returns:
            Dict containing 'vocals' and 'instrumental' numpy arrays.
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Mel-Band RoFormer requires {SAMPLE_RATE} Hz, got {sample_rate} Hz.")
        if mix.ndim != 2 or mix.shape[0] != N_CHANNELS:
            raise ValueError(f"Expected (2, samples) stereo audio, got {mix.shape}")

        onnx_model_path = self.get_onnx_path()
        session = create_inference_session(onnx_model_path, self.settings)

        total_len = mix.shape[1]
        overlap_frac = self.settings.overlap
        overlap = int(N_SAMPLES * overlap_frac)
        stride = N_SAMPLES - overlap
        n_chunks = max(1, (total_len + stride - 1) // stride)
        window = make_hanning_window(N_SAMPLES, overlap_frac)

        vocals_accum = np.zeros((N_CHANNELS, total_len), dtype=np.float32)
        weight_accum = np.zeros(total_len, dtype=np.float32)

        try:
            for i in range(n_chunks):
                if is_cancelled and is_cancelled():
                    raise InterruptedError("Separation cancelled by user")
                start = i * stride
                end = min(start + N_SAMPLES, total_len)
                chunk_len = end - start

                chunk = mix[:, start:end]
                if chunk.shape[1] < N_SAMPLES:
                    chunk = np.pad(chunk, ((0, 0), (0, N_SAMPLES - chunk.shape[1])), mode="constant")

                # 1. Forward STFT: (2, 352800) -> 4 channels (L_re, L_im, R_re, R_im) @ (1025, 801)
                chunk_torch = torch.from_numpy(chunk)
                spec_l = torch.stft(
                    chunk_torch[0],
                    n_fft=N_FFT,
                    hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH,
                    window=self._stft_window,
                    center=True,
                    return_complex=True,
                )
                spec_r = torch.stft(
                    chunk_torch[1],
                    n_fft=N_FFT,
                    hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH,
                    window=self._stft_window,
                    center=True,
                    return_complex=True,
                )

                mix_spec = torch.stack(
                    [spec_l.real, spec_l.imag, spec_r.real, spec_r.imag], dim=0
                ).unsqueeze(0).numpy().astype(np.float32)  # [1, 4, 1025, 801]

                # 2. ONNX Runtime Execution
                ort_out = session.run(["stems_spec"], {"mix_spec": mix_spec})[0]  # [1, 4, 1025, 801]

                # 3. Inverse STFT to recover time-domain vocals
                vocal_l = torch.complex(torch.from_numpy(ort_out[0, 0]), torch.from_numpy(ort_out[0, 1]))
                vocal_r = torch.complex(torch.from_numpy(ort_out[0, 2]), torch.from_numpy(ort_out[0, 3]))

                wav_l = torch.istft(
                    vocal_l,
                    n_fft=N_FFT,
                    hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH,
                    window=self._stft_window,
                    center=True,
                    length=N_SAMPLES,
                )
                wav_r = torch.istft(
                    vocal_r,
                    n_fft=N_FFT,
                    hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH,
                    window=self._stft_window,
                    center=True,
                    length=N_SAMPLES,
                )
                vocal_chunk = torch.stack([wav_l, wav_r], dim=0).numpy().astype(np.float32)

                # 4. Overlap-add accumulation with Hanning taper
                vocals_accum[:, start:end] += vocal_chunk[:, :chunk_len] * window[:chunk_len]
                weight_accum[start:end] += window[:chunk_len]

                if progress_cb:
                    progress_cb(i + 1, n_chunks, "vocals")

            # Normalize overlap weights
            norm_mask = weight_accum > 1e-6
            vocals_accum[:, norm_mask] /= weight_accum[norm_mask]

            # Derive instrumental: Instrumental = Mix - Vocals
            instrumental = mix - vocals_accum

            return {
                "vocals": vocals_accum,
                "instrumental": instrumental,
            }

        finally:
            if self.settings.low_vram:
                cleanup_session(session)
