"""Cascaded, Parallel, and Selective Stem Routing Orchestrator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import soundfile as sf

from sts01.config.settings import STS01Settings, get_settings
from sts01.models.htdemucs.engine import HTDemucsEngine
from sts01.models.melband.engine import MelBandEngine

TARGET_SR = 44100
AVAILABLE_STEMS = ["vocals", "drums", "bass", "guitar", "piano", "other", "instrumental"]


def load_and_preprocess_audio(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Load audio file and normalize to (2, samples) float32 @ 44.1 kHz stereo."""
    audio_path_str = str(audio_path)
    if not Path(audio_path_str).is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path_str}")

    data, sr = sf.read(audio_path_str, dtype="float32", always_2d=True)
    data = data.T  # Transpose (samples, channels) -> (channels, samples)

    if data.shape[0] == 1:
        data = np.repeat(data, 2, axis=0)
    elif data.shape[0] > 2:
        data = data[:2]

    if sr != TARGET_SR:
        import scipy.signal
        gcd = math.gcd(sr, TARGET_SR)
        up = TARGET_SR // gcd
        down = sr // gcd
        resampled_l = scipy.signal.resample_poly(data[0], up, down).astype(np.float32)
        resampled_r = scipy.signal.resample_poly(data[1], up, down).astype(np.float32)
        data = np.stack([resampled_l, resampled_r], axis=0)
        sr = TARGET_SR

    return data, sr


class SeparationPipeline:
    """Orchestrates stem demixing with user-selectable stems and time-range slicing."""

    def __init__(self, settings: STS01Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.melband_engine = MelBandEngine(settings=self.settings)
        self.htdemucs_engine = HTDemucsEngine(settings=self.settings)
        self.is_cancelled = False

    def cancel(self) -> None:
        """Signal cancellation to active running pipeline."""
        self.is_cancelled = True

    def run(
        self,
        audio_input: str | Path | np.ndarray,
        mode: str | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        selected_stems: Sequence[str] | None = None,
        feed_melband_instrumental: bool | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Execute stem separation for only user-selected stems and time slice.

        Args:
            audio_input: Path to audio file or existing (2, samples) numpy array.
            mode: Legacy mode string for backward compatibility.
            progress_cb: Progress reporting callback func(fraction, message).
            selected_stems: Specific stems to separate (vocals, drums, bass, other, instrumental).
            feed_melband_instrumental: If True, HTDemucs separates the Mel-Band instrumental residual.
            start_sec: Optional start time offset in seconds.
            end_sec: Optional end time offset in seconds (None or 0 = until end of audio).
        """
        self.is_cancelled = False

        # 1. Load Audio
        if isinstance(audio_input, (str, Path)):
            if progress_cb:
                progress_cb(0.02, "Loading and normalizing audio to 44.1 kHz stereo...")
            mix, sr = load_and_preprocess_audio(audio_input)
        else:
            mix = audio_input
            sr = TARGET_SR

        # 2. Time-Range Slicing
        total_samples = mix.shape[1]
        total_dur = total_samples / TARGET_SR
        start_s = max(0.0, float(start_sec or 0.0))
        end_s = total_dur if (end_sec is None or end_sec <= 0.0) else min(total_dur, float(end_sec))

        if start_s > 0.0 or end_s < total_dur:
            if end_s <= start_s:
                raise ValueError(f"Invalid time range: start ({start_s:.2f}s) >= end ({end_s:.2f}s)")
            s_idx = int(start_s * TARGET_SR)
            e_idx = int(end_s * TARGET_SR)
            mix = mix[:, s_idx:e_idx]
            if progress_cb:
                progress_cb(0.04, f"Selected range: {start_s:.1f}s to {end_s:.1f}s ({mix.shape[1]/TARGET_SR:.1f}s)")

        # 3. Determine Active Stems and Routing
        if selected_stems is not None:
            active_stems = [s.lower() for s in selected_stems if s.lower() in AVAILABLE_STEMS]
        elif mode == "melband_only":
            active_stems = ["vocals", "instrumental"]
        elif mode == "htdemucs_only":
            active_stems = ["drums", "bass", "other", "vocals", "guitar", "piano"]
        else:
            active_stems = ["vocals", "drums", "bass", "guitar", "piano", "other", "instrumental"]

        if feed_melband_instrumental is None:
            feed_melband_instrumental = (mode == "cascaded" or mode is None or self.settings.separation_mode == "cascaded")

        if not active_stems:
            raise ValueError("No valid stems selected for separation.")

        stems: dict[str, np.ndarray] = {}
        has_6s = bool(self.htdemucs_engine.get_model_6s_path())
        six_s_needed = [s for s in ["guitar", "piano", "other"] if s in active_stems] if has_6s else [s for s in ["guitar", "piano"] if s in active_stems]
        ft_stems_needed = [s for s in ["drums", "bass"] if s in active_stems]
        if not has_6s and "other" in active_stems:
            ft_stems_needed.append("other")

        all_ht_needed = ft_stems_needed + six_s_needed
        need_melband = (
            "vocals" in active_stems
            or "instrumental" in active_stems
            or (feed_melband_instrumental and len(all_ht_needed) > 0)
        )

        melband_result: dict[str, np.ndarray] | None = None

        # 4. Stage 1: Mel-Band RoFormer (if needed)
        if need_melband:
            if self.is_cancelled:
                raise InterruptedError("Separation cancelled by user")
            if progress_cb:
                progress_cb(0.06, "Running Mel-Band RoFormer (Vocals & Instrumental)...")

            def _mb_prog(chunk: int, total: int, stem: str) -> None:
                if progress_cb:
                    frac = 0.06 + 0.38 * (chunk / max(1, total))
                    progress_cb(frac, f"Mel-Band chunk {chunk}/{total}")

            melband_result = self.melband_engine.separate(
                mix, sr, progress_cb=_mb_prog, is_cancelled=lambda: self.is_cancelled
            )

            if "vocals" in active_stems:
                stems["vocals"] = melband_result["vocals"]
            if "instrumental" in active_stems:
                stems["instrumental"] = melband_result["instrumental"]

            if self.is_cancelled:
                raise InterruptedError("Separation cancelled by user")

        # 5. Stage 2: HTDemucs FT for Drums & Bass specialists
        ht_source = (melband_result["instrumental"] if (feed_melband_instrumental and melband_result is not None) else mix) if (ft_stems_needed or six_s_needed) else mix

        if ft_stems_needed:
            if self.is_cancelled:
                raise InterruptedError("Separation cancelled by user")
            if progress_cb:
                progress_cb(0.45, f"Running HTDemucs FT on {ft_stems_needed}...")

            def _ht_prog(step: int, total: int, stem: str) -> None:
                if progress_cb:
                    frac = 0.45 + 0.25 * (step / max(1, total))
                    progress_cb(frac, f"HTDemucs FT [{stem}] step {step}/{total}")

            ht_res = self.htdemucs_engine.separate(
                ht_source,
                sr,
                stems_to_run=ft_stems_needed,
                progress_cb=_ht_prog,
                is_cancelled=lambda: self.is_cancelled,
            )
            for k in ft_stems_needed:
                if k in ht_res:
                    stems[k] = ht_res[k]

        # 6. Stage 3: HTDemucs 6s for Guitar, Piano, and the last Other stem
        if six_s_needed and has_6s:
            if self.is_cancelled:
                raise InterruptedError("Separation cancelled by user")
            if progress_cb:
                progress_cb(0.72, f"Running HTDemucs 6s on {six_s_needed}...")

            def _six_prog(chunk: int, total: int, stem: str) -> None:
                if progress_cb:
                    frac = 0.72 + 0.26 * (chunk / max(1, total))
                    progress_cb(frac, f"HTDemucs 6s chunk {chunk}/{total} [{stem}]")

            six_res = self.htdemucs_engine.separate_6s(
                ht_source,
                sr,
                stems_to_run=six_s_needed,
                progress_cb=_six_prog,
                is_cancelled=lambda: self.is_cancelled,
            )
            for k in six_s_needed:
                if k in six_res:
                    stems[k] = six_res[k]

        if self.is_cancelled:
            raise InterruptedError("Separation cancelled by user")

        if progress_cb:
            progress_cb(1.0, f"Separation complete ({len(stems)} stem{'s' if len(stems) != 1 else ''} ready).")

        return stems
