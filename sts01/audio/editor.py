"""Audio I/O, non-destructive region editing, DAW mixer, and multi-format export."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44100
FADE_SAMPLES_5MS = int(0.005 * SAMPLE_RATE)  # 220 samples for 5ms anti-click crossfade


@dataclass
class RegionEdit:
    """Non-destructive region edit specification."""

    start_sec: float
    end_sec: float
    action: Literal["silence", "attenuate"]  # silence = 0x, attenuate = -6dB (0.5x)


@dataclass
class StemTrack:
    """Representation of an isolated stem with non-destructive mixer and edit states."""

    name: str
    raw_audio: np.ndarray  # (2, samples) float32
    include_in_mix: bool = True
    mute: bool = False
    solo: bool = False
    gain_db: float = 0.0  # -24.0 dB to +6.0 dB
    pan: float = 0.0  # -1.0 (Left) to +1.0 (Right)
    trim_start_sec: float = 0.0
    trim_end_sec: float = 0.0  # 0.0 means full duration
    region_edits: list[RegionEdit] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return self.raw_audio.shape[1] / SAMPLE_RATE

    def add_region_edit(self, start: float, end: float, action: Literal["silence", "attenuate"]) -> None:
        """Add a non-destructive region edit, clamping within track bounds."""
        s = max(0.0, min(start, self.duration_sec))
        e = max(s, min(end, self.duration_sec))
        if e > s:
            self.region_edits.append(RegionEdit(start_sec=s, end_sec=e, action=action))

    def undo_region_edit(self) -> RegionEdit | None:
        """Pops and returns the most recent non-destructive region edit."""
        return self.region_edits.pop() if self.region_edits else None

    def clear_region_edits(self) -> None:
        """Reset all non-destructive region edits returning stem to raw state."""
        self.region_edits.clear()
        self.trim_start_sec = 0.0
        self.trim_end_sec = 0.0


def apply_peak_limiter(audio: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    """Apply lookahead soft-knee brickwall peak limiting to prevent digital clipping."""
    peak = float(np.max(np.abs(audio)))
    if peak <= ceiling or peak < 1e-6:
        return audio

    # Smooth gain reduction with soft-knee saturation
    out = np.copy(audio)
    gain_reduction = ceiling / peak
    # Soft tanh saturation above threshold for musical transparency
    threshold = ceiling * 0.90
    mask = np.abs(out) > threshold
    if np.any(mask):
        excess = np.abs(out[mask]) - threshold
        scale = (ceiling - threshold) * np.tanh(excess / (ceiling - threshold + 1e-8))
        out[mask] = np.sign(out[mask]) * (threshold + scale)
    out *= gain_reduction
    return np.clip(out, -ceiling, ceiling)


class AudioEditor:
    """Non-destructive audio processing engine and multi-track stem mixer."""

    @staticmethod
    def render_track(track: StemTrack) -> np.ndarray:
        """Render single stem track applying all non-destructive edits and mixer gains."""
        audio = np.copy(track.raw_audio)  # (2, samples)
        total_samples = audio.shape[1]

        # 1. Apply Region Edits with 5ms smooth half-cosine crossfades
        for edit in track.region_edits:
            start_idx = int(edit.start_sec * SAMPLE_RATE)
            end_idx = min(total_samples, int(edit.end_sec * SAMPLE_RATE))
            if end_idx <= start_idx:
                continue

            target_gain = 0.0 if edit.action == "silence" else 0.5  # -6 dB
            fade_len = min(FADE_SAMPLES_5MS, (end_idx - start_idx) // 2)

            # Core region attenuation
            audio[:, start_idx:end_idx] *= target_gain

            # Anti-click crossfade at boundary start
            if fade_len > 0 and start_idx >= fade_len:
                t = np.linspace(0, np.pi, fade_len, dtype=np.float32)
                curve = 0.5 * (1.0 + np.cos(t))  # 1.0 down to 0.0
                curr = audio[:, start_idx - fade_len : start_idx]
                audio[:, start_idx - fade_len : start_idx] = curr * (target_gain + (1.0 - target_gain) * curve)

        # 2. Trim Boundaries
        start_samp = int(max(0.0, track.trim_start_sec) * SAMPLE_RATE)
        end_samp = (
            int(track.trim_end_sec * SAMPLE_RATE)
            if track.trim_end_sec > 0.0
            else total_samples
        )
        end_samp = min(total_samples, max(start_samp + 1, end_samp))
        if start_samp > 0 or end_samp < total_samples:
            trimmed = np.zeros_like(audio)
            trimmed[:, start_samp:end_samp] = audio[:, start_samp:end_samp]
            audio = trimmed

        # 3. Gain scaling: 10 ** (dB / 20)
        gain_lin = 10.0 ** (track.gain_db / 20.0)
        audio *= gain_lin

        # 5. Equal-Power Stereo Panning (-1.0 Left to +1.0 Right)
        # Angle theta in [0, pi/2]
        pan_val = max(-1.0, min(1.0, track.pan))
        angle = (pan_val + 1.0) * (math.pi / 4.0)
        left_gain = math.cos(angle)
        right_gain = math.sin(angle)
        audio[0] *= left_gain
        audio[1] *= right_gain

        return audio

    @classmethod
    def mix_tracks(
        cls, tracks: list[StemTrack], ceiling: float = 0.99
    ) -> np.ndarray:
        """Mix checked stems into a single master audio array with brickwall limiting."""
        # Solo logic: if any track is soloed, only soloed tracks are audible
        has_solo = any(t.solo for t in tracks)

        rendered_stems: list[np.ndarray] = []
        max_len = 0

        for track in tracks:
            if not track.include_in_mix:
                continue
            if track.mute:
                continue
            if has_solo and not track.solo:
                continue

            rendered = cls.render_track(track)
            rendered_stems.append(rendered)
            max_len = max(max_len, rendered.shape[1])

        if not rendered_stems:
            return np.zeros((2, 44100), dtype=np.float32)

        # Sum stems
        mix_out = np.zeros((2, max_len), dtype=np.float32)
        for s in rendered_stems:
            mix_out[:, : s.shape[1]] += s

        # Brickwall limiting
        return apply_peak_limiter(mix_out, ceiling=ceiling)

    @staticmethod
    def trim_silence(audio: np.ndarray, threshold: float = 1e-4) -> np.ndarray:
        """Trim leading and trailing empty whitespace (near-silence) from audio buffer."""
        if audio is None or audio.size == 0:
            return audio
        energy = np.max(np.abs(audio), axis=0) if audio.ndim == 2 else np.abs(audio)
        non_zero = np.where(energy > threshold)[0]
        if len(non_zero) == 0:
            return audio
        s_idx, e_idx = max(0, int(non_zero[0])), min(len(energy), int(non_zero[-1]) + 1)
        return audio[:, s_idx:e_idx] if audio.ndim == 2 else audio[s_idx:e_idx]

    @staticmethod
    def export_audio(
        audio: np.ndarray,
        dest_path: str | Path,
        fmt: str = "mp3_320",
        sample_rate: int = 44100,
        include_whitespace: bool = False,
    ) -> Path:
        """Export audio array to disk in selected audio format."""
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if not include_whitespace and audio is not None and audio.size > 0:
            audio = AudioEditor.trim_silence(audio)
        audio_t = audio.T.astype(np.float32)

        fmt_lower = fmt.lower()
        if fmt_lower.startswith("mp3"):
            dest_path = dest_path.with_suffix(".mp3")
            bitrate = "320k" if "320" in fmt_lower else "192k"
            ffmpeg_bin = shutil.which("ffmpeg")
            temp_wav = dest_path.with_name(f".temp_{dest_path.stem}.wav")
            try:
                sf.write(str(temp_wav), audio_t, sample_rate, subtype="PCM_16", format="WAV")
                if ffmpeg_bin:
                    subprocess.run(
                        [ffmpeg_bin, "-y", "-i", str(temp_wav), "-b:a", bitrate, str(dest_path)],
                        check=True,
                        capture_output=True,
                    )
                    return dest_path
            except Exception:
                pass
            finally:
                if temp_wav.is_file():
                    temp_wav.unlink(missing_ok=True)
            # Fallback if ffmpeg is absent: write WAV
            dest_path = dest_path.with_suffix(".wav")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="PCM_24", format="WAV")
        elif fmt_lower == "wav_16":
            dest_path = dest_path.with_suffix(".wav")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="PCM_16", format="WAV")
        elif fmt_lower == "wav_24":
            dest_path = dest_path.with_suffix(".wav")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="PCM_24", format="WAV")
        elif fmt_lower == "wav_32f":
            dest_path = dest_path.with_suffix(".wav")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="FLOAT", format="WAV")
        elif fmt_lower == "flac":
            dest_path = dest_path.with_suffix(".flac")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="PCM_24", format="FLAC")
        elif fmt_lower == "ogg":
            dest_path = dest_path.with_suffix(".ogg")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="VORBIS", format="OGG")
        else:
            dest_path = dest_path.with_suffix(".wav")
            sf.write(str(dest_path), audio_t, sample_rate, subtype="PCM_24", format="WAV")

        return dest_path

