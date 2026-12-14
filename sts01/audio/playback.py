"""Low-latency audio playback controller using sounddevice OutputStream & flet-audio."""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

if TYPE_CHECKING:
    from sts01.audio.editor import StemTrack

_ACTIVE_PLAYBACK: PlaybackController | None = None
_EXCLUDED_DEVICE_PREFIXES = ("microsoft sound mapper", "primary sound driver")


def get_active_playback() -> PlaybackController | None:
    """Return the most recently created or active PlaybackController."""
    return _ACTIVE_PLAYBACK


def list_clean_output_devices() -> list[tuple[int, str]]:
    """Return filtered, deduplicated output audio devices for a single clean host API."""
    try:
        devices = sd.query_devices()
    except Exception:
        return []

    try:
        hostapis = list(sd.query_hostapis())
    except Exception:
        hostapis = []

    preferred_hostapi: int | None = None
    if hostapis:
        for target_name in ("Windows DirectSound", "MME"):
            for api_idx, api_info in enumerate(hostapis):
                if str(api_info.get("name", "")).strip() == target_name:
                    preferred_hostapi = api_idx
                    break
            if preferred_hostapi is not None:
                break
        if preferred_hostapi is None:
            try:
                def_api = getattr(sd.default, "hostapi", None)
                if isinstance(def_api, int) and 0 <= def_api < len(hostapis):
                    preferred_hostapi = def_api
            except Exception:
                preferred_hostapi = None

    candidates: list[tuple[int, str]] = []
    fallback_mappers: list[tuple[int, str]] = []
    seen_names: set[str] = set()

    for idx, dev in enumerate(devices):
        if dev.get("max_output_channels", 0) <= 0:
            continue
        if preferred_hostapi is not None and dev.get("hostapi") is not None and dev.get("hostapi") != preferred_hostapi:
            continue
        raw_name = str(dev.get("name", "")).strip()
        if not raw_name:
            continue
        norm = raw_name.lower()
        if "@system32\\" in norm or raw_name.endswith("()"):
            continue
        if norm in seen_names:
            continue
        seen_names.add(norm)
        if norm.startswith(_EXCLUDED_DEVICE_PREFIXES):
            fallback_mappers.append((idx, raw_name))
        else:
            candidates.append((idx, raw_name))

    return candidates or fallback_mappers


class PlaybackController:
    """Manages continuous audio stream with sample-accurate seeking and dual-mode playback."""

    def __init__(self, on_tick: Callable[[float, float], None] | None = None) -> None:
        global _ACTIVE_PLAYBACK
        _ACTIVE_PLAYBACK = self
        self.on_tick = on_tick
        self.is_playing: bool = False
        self.master_volume: float = 1.0
        self.master_pan: float = 0.0
        self.sample_pos: int = 0
        self.ab_mode: str = "stem"  # "stem" or "source"
        self._device: int | None = None
        self.loop_enabled: bool = True
        self.loop_range: tuple[float, float] | None = None

        self.is_web_mode: bool = False
        self.mute_host_output: bool = False
        self.web_audio: Any = None
        self.session_id: str = "default"
        self._page: Any = None
        self._play_start_time: float = 0.0
        self._seek_offset_sec: float = 0.0

        self.web_state: dict[str, Any] = {
            "action": "init",
            "src": "",
            "is_playing": False,
            "current_time": 0.0,
            "volume": self.master_volume,
            "version": 0,
            "loop_enabled": True,
            "loop_range": None,
        }

        # Pure audio data list (never touches UI controls in C thread)
        self.active_tracks: list[StemTrack] = []
        self._total_duration_sec: float = 0.0

        self._lock = threading.Lock()
        self._stream: sd.OutputStream | None = None

        self._init_stream()

    def _update_web_state(self, action: str, **kwargs: Any) -> None:
        if not self.is_web_mode:
            return
        self.web_state["action"] = action
        self.web_state["is_playing"] = self.is_playing
        self.web_state["current_time"] = self.current_time
        self.web_state["volume"] = self.master_volume
        self.web_state["loop_enabled"] = self.loop_enabled
        self.web_state["loop_range"] = self.loop_range
        self.web_state.update(kwargs)
        self.web_state["version"] = int(self.web_state.get("version", 0)) + 1

    def trigger_web_download(self, url: str, name: str) -> None:
        self._update_web_state("download", download_url=url, download_name=name)

    def init_web_mode(self, page: Any, session_id: str) -> None:
        """Initialize browser-native audio state while muting host speakers."""
        import re
        self.is_web_mode, self.mute_host_output = True, True
        self._page = page
        clean_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(session_id))[:32]
        self.session_id = clean_id or "default"
        Path("assets/previews").mkdir(parents=True, exist_ok=True)
        self.web_audio = self.web_state
        if self.active_tracks: self.sync_web_preview()
        else: self._update_web_state("init", src="")

    def set_loop(self, enabled: bool, region: tuple[float, float] | None = None) -> None:
        with self._lock:
            self.loop_enabled, self.loop_range = enabled, region
        self._update_web_state("loop", loop_enabled=enabled, loop_range=region)

    def set_active_tracks(self, tracks: list[StemTrack]) -> None:
        """Safely update active track list from main thread."""
        with self._lock:
            self.active_tracks = list(tracks)
            max_samples = max((t.raw_audio.shape[1] for t in self.active_tracks if t.raw_audio is not None), default=0)
            self._total_duration_sec = max_samples / 44100.0
        if self.is_web_mode:
            self.sync_web_preview()

    def render_mix_audio(self) -> np.ndarray | None:
        """Mix currently active tracks into a single stereo numpy array."""
        with self._lock:
            tracks = [t for t in self.active_tracks if not t.mute and t.raw_audio is not None and t.raw_audio.shape[1] > 0]
            if any(t.solo for t in tracks):
                tracks = [t for t in tracks if t.solo]
            if not tracks:
                return None
            max_samples = max(t.raw_audio.shape[1] for t in tracks)
            if max_samples == 0:
                return None
            mix = np.zeros((2, max_samples), dtype=np.float32)
            for t in tracks:
                n = t.raw_audio.shape[1]
                gain_lin = 10.0 ** (t.gain_db / 20.0)
                angle = (max(-1.0, min(1.0, t.pan)) + 1.0) * (math.pi / 4.0)
                mix[0, :n] += t.raw_audio[0] * (gain_lin * math.cos(angle))
                mix[1, :n] += t.raw_audio[1] * (gain_lin * math.sin(angle))
            peak = float(np.max(np.abs(mix)))
            if peak > 1.0:
                mix /= peak
            return mix

    def sync_web_preview(self) -> None:
        """Render active mix to assets/previews/ and update client-side web audio source."""
        if not self.is_web_mode:
            return
        mix = self.render_mix_audio()
        if mix is None:
            return

        def _write() -> None:
            dest = Path("assets/previews") / f"preview_{self.session_id}.wav"
            tmp_dest = dest.with_name(f"tmp_{self.session_id}_{uuid.uuid4().hex[:8]}.wav")
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(tmp_dest), mix.T, 44100, subtype="PCM_16")
                os.replace(tmp_dest, dest)
                ts = int(time.time() * 1000)
                self._update_web_state("src", src=f"/previews/preview_{self.session_id}.wav?v={ts}")
            except Exception as exc:
                print(f"[!] Warning: sync_web_preview error: {exc}")
                try:
                    tmp_dest.unlink(missing_ok=True)
                except Exception:
                    pass

        threading.Thread(target=_write, daemon=True).start()

    def _init_stream(self) -> None:
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None

            try:
                self._stream = sd.OutputStream(
                    samplerate=44100,
                    channels=2,
                    dtype=np.float32,
                    device=self._device,
                    callback=self._audio_callback,
                    blocksize=2048,
                )
                self._stream.start()
            except Exception as exc:
                print(f"[!] Note: Host soundcard OutputStream inactive: {exc}")

    def _audio_callback(
        self, outdata: np.ndarray, frames: int, time_info: Any, status: Any
    ) -> None:
        """Audio callback running continuously in sounddevice C thread."""
        if not self.is_playing:
            outdata.fill(0)
            return

        with self._lock:
            tracks = self.active_tracks
            if not tracks:
                outdata.fill(0)
                return

            max_samples = max((t.raw_audio.shape[1] for t in tracks if t.raw_audio is not None), default=0)
            if max_samples == 0:
                self.is_playing = False; self.sample_pos = 0; outdata.fill(0); return

            l_start = int(self.loop_range[0] * 44100) if (self.loop_enabled and self.loop_range) else 0
            l_end = min(max_samples, int(self.loop_range[1] * 44100)) if (self.loop_enabled and self.loop_range) else max_samples

            if self.sample_pos >= l_end or self.sample_pos < l_start:
                if self.loop_enabled: self.sample_pos = l_start
                else:
                    self.is_playing = False; self.sample_pos = 0; outdata.fill(0); return

            cur_pos = self.sample_pos
            end_pos = min(l_end, cur_pos + frames)
            c_len = max(0, end_pos - cur_pos)
            self.sample_pos = l_start if (c_len < frames and self.loop_enabled) else (end_pos if c_len == frames else 0)
            if c_len < frames and not self.loop_enabled:
                self.is_playing = False

        if self.mute_host_output:
            outdata.fill(0)
            return

        # Chunk mixing across active tracks for native DAC
        out = np.zeros((2, frames), dtype=np.float32)
        has_solo = any(t.solo for t in tracks)
        chunk_sec = cur_pos / 44100.0

        for t in tracks:
            if t.mute or (has_solo and not t.solo):
                continue
            if t.raw_audio is None or cur_pos >= t.raw_audio.shape[1]:
                continue

            t_end = min(t.raw_audio.shape[1], end_pos)
            if t_end <= cur_pos:
                continue

            chunk = t.raw_audio[:, cur_pos:t_end]
            n_samp = t_end - cur_pos

            chunk_mult = 1.0
            for edit in t.region_edits:
                if edit.start_sec <= chunk_sec <= edit.end_sec:
                    chunk_mult = 0.0 if edit.action == "silence" else 0.5
                    break

            gain_lin = (10.0 ** (t.gain_db / 20.0)) * chunk_mult
            angle = (max(-1.0, min(1.0, t.pan)) + 1.0) * (math.pi / 4.0)
            out[0, :n_samp] += chunk[0] * (gain_lin * math.cos(angle))
            out[1, :n_samp] += chunk[1] * (gain_lin * math.sin(angle))

        # Master volume and equal-power pan applied
        m_angle = (max(-1.0, min(1.0, self.master_pan)) + 1.0) * (math.pi / 4.0)
        out[0] *= self.master_volume * math.cos(m_angle) * 1.4142
        out[1] *= self.master_volume * math.sin(m_angle) * 1.4142
        outdata[:] = out.T
        if c_len < frames:
            outdata[c_len:].fill(0)

    @property
    def current_time(self) -> float:
        if self._stream is None:
            if self.is_playing and self._play_start_time > 0:
                pos = self._seek_offset_sec + (time.time() - self._play_start_time)
                if self.loop_enabled and self.loop_range:
                    ls, le = self.loop_range
                    if pos >= le:
                        self._play_start_time = time.time(); self._seek_offset_sec = ls; pos = ls
                elif pos >= self._total_duration_sec:
                    self.is_playing = False; pos = self._total_duration_sec
                return max(0.0, min(self._total_duration_sec, pos))
            return max(0.0, min(self._total_duration_sec, self._seek_offset_sec))
        return self.sample_pos / 44100.0

    @property
    def total_duration(self) -> float:
        return self._total_duration_sec

    def play(self) -> None:
        self.is_playing = True
        self._play_start_time = time.time()
        self._seek_offset_sec = self.current_time
        self._update_web_state("play")

    def pause(self) -> None:
        self.is_playing = False
        self._update_web_state("pause")

    def stop(self) -> None:
        with self._lock:
            self.is_playing = False
            self.sample_pos = 0
            self._seek_offset_sec = 0.0
            self._play_start_time = 0.0
        self._update_web_state("stop", current_time=0.0)
        if self.on_tick:
            self.on_tick(0.0, self._total_duration_sec)

    def seek(self, target_sec: float) -> None:
        with self._lock:
            self.sample_pos = max(0, int(target_sec * 44100.0))
            self._seek_offset_sec = target_sec
            self._play_start_time = time.time()
        self._update_web_state("seek", current_time=target_sec)
        if self.on_tick:
            self.on_tick(self.current_time, self._total_duration_sec)

    def set_volume(self, vol: float) -> None:
        self.master_volume = max(0.0, min(1.0, vol))
        self._update_web_state("volume", volume=self.master_volume)

    def set_pan(self, pan: float) -> None:
        self.master_pan = max(-1.0, min(1.0, pan))

    def set_device(self, dev_idx: int | None) -> None:
        self._device = dev_idx
        self._init_stream()

    def toggle_ab(self) -> str:
        self.ab_mode = "source" if self.ab_mode == "stem" else "stem"
        return self.ab_mode

    def close(self) -> None:
        self.is_playing = False
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
        self._update_web_state("close")
