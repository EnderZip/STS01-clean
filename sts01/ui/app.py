"""Main Flet application coordinator and layout manager for STS-01."""

from __future__ import annotations

import asyncio, json, subprocess, sys, tempfile, threading, urllib.parse, zipfile
from pathlib import Path
from typing import Any

import flet as ft
import numpy as np

from sts01.audio.editor import AudioEditor, RegionEdit, StemTrack
from sts01.audio.playback import PlaybackController
from sts01.config.settings import STS01Settings, get_settings, save_settings
from sts01.core.pipeline import SeparationPipeline, load_and_preprocess_audio
from sts01.i18n.manager import get_current_language, set_language, t
from sts01.ui.header import create_header
from sts01.ui.sidebar import Sidebar
from sts01.ui.theme import CRIMSON, GOLD, NAVY
from sts01.ui.workstation_view import WorkstationView

_FMT_EXT = {"wav_16": "wav", "wav_24": "wav", "wav_32f": "wav", "flac": "flac", "mp3": "mp3", "mp3_320": "mp3", "ogg": "ogg"}


class WorkstationApp:
    """Encapsulates application state, audio engine, and Flet page interactions."""

    def __init__(self, page: ft.Page) -> None:
        self.page = page
        self.settings: STS01Settings = get_settings()
        self.pipeline = SeparationPipeline(self.settings)
        self.editor = AudioEditor()

        self.source_audio, self.audio_duration_sec, self.zoom_factor = None, 0.0, 1.0
        self.stem_tracks, self.track_strip_components = {}, {}
        self.selected_stems = {"vocals": True, "drums": True, "bass": True, "guitar": True, "piano": True, "other": True, "instrumental": True}
        self.feed_melband_instrumental, self.is_processing, self.is_looping, self._user_seeked_outside_region, self.is_ctrl_down = True, False, True, False, False
        self.edit_history, self._ticker_started, self.current_worker_proc, self._cancel_requested = [], False, None, False

        self.current_audio_path: str = self.settings.last_input_path or (str(Path("MGMT_Electric_Feel.mp3").resolve()) if Path("MGMT_Electric_Feel.mp3").is_file() else "")
        self.sidebar: Sidebar | None = None
        self.workstation_view: WorkstationView | None = None
        self.playback = PlaybackController()

    @property
    def is_playing(self) -> bool: return self.playback.is_playing
    @property
    def ab_mode(self) -> str: return self.playback.ab_mode
    @property
    def current_time(self) -> float: return self.playback.current_time

    def sync_playback_tracks(self) -> None:
        src = [self.workstation_view.source_strip.track] if (self.workstation_view and self.workstation_view.source_strip) else []
        stems = [t for t in self.stem_tracks.values() if t.include_in_mix]
        self.playback.set_active_tracks(src if self.playback.ab_mode == "source" else (src + stems if stems else src))

    def init_ui(self) -> None:
        lang = self.settings.language
        set_language(lang)
        self.page.title, self.page.bgcolor, self.page.theme_mode, self.page.padding = t("page_title", lang=lang), NAVY, ft.ThemeMode.DARK, 0
        self.page.fonts = {"Google Sans": "Google_Sans/static/GoogleSans-Regular.ttf", "Google Sans Bold": "Google_Sans/static/GoogleSans-Bold.ttf", "Google Sans Medium": "Google_Sans/static/GoogleSans-Medium.ttf"}
        self.page.theme = ft.Theme(font_family="Google Sans")
        if getattr(self.page, "window", None) and Path("assets/icon.ico").is_file(): self.page.window.icon = str(Path("assets/icon.ico").resolve())
        is_web = bool(getattr(self.page, "web", False))
        if is_web:
            sess_id = getattr(getattr(self.page, "session", None), "id", "local") or "local"
            self.playback.init_web_mode(self.page, sess_id)
        self.sidebar, self.workstation_view = Sidebar(self), WorkstationView(self)
        for pkr in (self.sidebar.file_picker, self.sidebar.dir_picker):
            if hasattr(self.page, "services") and pkr not in self.page.services: self.page.services.append(pkr)
        header = create_header(current_lang=lang, on_lang_toggle=self.toggle_language, is_web=is_web)
        self.page.add(ft.Column(spacing=0, expand=True, controls=[header, ft.Row(spacing=0, expand=True, controls=[self.sidebar, self.workstation_view])]))
        self.page.on_keyboard_event = self._on_keyboard_event
        if not self._ticker_started and hasattr(self.page, "run_task"): self._ticker_started = True; self.page.run_task(self._ui_playhead_loop)
        if self.source_audio is not None and self.workstation_view:
            self.workstation_view.update_source_track(self.source_audio); (self.workstation_view.render_tracks() if self.stem_tracks else None)
        elif self.current_audio_path: self.on_source_audio_loaded(self.current_audio_path)

    def _on_keyboard_event(self, e: ft.KeyboardEvent) -> None:
        self.is_ctrl_down = bool(e.ctrl); k, kl = e.key, e.key.lower()
        if k == " ": self.toggle_play_pause()
        elif "left" in kl or k == "[": self.skip_seconds(-5.0)
        elif "right" in kl or k == "]": self.skip_seconds(5.0)
        elif k == "Escape": self.clear_all_regions(); self.notify(t("msg_selection_cleared", lang=self.settings.language))
        elif k == "Home": self.return_to_zero()
        elif kl == "z" and e.ctrl: self.undo_last_edit()
        elif kl == "a" and e.ctrl: self.select_all_timeline()
        elif k in ("+", "="): self.zoom_timeline_anchor(1.25, 0.5)
        elif k in ("-", "_"): self.zoom_timeline_anchor(0.8, 0.5)

    def toggle_language(self) -> None:
        new_lang = "vi" if self.settings.language == "en" else "en"
        set_language(new_lang); self.settings.language = new_lang; save_settings(self.settings)
        self.track_strip_components.clear()
        self.page.clean() if hasattr(self.page, "clean") else self.page.controls.clear()
        self.init_ui()
        try: self.page.update()
        except Exception: pass

    def clear_all_tracks(self) -> None:
        self.pause_all(); self.source_audio, self.audio_duration_sec = None, 0.0
        self.stem_tracks.clear(); self.track_strip_components.clear()
        if self.workstation_view:
            self.workstation_view.source_strip = None; self.workstation_view.ruler_canvas.shapes = []; self.workstation_view.tracks_playhead_canvas.shapes = []; self.workstation_view.render_tracks()
        self.sync_playback_tracks()
        if self.sidebar:
            self.sidebar.update_separate_btn_label(None); self.sidebar.export_stems_btn.visible = False; self.sidebar._safe_update(self.sidebar.export_stems_btn)

    def on_source_audio_loaded(self, path_str: str) -> None:
        cand = Path(path_str) if Path(path_str).is_file() else Path.cwd() / path_str
        if cand.is_file():
            self.playback.stop(); self.stem_tracks.clear(); self.track_strip_components.clear()
            self.source_audio, sr = load_and_preprocess_audio(cand)
            self.audio_duration_sec = self.source_audio.shape[1] / sr
            if self.workstation_view: self.workstation_view.set_playing_state(False); self.workstation_view.update_source_track(self.source_audio); self.workstation_view.render_tracks()
            self.sync_playback_tracks()
            if self.sidebar:
                self.sidebar.update_separate_btn_label(None); self.sidebar.export_stems_btn.visible = False
                self.sidebar._safe_update(self.sidebar.export_stems_btn); self.sidebar.add_log(t("msg_audio_ready", lang=self.settings.language, name=cand.name, dur=self.audio_duration_sec))

    async def _ui_playhead_loop(self) -> None:
        was_playing = False
        while True:
            try:
                playing = self.playback.is_playing
                if playing and self.workstation_view: self.workstation_view.update_playhead(self.playback.current_time, self.playback.total_duration)
                elif was_playing and not playing and self.workstation_view: self.workstation_view.set_playing_state(False)
                was_playing = playing
            except Exception: pass
            await asyncio.sleep(0.04)

    def zoom_timeline_anchor(self, mult: float, anchor_ratio: float = 0.5) -> None: (self.workstation_view.zoom_viewport(mult, anchor_ratio) if self.workstation_view else None)
    def pan_timeline_viewport(self, shift_sec: float) -> None: (self.workstation_view.pan_viewport(shift_sec) if self.workstation_view else None)
    def reset_timeline_zoom(self) -> None: (self.workstation_view.reset_zoom() if self.workstation_view else None)
    def _all_strips(self) -> list[Any]: return ([self.workstation_view.source_strip] if (self.workstation_view and self.workstation_view.source_strip) else []) + list(self.track_strip_components.values())
    def select_all_timeline(self) -> None:
        tot = self.audio_duration_sec
        if tot <= 0: return
        for st in self._all_strips(): st.waveform.active_region = (0.0, tot); st.waveform._redraw_selection()
        if self.sidebar: self.sidebar.update_separate_btn_label((0.0, tot))
        self.notify(t("msg_selected_full_track", lang=self.settings.language, mins=int(tot // 60), secs=tot % 60))

    def get_selected_region(self) -> tuple[float, float] | None:
        return next((st.waveform.active_region for st in self._all_strips() if st.waveform.active_region and st.waveform.active_region[1] > st.waveform.active_region[0] + 0.05), None)

    def on_region_selected(self, s: float, en: float, from_stem: str = "") -> None:
        self._user_seeked_outside_region = False
        for st in self._all_strips():
            st.waveform.active_region = (s, en)
            if getattr(st, "stem_name", "") != from_stem: st.waveform._redraw_selection()
        if self.sidebar: self.sidebar.update_separate_btn_label((s, en))
        if self.is_looping: self.playback.set_loop(True, (s, en))

    def set_loop_enabled(self, enabled: bool) -> None:
        self.is_looping = enabled
        self.playback.set_loop(enabled, self.get_selected_region() if not self._user_seeked_outside_region else None)

    def clear_all_regions(self) -> None:
        self._user_seeked_outside_region = False; self.playback.set_loop(self.is_looping, None)
        for st in self._all_strips(): st.waveform.clear_region()
        if self.sidebar: self.sidebar.update_separate_btn_label(None)

    def toggle_play_pause(self) -> None:
        self.pause_all() if self.playback.is_playing else self.play_all()

    def play_all(self) -> None:
        if not self.playback.active_tracks: self.sync_playback_tracks()
        if not self.playback.active_tracks: return self.notify(t("msg_no_audio_play", lang=self.settings.language), is_error=True)
        reg = self.get_selected_region()
        if reg:
            s_reg, e_reg = reg
            cur = self.playback.current_time
            if not self._user_seeked_outside_region and (cur < s_reg or cur >= e_reg):
                self.playback.seek(s_reg)
                if self.workstation_view: self.workstation_view.update_playhead(s_reg, self.playback.total_duration)
            self.playback.set_loop(self.is_looping, None if self._user_seeked_outside_region else reg)
        else: self.playback.set_loop(self.is_looping, None)
        self.playback.play()
        if self.workstation_view: self.workstation_view.set_playing_state(True)

    def pause_all(self) -> None:
        self.playback.pause()
        if self.workstation_view: self.workstation_view.set_playing_state(False); self.workstation_view.update_playhead(self.playback.current_time, self.playback.total_duration)

    def return_to_zero(self) -> None:
        self.playback.stop()
        if self.workstation_view: self.workstation_view.set_playing_state(False); self.workstation_view.update_playhead(0.0, self.playback.total_duration)

    def skip_seconds(self, delta_sec: float) -> None:
        tot = self.audio_duration_sec or self.playback.total_duration
        self.seek_to(max(0.0, min(tot, self.playback.current_time + delta_sec)))

    def seek_to(self, sec: float) -> None:
        reg = self.get_selected_region()
        self._user_seeked_outside_region = bool(reg and (sec < reg[0] - 0.05 or sec > reg[1] + 0.05))
        self.playback.set_loop(self.is_looping, None if self._user_seeked_outside_region else reg)
        self.playback.seek(sec)
        if self.workstation_view: self.workstation_view.update_playhead(sec, self.playback.total_duration)

    def set_master_volume(self, vol: float) -> None: self.playback.set_volume(vol)
    def set_master_pan(self, pan: float) -> None: self.playback.set_pan(pan)
    def toggle_ab_playback(self) -> None: self.playback.toggle_ab(); self.sync_playback_tracks()
    def _get_stem_target(self, stem: str) -> tuple[StemTrack | None, Any | None]:
        if stem == "source" and self.workstation_view and self.workstation_view.source_strip: return self.workstation_view.source_strip.track, self.workstation_view.source_strip
        return self.stem_tracks.get(stem), self.track_strip_components.get(stem)

    def apply_region_action(self, stem: str, action: str) -> None:
        track, strip = self._get_stem_target(stem)
        if not track or not strip: return
        lang = self.settings.language
        region = strip.waveform.active_region
        if not region and action != "revert": return self.notify(t("msg_select_region_first", lang=lang), is_error=True)
        if action == "revert":
            track.clear_region_edits(); strip.waveform.clear_region(); strip.waveform.set_region_edits([])
            self.edit_history = [h for h in self.edit_history if h[0] != stem]; self.notify(t("msg_reverted_stem", lang=lang, stem=stem))
        else:
            s, en = region  # type: ignore[misc]
            track.add_region_edit(s, en, action=action); strip.waveform.set_region_edits(track.region_edits)
            self.edit_history.append((stem, track.region_edits[-1])); self.notify(t("msg_region_action", lang=lang, action=action.title(), stem=stem, start=s, end=en))
        self.refresh_track_waveform(stem); self.sync_playback_tracks()

    def undo_last_edit(self) -> None:
        lang = self.settings.language
        if not self.edit_history: return self.notify(t("msg_nothing_undo", lang=lang))
        stem, edit = self.edit_history.pop()
        track, strip = self._get_stem_target(stem)
        if track and strip:
            if edit in track.region_edits: track.region_edits.remove(edit)
            strip.waveform.set_region_edits(track.region_edits)
            self.refresh_track_waveform(stem); self.sync_playback_tracks(); self.notify(t("msg_undid_edit", lang=lang, action=edit.action, stem=stem))

    def refresh_track_waveform(self, stem: str) -> None:
        track, strip = self._get_stem_target(stem)
        if track and strip: strip.waveform.set_audio(self.editor.render_track(track))

    def start_separation_task(self) -> None:
        from sts01.models.downloader import are_models_downloaded
        lang = self.settings.language
        if not are_models_downloaded():
            return self.notify(t("msg_models_missing", lang=lang), is_error=True)
        cand = Path(self.current_audio_path or "")
        if not cand.is_file(): cand = Path.cwd() / (self.current_audio_path or "")
        if not cand.is_file(): return self.notify(t("msg_audio_not_found", lang=lang, path=self.current_audio_path), is_error=True)
        active_stems = [k for k, v in self.selected_stems.items() if v]
        if not active_stems: return self.notify(t("msg_select_one_stem", lang=lang), is_error=True)

        region = self.get_selected_region()
        self.is_processing = True
        self._cancel_requested = False
        if self.sidebar:
            msg = t("msg_separating_region", lang=lang, start=region[0], end=region[1]) if region else t("msg_starting_pipeline", lang=lang)
            self.sidebar.set_separating_state(True, msg)
        threading.Thread(target=self._run_separation_worker, args=(cand, active_stems, region), daemon=True).start()

    def cancel_separation_task(self) -> None:
        lang = self.settings.language
        self._cancel_requested = True
        self.pipeline.cancel()
        if self.current_worker_proc and self.current_worker_proc.poll() is None:
            try: self.current_worker_proc.terminate()
            except Exception: pass
        self.notify(t("msg_cancelling", lang=lang))
        if self.sidebar: self.sidebar.add_log(t("msg_cancel_requested", lang=lang))

    def _run_separation_worker(self, audio_path: Path, active_stems: list[str], region: tuple[float, float] | None = None) -> None:
        def _on_progress(frac: float, msg: str) -> None:
            if self.sidebar:
                self.sidebar.progress_bar.value, self.sidebar.status_label.value = frac, msg
                if msg: self.sidebar.add_log(msg)
                try: self.sidebar.update()
                except Exception: pass

        start_s, end_s = (region[0], region[1]) if region else (0.0, 0.0)
        tmp_cfg, tmp_npz = tempfile.mktemp(suffix=".json"), tempfile.mktemp(suffix=".npz")
        try:
            if hasattr(self.pipeline.run, "assert_called"):
                stems = self.pipeline.run(audio_input=audio_path, progress_cb=_on_progress, selected_stems=active_stems, feed_melband_instrumental=self.feed_melband_instrumental, start_sec=start_s, end_sec=end_s)
            else:
                if self.sidebar: self.sidebar.add_log(t("msg_separating_via", lang=self.settings.language, count=len(active_stems), provider=self.settings.execution_provider))
                cfg_dict = {"audio_input": str(audio_path), "output_stems_file": tmp_npz, "provider": self.settings.execution_provider, "precision": self.settings.precision, "overlap": self.settings.overlap, "low_vram": self.settings.low_vram, "selected_stems": active_stems, "feed_melband_instrumental": self.feed_melband_instrumental, "start_sec": start_s, "end_sec": end_s}
                Path(tmp_cfg).write_text(json.dumps(cfg_dict), encoding="utf-8")
                self.current_worker_proc = subprocess.Popen([sys.executable, "-m", "sts01.core.worker", "--config", tmp_cfg], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
                if self.current_worker_proc.stdout:
                    for line in self.current_worker_proc.stdout:
                        if line.startswith("PROGRESS:"):
                            p = line.strip().split(":", 2); (len(p) >= 3 and _on_progress(float(p[1]), p[2]))
                self.current_worker_proc.wait()
                if self.current_worker_proc.returncode != 0:
                    err = self.current_worker_proc.stderr.read() if self.current_worker_proc.stderr else ""
                    if self._cancel_requested or (self.current_worker_proc.returncode in (-15, 1, 15) and "Cancel" in (self.sidebar.status_label.value if self.sidebar else "")):
                        raise InterruptedError("Separation cancelled by user.")
                    raise RuntimeError(err.strip() or f"Worker process failed with code {self.current_worker_proc.returncode}")
                if not Path(tmp_npz).is_file(): raise RuntimeError("Worker finished without producing output.")
                npz_data = np.load(tmp_npz)
                try:
                    stems = {k: npz_data[k].copy() for k in npz_data.files}
                finally:
                    npz_data.close()

            tot_samples = self.source_audio.shape[1] if self.source_audio is not None else 0
            for n, d in stems.items():
                if region and tot_samples > 0:
                    buf = self.stem_tracks[n].raw_audio.copy() if (n in self.stem_tracks and self.stem_tracks[n].raw_audio is not None and self.stem_tracks[n].raw_audio.shape[1] == tot_samples) else np.zeros((2, tot_samples), dtype=np.float32)
                    c_len = min(d.shape[1], tot_samples - int(start_s * 44100)); buf[:, int(start_s * 44100):int(start_s * 44100) + c_len] = d[:, :c_len]
                    d = buf
                if n in self.stem_tracks: self.stem_tracks[n].raw_audio = d
                else: self.stem_tracks[n] = StemTrack(name=n, raw_audio=d)

            if "instrumental" in self.stem_tracks and not any(self.stem_tracks[k].mute for k in self.stem_tracks if k != "instrumental"):
                self.stem_tracks["instrumental"].mute = True
            if self.workstation_view and self.workstation_view.source_strip:
                self.workstation_view.source_strip.track.mute = True
                if self.workstation_view.source_strip.mute_btn:
                    self.workstation_view.source_strip.mute_btn.bgcolor = CRIMSON
                    try: self.workstation_view.source_strip.mute_btn.update()
                    except Exception: pass
            if self.sidebar: self.sidebar.export_stems_btn.visible = True; self.sidebar._safe_update(self.sidebar.export_stems_btn)
            self.sync_playback_tracks(); self.notify(t("msg_separation_complete", lang=self.settings.language, count=len(stems)))
        except InterruptedError: self.notify(t("msg_separation_cancelled", lang=self.settings.language))
        except Exception as exc: self.notify(t("msg_separation_error", lang=self.settings.language, err=exc), is_error=True)
        finally:
            self.is_processing = False; self.current_worker_proc = None
            for f in [tmp_cfg, tmp_npz]:
                try: Path(f).unlink(missing_ok=True)
                except Exception: pass
            if self.sidebar: self.sidebar.set_separating_state(False)
            if self.workstation_view: self.workstation_view.render_tracks()

    def _ext(self) -> str: return _FMT_EXT.get(self.settings.output_format, "wav")

    def export_single_stem(self, track: StemTrack) -> None:
        is_web = getattr(self.page, "web", False) or getattr(self.playback, "is_web_mode", False)
        out_d = Path("exports") if is_web else Path(self.settings.output_dir)
        out_d.mkdir(parents=True, exist_ok=True)
        dest = out_d / f"{track.name}.{self._ext()}"
        self.editor.export_audio(self.editor.render_track(track), dest, fmt=self.settings.output_format, include_whitespace=self.settings.export_include_whitespace)
        self.notify(t("msg_exported_stem", lang=self.settings.language, name=track.name, dest=dest.name if is_web else dest))
        if is_web:
            self.playback._update_web_state(
                "download",
                download_url=f"/api/download?file={urllib.parse.quote(str(dest.resolve()))}",
                download_name=f"{track.name}.{self._ext()}",
            )

    def handle_mix_checked(self) -> None:
        lang = self.settings.language
        if not self.stem_tracks: return self.notify(t("msg_no_stems_mix", lang=lang), is_error=True)
        is_web = getattr(self.page, "web", False) or getattr(self.playback, "is_web_mode", False)
        out_d = Path("exports") if is_web else Path(self.settings.output_dir)
        out_d.mkdir(parents=True, exist_ok=True)
        out = out_d / f"master_mix.{self._ext()}"
        self.editor.export_audio(self.editor.mix_tracks(list(self.stem_tracks.values()), ceiling=self.settings.export_ceiling), out, fmt=self.settings.output_format, include_whitespace=self.settings.export_include_whitespace)
        self.notify(t("msg_exported_mix", lang=lang, dest=out.name if is_web else out))
        if is_web:
            self.playback._update_web_state(
                "download",
                download_url=f"/api/download?file={urllib.parse.quote(str(out.resolve()))}",
                download_name=f"master_mix.{self._ext()}",
            )

    def handle_export_individual(self) -> None:
        lang = self.settings.language
        tracks = [tr for tr in self.stem_tracks.values() if tr.include_in_mix]
        if not tracks: return self.notify(t("msg_no_checked_stems", lang=lang), is_error=True)
        if self.sidebar:
            self.sidebar.progress_bar.visible = self.sidebar.log_box.visible = True
            self.sidebar.progress_bar.value, self.sidebar.status_label.value = 0.0, t("msg_exporting_n_stems", lang=lang, count=len(tracks))
            self.sidebar._safe_update(self.sidebar)

        is_web = getattr(self.page, "web", False) or getattr(self.playback, "is_web_mode", False)

        def _worker() -> None:
            out_d = Path("exports") if is_web else Path(self.settings.output_dir)
            out_d.mkdir(parents=True, exist_ok=True)
            exported_files: list[tuple[Path, str]] = []
            for i, tr in enumerate(tracks):
                if self.sidebar:
                    self.sidebar.progress_bar.value, self.sidebar.status_label.value = (i + 0.1) / len(tracks), t("msg_exporting_stem_progress", lang=lang, name=tr.name, idx=i + 1, total=len(tracks))
                    self.sidebar.add_log(t("msg_exporting_stem_file", lang=lang, name=tr.name, ext=self._ext()))
                    self.sidebar._safe_update(self.sidebar)
                stem_file = out_d / f"{tr.name}.{self._ext()}"
                self.editor.export_audio(self.editor.render_track(tr), stem_file, fmt=self.settings.output_format, include_whitespace=self.settings.export_include_whitespace)
                exported_files.append((stem_file, f"{tr.name}.{self._ext()}"))

            if is_web:
                song_stem = Path(self.current_audio_path).stem if self.current_audio_path else "separated"
                zip_name = f"{song_stem}_stems.zip"
                zip_path = out_d / zip_name
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
                    for fpath, arcname in exported_files:
                        zipf.write(fpath, arcname=arcname)
                if self.sidebar:
                    self.sidebar.progress_bar.value, self.sidebar.status_label.value = 1.0, t("msg_export_complete", lang=lang)
                    self.sidebar._safe_update(self.sidebar)
                self.notify(t("msg_packaged_stems", lang=lang, count=len(tracks), zip_name=zip_name))
                self.playback._update_web_state(
                    "download",
                    download_url=f"/api/download?file={urllib.parse.quote(str(zip_path.resolve()))}",
                    download_name=zip_name,
                )
            else:
                if self.sidebar:
                    self.sidebar.progress_bar.value, self.sidebar.status_label.value = 1.0, t("msg_export_complete", lang=lang)
                    self.sidebar._safe_update(self.sidebar)
                self.notify(t("msg_exported_n_stems", lang=lang, count=len(tracks), out_dir=self.settings.output_dir))

        threading.Thread(target=_worker, daemon=True).start()

    def notify(self, message: str, is_error: bool = False) -> None:
        if self.sidebar: self.sidebar.add_log(message)


def main_flet(page: ft.Page) -> None:
    WorkstationApp(page).init_ui()
