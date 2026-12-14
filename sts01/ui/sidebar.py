"""Desktop-first Left Sidebar: Unified Controls, Engine, Hardware, and Export."""

from __future__ import annotations

import os, shutil, subprocess, threading, time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import flet as ft
import numpy as np
import sounddevice as sd
import soundfile as sf

from sts01.audio.playback import list_clean_output_devices
from sts01.config.settings import save_settings
from sts01.core.runtime import detect_available_providers
from sts01.i18n.manager import t
from sts01.ui.theme import BORDER, CRIMSON, GOLD, MUTED, NAVY, ROSE, SLATE, STEM_COLORS, WHITE

if TYPE_CHECKING:
    from sts01.ui.app import WorkstationApp


class CheckBar(ft.Container):
    """Interactive toggle bar for stem selection with accent tinting."""

    def __init__(self, key: str, label: str, color: str, initial_val: bool, on_change: Any) -> None:
        super().__init__(
            height=26, border_radius=4, padding=ft.Padding.symmetric(horizontal=8, vertical=2),
            bgcolor=ft.Colors.with_opacity(0.18, color) if initial_val else NAVY,
            border=ft.Border.all(1, ft.Colors.with_opacity(0.6, color) if initial_val else BORDER),
            on_click=self._toggle,
        )
        self.stem_key, self.stem_color, self.val, self.on_change = key, color, initial_val, on_change
        self.icon = ft.Icon(ft.Icons.CHECK_BOX_ROUNDED if initial_val else ft.Icons.CHECK_BOX_OUTLINE_BLANK_ROUNDED, size=15, color=color if initial_val else MUTED)
        self.label_txt = ft.Text(label, size=11, weight=ft.FontWeight.W_700, color=WHITE if initial_val else MUTED)
        self.content = ft.Row(spacing=8, controls=[self.icon, self.label_txt])

    @property
    def value(self) -> bool: return self.val

    @value.setter
    def value(self, v: bool) -> None:
        self.val = bool(v); self._update_visual()

    def _toggle(self, _: Any = None) -> None:
        if self.disabled: return
        self.val = not self.val; self._update_visual(); self.on_change(self.stem_key, self.val)

    def _update_visual(self) -> None:
        self.icon.icon = ft.Icons.CHECK_BOX_ROUNDED if self.val else ft.Icons.CHECK_BOX_OUTLINE_BLANK_ROUNDED
        self.icon.color = self.stem_color if self.val else MUTED
        self.label_txt.color = WHITE if self.val else MUTED
        self.bgcolor = ft.Colors.with_opacity(0.18, self.stem_color) if self.val else NAVY
        self.border = ft.Border.all(1, ft.Colors.with_opacity(0.6, self.stem_color) if self.val else BORDER)
        try: self.update()
        except Exception: pass


class Sidebar(ft.Container):
    """330px Fixed Left Sidebar with clean typography and comfortable spacing."""

    def __init__(self, app: WorkstationApp) -> None:
        super().__init__(width=330, bgcolor=NAVY, border=ft.Border.only(right=ft.BorderSide(1, BORDER)), padding=ft.Padding.symmetric(horizontal=8, vertical=8))
        self.app, self.settings = app, app.settings
        self.file_picker = ft.FilePicker(on_result=self._on_file_picked)
        self.dir_picker = ft.FilePicker(on_result=self._on_dir_picked)

        lang = self.settings.language
        self.filename_label = ft.Text(t("no_file_selected", lang=lang), size=11, weight=ft.FontWeight.BOLD, color=WHITE, no_wrap=True)
        self.info_duration = ft.Text(t("info_duration_empty", lang=lang), size=10, font_family="monospace", color=GOLD)
        self.info_samplerate = ft.Text(t("info_samplerate_empty", lang=lang), size=10, font_family="monospace", color=MUTED)
        self.info_channels, self.info_format = ft.Text(t("info_channels_empty", lang=lang), size=10, font_family="monospace", color=MUTED), ft.Text(t("info_format_empty", lang=lang), size=10, font_family="monospace", color=MUTED)

        is_web = getattr(self.app.page, "web", False)
        self.input_path_field = ft.TextField(value=self.app.current_audio_path or "", hint_text=t("hint_audio_path", lang=lang), dense=True, text_size=11, content_padding=ft.Padding.symmetric(horizontal=8, vertical=6), expand=True, border_color=BORDER, focused_border_color=GOLD, cursor_color=GOLD, on_submit=self._on_input_path_submit)
        self.browse_audio_btn = ft.IconButton(icon=ft.Icons.FOLDER_OPEN_ROUNDED, icon_size=18, icon_color=GOLD, tooltip=t("tooltip_browse_audio", lang=lang), action=ft.PickFiles(self.file_picker, allowed_extensions=["wav", "flac", "mp3", "ogg", "m4a", "aac"], with_data=True))
        self.link_input_field = ft.TextField(hint_text=t("hint_link_input", lang=lang), dense=True, text_size=11, content_padding=ft.Padding.symmetric(horizontal=8, vertical=6), expand=True, border_color=BORDER, focused_border_color=GOLD, cursor_color=GOLD, on_submit=self._on_link_submit)
        self.link_btn = ft.IconButton(icon=ft.Icons.CLOUD_DOWNLOAD_ROUNDED, icon_size=18, icon_color=GOLD, tooltip=t("tooltip_download_link", lang=lang), on_click=self._on_link_submit)
        exp_res = str(Path(self.settings.output_dir or "export").resolve())
        self.export_path_field = ft.TextField(value=exp_res, hint_text=t("hint_export_path", lang=lang), dense=True, text_size=11, content_padding=ft.Padding.symmetric(horizontal=8, vertical=6), expand=True, border_color=BORDER, focused_border_color=GOLD, cursor_color=GOLD, on_change=self._on_export_path_change, on_submit=self._on_export_path_change)
        self.browse_dir_btn = ft.IconButton(icon=ft.Icons.CREATE_NEW_FOLDER_ROUNDED, icon_size=18, icon_color=GOLD, tooltip=t("tooltip_browse_export", lang=lang), on_click=self._on_browse_dir)

        self.stem_checks: dict[str, CheckBar] = {}
        self.separate_btn_text = ft.Text(t("btn_separate_stems", lang=lang), size=11, weight=ft.FontWeight.W_900, color=WHITE)
        self.separate_btn = ft.FilledButton(content=ft.Row(spacing=4, alignment=ft.MainAxisAlignment.CENTER, controls=[ft.Icon(ft.Icons.BOLT, size=16, color=WHITE), self.separate_btn_text]), bgcolor=ROSE, height=36, expand=True, on_click=lambda _: self.app.start_separation_task())
        self.export_stems_btn = ft.FilledButton(content=ft.Row(spacing=4, alignment=ft.MainAxisAlignment.CENTER, controls=[ft.Icon(ft.Icons.DOWNLOAD_ROUNDED, size=15, color=NAVY), ft.Text(t("btn_export_stems", lang=lang), size=11, weight=ft.FontWeight.BOLD, color=NAVY)]), bgcolor=GOLD, height=32, visible=False, on_click=lambda _: self.app.handle_export_individual())
        self.cancel_btn = ft.OutlinedButton(content=ft.Row(spacing=4, alignment=ft.MainAxisAlignment.CENTER, controls=[ft.Icon(ft.Icons.STOP, size=14, color=CRIMSON), ft.Text(t("btn_cancel", lang=lang), size=12, weight=ft.FontWeight.BOLD, color=CRIMSON)]), height=36, visible=False, on_click=lambda _: self.app.cancel_separation_task())
        self.progress_bar = ft.ProgressBar(value=0.0, height=10, border_radius=5, color=ROSE, bgcolor=BORDER, visible=False)
        self.status_label = ft.Text("", size=10, font_family="monospace", color=MUTED, no_wrap=True)

        self.log_text = ft.Text(spans=[], selectable=True, font_family="monospace", size=10)
        self.log_list = self.log_text.spans
        self.log_scroll = ft.Column(spacing=0, scroll=ft.ScrollMode.AUTO, auto_scroll=True, expand=True, controls=[self.log_text])
        self.log_box = ft.Container(height=85, bgcolor=NAVY, border=ft.Border.all(1, BORDER), border_radius=4, padding=4, content=self.log_scroll, visible=False)

        self.provider_dd, self.cascaded_chk, self.prec_dd = None, None, None
        self.device_dd, self.tone_btn, self.fmt_dd, self.whitespace_chk, self.download_models_btn = None, None, None, None, None

        self.content = self._build_content()
        from sts01.models.downloader import are_models_downloaded
        if not are_models_downloaded():
            self.add_log(t("log_first_time_setup", lang=lang))
            self.status_label.value = t("status_models_needed", lang=lang)
        else:
            self.add_log(t("log_system_ready", lang=lang))
        if app.current_audio_path: self._probe_audio(app.current_audio_path)

    def add_log(self, msg: str) -> None:
        ts_str = time.strftime("%H:%M:%S")
        low = msg.lower()
        col = GOLD if any(k in low for k in ("complete", "ready", "finish", "hoàn tất", "sẵn sàng")) else (CRIMSON if ("error" in low or "lỗi" in low) else WHITE)
        self.log_text.spans.append(ft.TextSpan(f"[{ts_str}] {msg}\n", style=ft.TextStyle(color=col)))
        if len(self.log_text.spans) > 60: self.log_text.spans.pop(0)
        try: self.log_box.update()
        except Exception: pass

    def update_separate_btn_label(self, region: tuple[float, float] | None = None) -> None:
        base = t("btn_separate_stems", lang=self.settings.language)
        if region:
            s_m, s_s = int(region[0] // 60), region[0] % 60
            e_m, e_s = int(region[1] // 60), region[1] % 60
            rng = f"({s_m:02d}:{s_s:04.1f} → {e_m:02d}:{e_s:04.1f})"
            self.separate_btn_text.value = f"{base} {rng}"
        else:
            self.separate_btn_text.value = base
        try: self.separate_btn_text.update()
        except Exception: pass

    def set_separating_state(self, is_separating: bool, msg: str = "") -> None:
        self.separate_btn.disabled = is_separating; self.cancel_btn.visible = is_separating
        for c in [self.input_path_field, self.browse_audio_btn, self.link_btn, self.export_path_field, self.browse_dir_btn, *self.stem_checks.values()]:
            if c: c.disabled = is_separating
        for ctrl in [self.provider_dd, self.cascaded_chk, self.prec_dd, self.device_dd, self.tone_btn, self.fmt_dd, self.download_models_btn]:
            if ctrl is not None: ctrl.disabled = is_separating
        if is_separating:
            self.separate_btn_text.value = t("btn_separating_short", lang=self.settings.language)
            self.progress_bar.visible = self.log_box.visible = True; self.progress_bar.value = 0.0
            if msg: self.status_label.value = msg; self.add_log(msg)
        else:
            self.update_separate_btn_label(self.app.get_selected_region() if hasattr(self.app, "get_selected_region") else None)
        try: self.update()
        except Exception: pass

    def _build_content(self) -> ft.Column:
        return ft.Column(spacing=8, scroll=ft.ScrollMode.HIDDEN, expand=True, controls=[self._build_source_and_separation_section(), self._build_stems_section(), self._build_settings_section()])

    def _card(self, title: str, controls: list[ft.Control]) -> ft.Container:
        return ft.Container(bgcolor=SLATE, border=ft.Border.all(1, BORDER), border_radius=6, padding=8, content=ft.Column(spacing=6, controls=[ft.Text(title, size=11, weight=ft.FontWeight.W_800, color=GOLD), *controls]))

    def _build_source_and_separation_section(self) -> ft.Container:
        lang = self.settings.language
        is_web = getattr(self.app.page, "web", False) or getattr(getattr(self.app, "playback", None), "is_web_mode", False)
        file_info = ft.Container(padding=ft.Padding.symmetric(horizontal=8, vertical=4), content=ft.Column(spacing=2, controls=[self.filename_label, self.info_duration, self.info_samplerate, self.info_channels, self.info_format]))
        ctrls = [ft.Row(spacing=4, controls=[self.input_path_field, self.browse_audio_btn]), ft.Row(spacing=4, controls=[self.link_input_field, self.link_btn]), file_info]
        if not is_web: ctrls.append(ft.Row(spacing=4, controls=[self.export_path_field, self.browse_dir_btn]))
        ctrls.extend([ft.Row(spacing=6, controls=[self.separate_btn, self.cancel_btn]), self.export_stems_btn, self.progress_bar, self.log_box])
        return self._card(t("card_source_separation", lang=lang), ctrls)

    def _build_stems_section(self) -> ft.Container:
        lang = self.settings.language
        stems = [(k, t(f"stem_opt_{k}", lang=lang), STEM_COLORS[k]) for k in ("vocals", "instrumental", "drums", "bass", "guitar", "piano", "other")]
        bars = [CheckBar(key=k, label=lbl, color=col, initial_val=self.app.selected_stems.get(k, True), on_change=lambda k, val: self.app.selected_stems.update({k: val})) for k, lbl, col in stems]
        for (k, _, _), bar in zip(stems, bars): self.stem_checks[k] = bar
        return self._card(t("card_what_to_separate", lang=lang), [ft.Column(spacing=3, controls=bars)])

    def _build_settings_section(self) -> ft.Container:
        lang = self.settings.language
        is_web = getattr(self.app.page, "web", False) or getattr(getattr(self.app, "playback", None), "is_web_mode", False)
        api_opts = [ft.DropdownOption("CUDA", t("opt_cuda", lang=lang)), ft.DropdownOption("DirectML", t("opt_directml", lang=lang)), ft.DropdownOption("CPU", t("opt_cpu_standard", lang=lang))]
        self.provider_dd = ft.Dropdown(label=t("label_hw_api", lang=lang), value=self.settings.execution_provider, dense=True, text_size=11, options=api_opts, on_select=self._on_provider_select, visible=not is_web)
        self.prec_dd = ft.Dropdown(label=t("label_htdemucs_precision", lang=lang), value=self.settings.precision, dense=True, text_size=11, options=[ft.DropdownOption("fp32", t("opt_fp32_standard", lang=lang)), ft.DropdownOption("fp16", t("opt_fp16_half", lang=lang))], on_select=lambda e: setattr(self.settings, "precision", str(getattr(e, "data", None) or getattr(getattr(e, "control", None), "value", None) or "fp32").strip()), visible=not is_web)
        self.cascaded_chk = ft.Checkbox(label=t("label_cascaded_demucs", lang=lang), value=self.app.feed_melband_instrumental, fill_color={ft.ControlState.SELECTED: GOLD, ft.ControlState.DEFAULT: ft.Colors.TRANSPARENT}, check_color=NAVY, scale=0.8, visual_density=ft.VisualDensity.COMPACT, on_change=lambda e: setattr(self.app, "feed_melband_instrumental", e.control.value))
        try:
            if is_web:
                devs = [ft.DropdownOption("web", t("web_audio_browser", lang=lang))]
            else:
                clean_devs = list_clean_output_devices()
                devs = [ft.DropdownOption(str(i), name if len(name) <= 34 else f"{name[:33]}…") for i, name in clean_devs] or [ft.DropdownOption("default", t("default_output", lang=lang))]
        except Exception:
            devs = [ft.DropdownOption("default", t("default_output", lang=lang))]
        cur_dev = getattr(getattr(self.app, "playback", None), "_device", None)
        opt_keys = {d.key for d in devs}
        dev_val = str(cur_dev) if (cur_dev is not None and str(cur_dev) in opt_keys) else devs[0].key
        self.device_dd = ft.Dropdown(label=t("label_output_device", lang=lang), value=dev_val, options=devs, dense=True, text_size=11, on_select=self._on_device_select, visible=not is_web)
        self.tone_btn = ft.OutlinedButton(content=ft.Text(t("btn_test_tone", lang=lang), size=11, color=GOLD), height=30, visible=not is_web, on_click=lambda _: self._play_test_tone())
        fmts = [ft.DropdownOption(k, v) for k, v in [("mp3_320", "MP3 320 kbps"), ("wav_24", "WAV 24-bit PCM"), ("wav_16", "WAV 16-bit PCM"), ("flac", t("opt_flac_lossless", lang=lang)), ("ogg", "OGG Vorbis")]]
        self.fmt_dd = ft.Dropdown(label=t("label_export_format", lang=lang), value=self.settings.output_format or "mp3_320", dense=True, text_size=11, options=fmts, on_select=lambda e: setattr(self.settings, "output_format", str(getattr(e, "data", None) or getattr(getattr(e, "control", None), "value", None) or "mp3_320").strip()))
        self.whitespace_chk = ft.Checkbox(label=t("label_include_whitespace", lang=lang), value=self.settings.export_include_whitespace, fill_color={ft.ControlState.SELECTED: GOLD, ft.ControlState.DEFAULT: ft.Colors.TRANSPARENT}, check_color=NAVY, scale=0.8, visual_density=ft.VisualDensity.COMPACT, on_change=lambda e: setattr(self.settings, "export_include_whitespace", bool(e.control.value)))
        self.download_models_btn = ft.OutlinedButton(content=ft.Text(t("btn_download_models", lang=lang), size=10, color=GOLD), height=26, on_click=lambda _: self._start_download_models())
        ctrls = [self.provider_dd, self.prec_dd, self.cascaded_chk] if not is_web else [self.cascaded_chk]
        if not is_web:
            ctrls.append(ft.Row(spacing=6, controls=[ft.Container(expand=True, content=self.device_dd), self.tone_btn]))
        ctrls.extend([self.fmt_dd, self.whitespace_chk])
        settings_body = ft.Container(
            padding=ft.Padding.only(top=12),
            content=ft.Column(spacing=18, controls=ctrls),
        )
        return self._card(t("card_settings_export", lang=lang), [settings_body])

    def _on_provider_select(self, e: Any) -> None:
        raw = getattr(e, "data", None); val = str(raw if isinstance(raw, str) and raw else getattr(getattr(e, "control", None), "value", None) or "CUDA").strip()
        self.settings.execution_provider = val; (setattr(self.provider_dd, "value", val) if self.provider_dd else None); save_settings(self.settings); self.add_log(t("log_provider_set", lang=self.settings.language, provider=self.settings.execution_provider))

    def _on_device_select(self, e: Any) -> None:
        raw = getattr(e, "data", None)
        val = raw if isinstance(raw, str) and raw else getattr(getattr(e, "control", None), "value", None)
        try:
            dev_idx = None if val in (None, "", "default", "web") else int(val)
        except (TypeError, ValueError):
            dev_idx = None
        try:
            cur_in = sd.default.device[0] if hasattr(sd.default.device, "__getitem__") else None
            sd.default.device = (cur_in, dev_idx)
        except Exception:
            try:
                sd.default.device = (None, dev_idx)
            except Exception:
                pass
        if hasattr(self.app, "playback") and not getattr(self.app.playback, "is_web_mode", False):
            self.app.playback.set_device(dev_idx)

    def _browse_export_dir_native(self) -> None:
        title = t("dialog_select_export_dir", lang=self.settings.language).replace("'", "''")
        file_lbl = t("dialog_select_folder", lang=self.settings.language).replace("'", "''")

        def _worker() -> None:
            cur, pwsh = str(Path(self.settings.output_dir or "export").resolve()), shutil.which("pwsh")
            if pwsh:
                ps, exe = f"Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.FolderBrowserDialog; $f.Description = '{title}'; $f.SelectedPath = '{cur}'; $f.UseDescriptionForTitle = $true; $top = New-Object System.Windows.Forms.Form; $top.TopMost = $true; if ($f.ShowDialog($top) -eq 'OK') {{ Write-Output $f.SelectedPath }}", pwsh
            else:
                ps, exe = f"Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = '{title}'; $d.InitialDirectory = '{cur}'; $d.ValidateNames = $false; $d.CheckFileExists = $false; $d.FileName = '{file_lbl}'; $top = New-Object System.Windows.Forms.Form; $top.TopMost = $true; if ($d.ShowDialog($top) -eq 'OK') {{ $p = [System.IO.Path]::GetDirectoryName($d.FileName); if ([System.IO.Directory]::Exists($p)) {{ Write-Output $p }} }}", "powershell"
            res = subprocess.run([exe, "-NoProfile", "-Command", ps], capture_output=True, text=True)
            out = res.stdout.strip()
            if out and Path(out).is_dir(): self._apply_export_dir(out)
        threading.Thread(target=_worker, daemon=True).start()

    def _on_browse_dir(self, _: Any = None) -> None:
        if os.name == "nt": self._browse_export_dir_native()
        elif hasattr(self.app.page, "run_task"):
            try: self.app.page.run_task(self.dir_picker.get_directory_path)
            except Exception as exc: self.add_log(t("log_dir_picker_err", lang=self.settings.language, err=exc))

    def _apply_audio_path(self, path_str: str) -> None:
        p = path_str.strip(' \t\n\r"\'')
        if not p: return
        self.app.current_audio_path = self.settings.last_input_path = p; save_settings(self.settings)
        self._probe_audio(p); self.app.on_source_audio_loaded(p)

    def _on_file_picked(self, e: ft.FilePickerResultEvent) -> None:
        if not e.files: return
        f = e.files[0]
        self.app.playback.stop()
        if self.app.workstation_view: self.app.workstation_view.set_playing_state(False)
        self.filename_label.value, self.progress_bar.visible, self.progress_bar.value = t("status_loading_file", lang=self.settings.language, name=f.name), True, None
        self._safe_update(self)

        def _worker() -> None:
            try:
                if f.path: p = Path(f.path)
                elif getattr(f, "bytes", None):
                    up = Path("uploads"); up.mkdir(parents=True, exist_ok=True); p = up / f.name; p.write_bytes(f.bytes)
                else: return
                self._apply_audio_path(str(p))
            except Exception as exc: self.add_log(t("log_load_err", lang=self.settings.language, err=exc))
            finally:
                self.progress_bar.visible = False; self._safe_update(self)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_input_path_submit(self, e: Any) -> None:
        val = getattr(getattr(e, "control", None), "value", None)
        p = (val if isinstance(val, str) else str(self.input_path_field.value or "")).strip()
        from sts01.audio.url_loader import is_web_url
        if is_web_url(p):
            self.link_input_field.value = p
            self._on_link_submit()
        else:
            self.app.playback.stop()
            if self.app.workstation_view: self.app.workstation_view.set_playing_state(False)
            threading.Thread(target=lambda: self._apply_audio_path(p), daemon=True).start()

    def _on_link_submit(self, _: Any = None) -> None:
        url = (self.link_input_field.value or "").strip()
        if not url: return
        lang = self.settings.language
        self.app.clear_all_tracks()
        self.filename_label.value, self.info_duration.value = t("status_downloading_link", lang=lang), t("info_duration_empty", lang=lang)
        self.info_samplerate.value = self.info_channels.value = self.info_format.value = "--"
        for c in [self.filename_label, self.info_duration, self.info_samplerate, self.info_channels, self.info_format]: self._safe_update(c)
        self._download_from_url(url)

    def _download_from_url(self, url: str) -> None:
        from sts01.audio.url_loader import start_url_download_task
        self.progress_bar.visible = self.log_box.visible = True
        self.progress_bar.value = None
        self.separate_btn.disabled = self.link_btn.disabled = True
        self._safe_update(self)

        def _prog(f: float, m: str) -> None:
            self.progress_bar.value = f
            if m: self.add_log(m)
            self._safe_update(self)

        def _done(p: Path) -> None:
            self.link_input_field.value, self.input_path_field.value = "", str(p); self._apply_audio_path(str(p))
            self.separate_btn.disabled = self.link_btn.disabled = self.progress_bar.visible = False; self._safe_update(self)

        def _err(exc: Exception) -> None:
            self.add_log(t("log_link_err", lang=self.settings.language, err=exc)); self.separate_btn.disabled = self.link_btn.disabled = self.progress_bar.visible = False; self._safe_update(self)

        start_url_download_task(url, _prog, _done, _err)

    def _safe_update(self, c: Any) -> None:
        try: c.update()
        except Exception: pass

    def _apply_export_dir(self, path_str: str) -> None:
        p = str(Path(path_str.strip(' \t\n\r"\'')).resolve())
        if not p: return
        self.settings.output_dir = p; save_settings(self.settings)
        if self.export_path_field.value != p: self.export_path_field.value = p
        self._safe_update(self.export_path_field); self.add_log(t("log_export_dir_set", lang=self.settings.language, path=p))

    def _on_dir_picked(self, e: ft.FilePickerResultEvent) -> None:
        if e.path: self._apply_export_dir(e.path)

    def _on_export_path_change(self, e: Any) -> None:
        val = getattr(getattr(e, "control", None), "value", None)
        self._apply_export_dir(val if isinstance(val, str) else str(self.export_path_field.value or ""))

    def _play_test_tone(self) -> None:
        dev_idx = getattr(getattr(self.app, "playback", None), "_device", None)

        def _tone() -> None:
            t_arr = np.linspace(0, 0.4, int(44100 * 0.4), endpoint=False)
            sine = (0.2 * np.sin(2 * np.pi * 440 * t_arr)).astype(np.float32)
            try:
                sd.play(np.stack([sine, sine], axis=1), 44100, device=dev_idx)
            except Exception:
                sd.play(np.stack([sine, sine], axis=1), 44100)

        threading.Thread(target=_tone, daemon=True).start()

    def _probe_audio(self, path_str: str) -> None:
        cand = Path(path_str) if Path(path_str).is_file() else Path.cwd() / path_str
        if cand.is_file():
            try:
                lang = self.settings.language
                info = sf.info(str(cand))
                self.filename_label.value, self.app.audio_duration_sec = cand.name, info.duration
                mins, secs = int(info.duration // 60), info.duration % 60
                size_mb = cand.stat().st_size / (1024 * 1024)
                ch_txt = t("ch_stereo", lang=lang) if info.channels == 2 else (t("ch_mono", lang=lang) if info.channels == 1 else t("ch_multi", lang=lang, ch=info.channels))
                self.info_duration.value = t("info_duration", lang=lang, mins=mins, secs=secs, dur=info.duration)
                self.info_samplerate.value = t("info_samplerate", lang=lang, sr=info.samplerate)
                self.info_channels.value = t("info_channels", lang=lang, ch=info.channels, ch_txt=ch_txt)
                self.info_format.value = t("info_format", lang=lang, fmt=info.format, size_mb=size_mb)
                if self.input_path_field.value != str(cand): self.input_path_field.value = str(cand)
                for c in [self.filename_label, self.info_duration, self.info_samplerate, self.info_channels, self.info_format, self.input_path_field]: self._safe_update(c)
            except Exception: pass

    def _open_folder(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        try: os.startfile(str(folder))
        except Exception as exc: self.app.notify(t("log_open_folder_err", lang=self.settings.language, err=exc), is_error=True)

    def _start_download_models(self) -> None:
        from sts01.models.downloader import are_models_downloaded, download_models
        lang = self.settings.language
        if are_models_downloaded():
            self.app.notify(t("log_models_present", lang=lang)); return self.add_log(t("log_models_already_downloaded", lang=lang))
        if self.download_models_btn: self.download_models_btn.disabled = True; self._safe_update(self.download_models_btn)
        self.progress_bar.visible = self.log_box.visible = True; self._safe_update(self)
        def _worker() -> None:
            def _prog(frac: float, msg: str) -> None:
                self.progress_bar.value, self.status_label.value = frac, msg
                if msg: self.add_log(msg); self._safe_update(self)
            try:
                self.add_log(t("log_connecting_hf", lang=lang))
                download_models(progress_cb=_prog); self.add_log(t("log_models_downloaded", lang=lang))
            except Exception as exc: self.add_log(t("log_download_err", lang=lang, err=exc))
            finally:
                if self.download_models_btn: self.download_models_btn.disabled = False
                self._safe_update(self)
        threading.Thread(target=_worker, daemon=True).start()
