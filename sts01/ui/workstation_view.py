"""Desktop-first DAW Workstation: Linked Mixer Column, Viewport Waveforms, and Bottom Transport."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import flet as ft
import flet.canvas as cv
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.i18n.manager import t
from sts01.ui.theme import BORDER, CRIMSON, GOLD, MUTED, MUTED_DARK, NAVY, ROSE, SLATE, WHITE
from sts01.ui.track_strip import TrackStrip

if TYPE_CHECKING:
    from sts01.ui.app import WorkstationApp


class WorkstationView(ft.Container):
    """Main DAW Canvas: Fixed Mixer Column, Viewport Timeline, and Bottom Transport Deck."""

    def __init__(self, app: WorkstationApp) -> None:
        super().__init__(bgcolor=NAVY, padding=8, expand=True)
        self.app = app
        self.source_strip: TrackStrip | None = None
        self.track_order: list[str] = ["source", "instrumental", "vocals", "drums", "bass", "guitar", "piano", "other"]
        self.view_start_sec: float = 0.0
        self.view_end_sec: float = 0.0
        self.zoom_factor: float = 1.0
        self._last_ruler_time: float = 0.0

        # Zoom Indicator
        self.zoom_indicator = ft.Text("1.0x", size=11, font_family="monospace", weight=ft.FontWeight.BOLD, color=GOLD)

        # Timeline Ruler (visual display of time intervals & master playhead head)
        self.ruler_row = ft.Row(alignment=ft.MainAxisAlignment.SPACE_BETWEEN, expand=True)
        self.ruler_canvas = cv.Canvas(height=26, expand=True)
        self.ruler_gesture = ft.GestureDetector(
            content=ft.Stack(controls=[self.ruler_row, self.ruler_canvas], expand=True),
            mouse_cursor=ft.MouseCursor.CLICK,
            on_tap_up=self._on_ruler_scrub,
            on_pan_start=self._on_ruler_scrub,
            on_pan_update=self._on_ruler_scrub,
        )
        self.ruler_container = ft.Container(
            height=26, expand=True, bgcolor=NAVY,
            border=ft.Border.all(1, BORDER), border_radius=4,
            padding=ft.Padding.symmetric(horizontal=0, vertical=3),
            content=self.ruler_gesture,
        )

        self.mixer_header_box = ft.Container(
            width=240, height=26, bgcolor=NAVY,
            border=ft.Border.all(1, BORDER), border_radius=4,
            padding=ft.Padding.symmetric(horizontal=8, vertical=4),
            content=ft.Text(t("header_tracks", lang=self.app.settings.language), size=10, weight=ft.FontWeight.BOLD, color=GOLD),
        )

        self.header_row = ft.Row(spacing=6, controls=[self.mixer_header_box, self.ruler_container])

        # Scrollable Track List
        self.tracks_column = ft.ReorderableListView(
            spacing=6, scroll=ft.ScrollMode.ALWAYS, expand=True,
            show_default_drag_handles=False, on_reorder=self._on_track_reorder,
        )
        self.mixer_column = self.tracks_column
        self.timeline_column = self.tracks_column
        self.tracks_playhead_canvas = cv.Canvas()

        # Bottom Transport Deck UI controls
        self.time_clock = ft.Text("00:00.0 / --:--", size=13, font_family="monospace", weight=ft.FontWeight.BOLD, color=GOLD)
        self.play_pause_btn, self.rtz_btn = None, None
        self.master_vol_label, self.master_vol_slider = None, None
        self.master_pan_label, self.master_pan_slider = None, None

        self.content = ft.Column(
            spacing=6, expand=True,
            controls=[self.header_row, self.tracks_column, self._build_bottom_transport_deck()],
        )
        self._init_empty_state()

    def _on_ruler_scrub(self, e: Any) -> None:
        if self.app.audio_duration_sec <= 0: return
        pos_x = float(getattr(getattr(e, "local_position", None), "x", None) or getattr(e, "local_x", 0.0) or 0.0)
        v_len = max(0.01, self.view_end_sec - self.view_start_sec)
        cur_w = float(getattr(self.source_strip.waveform, "_current_width", 850.0)) if self.source_strip else 850.0
        self.app.seek_to(max(0.0, min(self.app.audio_duration_sec, self.view_start_sec + (pos_x / max(1.0, cur_w)) * v_len)))

    _on_ruler_click = _on_ruler_scrub

    def _build_bottom_transport_deck(self) -> ft.Container:
        lang = self.app.settings.language
        zoom_out_btn = ft.IconButton(icon=ft.Icons.ZOOM_OUT, icon_size=16, icon_color=GOLD, tooltip=t("tooltip_zoom_out", lang=lang), width=28, height=26, on_click=lambda _: self.zoom_viewport(1.0 / 1.25, 0.5))
        zoom_reset_btn = ft.OutlinedButton(content=self.zoom_indicator, height=26, style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=6)), tooltip=t("tooltip_reset_zoom", lang=lang), on_click=lambda _: self.reset_zoom())
        zoom_in_btn = ft.IconButton(icon=ft.Icons.ZOOM_IN, icon_size=16, icon_color=GOLD, tooltip=t("tooltip_zoom_in", lang=lang), width=28, height=26, on_click=lambda _: self.zoom_viewport(1.25, 0.5))
        clear_btn = ft.OutlinedButton(content=ft.Row(spacing=4, controls=[ft.Icon(ft.Icons.DELETE_SWEEP_ROUNDED, size=14, color=CRIMSON), ft.Text(t("btn_clear", lang=lang), size=10, weight=ft.FontWeight.BOLD, color=WHITE)]), height=26, tooltip=t("tooltip_clear_workstation", lang=lang), on_click=lambda _: self.app.clear_all_tracks())
        zoom_deck = ft.Row(spacing=2, alignment=ft.MainAxisAlignment.START, controls=[zoom_out_btn, zoom_reset_btn, zoom_in_btn, clear_btn])

        from sts01.ui.theme import ROSE
        btn_style = ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=6), animation_duration=80, overlay_color={"hovered": BORDER, "pressed": SLATE})
        play_style = ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=6), padding=0, animation_duration=80, overlay_color={"hovered": ft.Colors.with_opacity(0.85, ROSE), "pressed": ft.Colors.with_opacity(0.7, ROSE)})
        self.play_pause_btn = ft.IconButton(
            icon=ft.Icons.PLAY_ARROW_ROUNDED, icon_size=24, icon_color=WHITE, bgcolor=ROSE,
            width=44, height=36, alignment=ft.Alignment(0, 0), style=play_style,
            tooltip=t("tooltip_play_pause", lang=lang), on_click=lambda _: self.app.toggle_play_pause(),
        )
        self.rtz_btn = ft.IconButton(icon=ft.Icons.SKIP_PREVIOUS_ROUNDED, icon_size=18, icon_color=WHITE, bgcolor=BORDER, width=34, height=34, style=btn_style, tooltip=t("tooltip_rtz", lang=lang), on_click=lambda _: self.app.return_to_zero())
        skip_back_btn = ft.IconButton(icon=ft.Icons.FAST_REWIND_ROUNDED, icon_size=18, icon_color=WHITE, bgcolor=BORDER, width=34, height=34, style=btn_style, tooltip=t("tooltip_skip_back", lang=lang), on_click=lambda _: self.app.skip_seconds(-5.0))
        skip_fwd_btn = ft.IconButton(icon=ft.Icons.FAST_FORWARD_ROUNDED, icon_size=18, icon_color=WHITE, bgcolor=BORDER, width=34, height=34, style=btn_style, tooltip=t("tooltip_skip_fwd", lang=lang), on_click=lambda _: self.app.skip_seconds(5.0))

        self.master_vol_label = ft.Text("100%", size=9, font_family="monospace", color=MUTED, width=28, text_align=ft.TextAlign.RIGHT, tooltip=t("tooltip_reset_vol_100", lang=lang))
        self.master_pan_label = ft.Text("C", size=9, font_family="monospace", color=MUTED, width=28, text_align=ft.TextAlign.RIGHT, tooltip=t("tooltip_reset_pan", lang=lang))
        self.master_vol_slider = ft.Slider(min=0.0, max=1.0, divisions=20, value=1.0, width=160, height=18, active_color=GOLD, thumb_color=GOLD, on_change=self._on_master_vol_change)
        self.master_pan_slider = ft.Slider(min=-1.0, max=1.0, divisions=40, value=0.0, width=160, height=18, active_color=GOLD, thumb_color=GOLD, on_change=self._on_master_pan_change)

        vol_row = ft.Row(spacing=3, alignment=ft.MainAxisAlignment.END, controls=[ft.Text("Vol:", size=9, weight=ft.FontWeight.BOLD, color=MUTED), ft.GestureDetector(content=self.master_vol_slider, on_double_tap=self._reset_master_vol), ft.GestureDetector(content=self.master_vol_label, on_double_tap=self._reset_master_vol)])
        pan_row = ft.Row(spacing=3, alignment=ft.MainAxisAlignment.END, controls=[ft.Text("Pan:", size=9, weight=ft.FontWeight.BOLD, color=MUTED), ft.GestureDetector(content=self.master_pan_slider, on_double_tap=self._reset_master_pan), ft.GestureDetector(content=self.master_pan_label, on_double_tap=self._reset_master_pan)])
        master_box = ft.Column(spacing=1, alignment=ft.MainAxisAlignment.CENTER, controls=[vol_row, pan_row])

        transport_array = ft.Row(spacing=4, alignment=ft.MainAxisAlignment.CENTER, controls=[self.rtz_btn, skip_back_btn, self.play_pause_btn, skip_fwd_btn])
        self.loop_chk = ft.Checkbox(label=t("label_loop", lang=lang), value=True, fill_color=GOLD, check_color=NAVY, label_style=ft.TextStyle(size=11, weight=ft.FontWeight.BOLD, color=WHITE), tooltip=t("tooltip_loop", lang=lang), on_change=lambda e: self.app.set_loop_enabled(bool(e.control.value)))

        center_deck = ft.Row(
            spacing=16, alignment=ft.MainAxisAlignment.CENTER,
            controls=[transport_array, self.time_clock, self.loop_chk],
        )

        return ft.Container(
            bgcolor=SLATE, border=ft.Border.all(1, BORDER), border_radius=6,
            padding=ft.Padding.symmetric(horizontal=14, vertical=6),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Container(content=zoom_deck, expand=1, alignment=ft.Alignment(-1, 0)),
                    ft.Container(content=center_deck, expand=2, alignment=ft.Alignment(0, 0)),
                    ft.Container(content=master_box, expand=1, alignment=ft.Alignment(1, 0)),
                ],
            ),
        )

    def _on_master_vol_change(self, e: Any) -> None:
        self.app.set_master_volume(float(e.control.value))
        if self.master_vol_label:
            self.master_vol_label.value = f"{int(float(e.control.value) * 100)}%"
            try: self.master_vol_label.update()
            except Exception: pass

    def _reset_master_vol(self, _: Any = None) -> None:
        if self.master_vol_slider:
            self.master_vol_slider.value = 1.0
            try: self.master_vol_slider.update()
            except Exception: pass
        self.app.set_master_volume(1.0)
        if self.master_vol_label:
            self.master_vol_label.value = "100%"
            try: self.master_vol_label.update()
            except Exception: pass

    def _on_master_pan_change(self, e: Any) -> None:
        val = float(e.control.value)
        self.app.set_master_pan(val)
        if self.master_pan_label:
            self.master_pan_label.value = "C" if abs(val) < 0.05 else ("L" if val < 0 else "R") + str(int(abs(val) * 100))
            try: self.master_pan_label.update()
            except Exception: pass

    def _reset_master_pan(self, _: Any = None) -> None:
        if self.master_pan_slider:
            self.master_pan_slider.value = 0.0
            try: self.master_pan_slider.update()
            except Exception: pass
        self.app.set_master_pan(0.0)
        if self.master_pan_label:
            self.master_pan_label.value = "C"
            try: self.master_pan_label.update()
            except Exception: pass

    def set_playing_state(self, is_playing: bool) -> None:
        if self.play_pause_btn:
            lang = self.app.settings.language
            self.play_pause_btn.icon = ft.Icons.PAUSE_ROUNDED if is_playing else ft.Icons.PLAY_ARROW_ROUNDED
            self.play_pause_btn.tooltip = t("tooltip_pause", lang=lang) if is_playing else t("tooltip_play", lang=lang)
            try: self.play_pause_btn.update()
            except Exception: pass

    def zoom_viewport(self, mult: float, anchor_ratio: float = 0.5) -> None:
        tot = self.app.audio_duration_sec
        if tot <= 0: return
        cur_win = self.view_end_sec - self.view_start_sec
        if cur_win <= 0: cur_win = tot
        new_win = max(0.4, min(tot, cur_win / mult))
        if new_win >= tot:
            self.view_start_sec, self.view_end_sec, self.zoom_factor = 0.0, tot, 1.0
        else:
            anchor_t = self.view_start_sec + anchor_ratio * cur_win
            new_start = max(0.0, anchor_t - anchor_ratio * new_win)
            new_end = min(tot, new_start + new_win)
            if new_end >= tot: new_start = max(0.0, tot - new_win)
            self.view_start_sec, self.view_end_sec = new_start, new_end
            self.zoom_factor = round(tot / new_win, 1)
        self.apply_viewport()

    def pan_viewport(self, shift_sec: float) -> None:
        tot = self.app.audio_duration_sec
        if tot <= 0: return
        cur_win = self.view_end_sec - self.view_start_sec
        if cur_win >= tot - 0.001: return
        new_start = max(0.0, min(tot - cur_win, self.view_start_sec + shift_sec))
        if abs(new_start - self.view_start_sec) < 0.0001 and abs(shift_sec) > 0.0001: return
        self.view_start_sec, self.view_end_sec = new_start, new_start + cur_win

        now = time.time()
        if shift_sec == 0.0 or (now - self._last_ruler_time) >= 0.1:
            self._last_ruler_time = now
            self._update_ruler_markers()

        if self.source_strip: self.source_strip.waveform.set_viewport(self.view_start_sec, self.view_end_sec)
        for strip in self.app.track_strip_components.values(): strip.waveform.set_viewport(self.view_start_sec, self.view_end_sec)
        if getattr(self.app, "playback", None) and self.app.playback.current_time is not None: self.update_playhead(self.app.playback.current_time, self.app.playback.total_duration)

    def reset_zoom(self) -> None:
        self.view_start_sec, self.view_end_sec, self.zoom_factor = 0.0, max(0.0, self.app.audio_duration_sec), 1.0
        self.apply_viewport()

    def apply_viewport(self) -> None:
        self.zoom_indicator.value = f"{self.zoom_factor:.1f}x"
        self._update_ruler_markers()
        reg = self.app.get_selected_region() if hasattr(self.app, "get_selected_region") else None
        if self.source_strip:
            self.source_strip.waveform.set_viewport(self.view_start_sec, self.view_end_sec)
            if reg:
                self.source_strip.waveform.active_region = reg
                self.source_strip.waveform._redraw_selection()
        for strip in self.app.track_strip_components.values():
            strip.waveform.set_viewport(self.view_start_sec, self.view_end_sec)
            if reg:
                strip.waveform.active_region = reg
                strip.waveform._redraw_selection()
        if getattr(self.app, "playback", None) and self.app.playback.current_time is not None:
            self.update_playhead(self.app.playback.current_time, self.app.playback.total_duration)
        try: self.zoom_indicator.update()
        except Exception: pass

    def update_playhead(self, current_sec: float, total_sec: float) -> None:
        cur_m, cur_s, tot_m, tot_s = int(current_sec // 60), current_sec % 60, int(total_sec // 60), total_sec % 60
        self.time_clock.value = f"{cur_m:02d}:{cur_s:04.1f} / {tot_m:02d}:{tot_s:04.1f}"
        try: self.time_clock.update()
        except Exception: pass
        v_len = max(0.01, self.view_end_sec - self.view_start_sec)
        cur_w = float(getattr(self.source_strip.waveform, "_current_width", 850.0)) if self.source_strip else 850.0
        if current_sec < self.view_start_sec or current_sec > self.view_end_sec or total_sec <= 0:
            self.ruler_canvas.shapes = []
            self.tracks_playhead_canvas.shapes = []
            if self.source_strip: self.source_strip.waveform.set_playhead(None)
            for strip in self.app.track_strip_components.values(): strip.waveform.set_playhead(None)
        else:
            px = ((current_sec - self.view_start_sec) / v_len) * cur_w
            self.ruler_canvas.shapes = [
                cv.Path([cv.Path.MoveTo(px - 6, 0), cv.Path.LineTo(px + 6, 0), cv.Path.LineTo(px + 6, 12), cv.Path.LineTo(px, 22), cv.Path.LineTo(px - 6, 12), cv.Path.Close()], paint=ft.Paint(color=CRIMSON, style=ft.PaintingStyle.FILL)),
                cv.Line(x1=px, y1=0, x2=px, y2=26, paint=ft.Paint(color=WHITE, stroke_width=1.5)),
            ]
            self.tracks_playhead_canvas.shapes = [cv.Line(x1=px, y1=0, x2=px, y2=26, paint=ft.Paint(color=CRIMSON))]
            if self.source_strip: self.source_strip.waveform.set_playhead(current_sec)
            for strip in self.app.track_strip_components.values(): strip.waveform.set_playhead(current_sec)
        try: self.ruler_canvas.update()
        except Exception: pass

    def update_source_track(self, raw_audio: np.ndarray) -> None:
        self.ruler_canvas.shapes = []
        track = StemTrack(name="source", raw_audio=raw_audio)
        self.source_strip = TrackStrip(app=self.app, stem_name="source", track=track, on_region_action=self.app.apply_region_action, on_refresh_waveform=self.app.refresh_track_waveform, on_seek=self.app.seek_to, on_move_track=self.move_track, on_reorder_track=self.reorder_tracks, is_source_track=True)
        self.view_start_sec, self.view_end_sec, self.zoom_factor = 0.0, self.app.audio_duration_sec, 1.0
        self.render_tracks(); self.app.sync_playback_tracks(); self.apply_viewport()

    def move_track(self, stem_name: str, direction: int) -> None:
        avail = [n for n in self.track_order if (n == "source" and self.source_strip) or n in self.app.stem_tracks]
        if stem_name not in avail: return
        idx = avail.index(stem_name); new_idx = idx + direction
        if 0 <= new_idx < len(avail):
            avail[idx], avail[new_idx] = avail[new_idx], avail[idx]
            self.track_order = avail; self.render_tracks()

    def reorder_tracks(self, src_stem: str, target_stem: str) -> None:
        avail = [n for n in self.track_order if (n == "source" and self.source_strip) or n in self.app.stem_tracks]
        if src_stem not in avail or target_stem not in avail or src_stem == target_stem: return
        src_i, tgt_i = avail.index(src_stem), avail.index(target_stem)
        avail.pop(src_i); avail.insert(tgt_i, src_stem)
        self.track_order = avail; self.render_tracks()

    def _on_track_reorder(self, e: ft.OnReorderEvent) -> None:
        if e.old_index is None or e.new_index is None: return
        avail = [n for n in self.track_order if (n == "source" and self.source_strip) or n in self.app.stem_tracks]
        if 0 <= e.old_index < len(avail):
            target_idx = e.new_index - 1 if e.new_index > e.old_index else e.new_index
            target_idx = max(0, min(len(avail) - 1, target_idx))
            item = avail.pop(e.old_index)
            avail.insert(target_idx, item)
            self.track_order = avail; self.render_tracks()

    def _update_ruler_markers(self) -> None:
        v_len = self.view_end_sec - self.view_start_sec
        if v_len <= 0: return
        interval = 0.5 if v_len <= 5.0 else (1.0 if v_len <= 12.0 else (2.0 if v_len <= 25.0 else (5.0 if v_len <= 60.0 else (10.0 if v_len <= 120.0 else 30.0))))
        n_marks = max(4, int(v_len // interval))
        labels = [f"{int(s//60):02d}:{s%60:04.1f}" for s in (min(self.view_end_sec, self.view_start_sec + i * interval) for i in range(n_marks + 1))]
        if len(self.ruler_row.controls) == len(labels):
            for ctrl, lbl in zip(self.ruler_row.controls, labels):
                if isinstance(ctrl, ft.Text): ctrl.value = lbl
        else: self.ruler_row.controls = [ft.Text(lbl, size=10, font_family="monospace", color=MUTED) for lbl in labels]
        try: self.ruler_row.update()
        except Exception: pass

    def _init_empty_state(self) -> None:
        lang = self.app.settings.language
        self.tracks_column.controls = [
            ft.Container(
                key="empty",
                bgcolor=SLATE, border=ft.Border.all(1, BORDER), border_radius=4, padding=36, alignment=ft.Alignment(0, 0),
                content=ft.Column(horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=6, controls=[
                    ft.Icon(ft.Icons.AUDIO_FILE, size=36, color=MUTED_DARK),
                    ft.Text(t("empty_no_audio_title", lang=lang), color=WHITE, size=13, weight=ft.FontWeight.BOLD),
                    ft.Text(t("empty_no_audio_hint", lang=lang), color=MUTED, size=11),
                ]),
            )
        ]

    def render_tracks(self) -> None:
        self.tracks_column.controls.clear()
        avail = [n for n in self.track_order if (n == "source" and self.source_strip) or n in self.app.stem_tracks]
        for k in self.app.stem_tracks:
            if k not in avail: avail.append(k); self.track_order.append(k)

        if not avail:
            self._init_empty_state()
            try: self.tracks_column.update()
            except Exception: pass
            return

        for name in avail:
            if name == "source" and self.source_strip:
                self.tracks_column.controls.append(self.source_strip.row)
            elif name in self.app.stem_tracks:
                track = self.app.stem_tracks[name]
                if name in self.app.track_strip_components:
                    strip = self.app.track_strip_components[name]
                    strip.track = track
                    if track.raw_audio is not None and track.raw_audio.shape[1] > 0:
                        strip.waveform.set_audio(track.raw_audio)
                        strip.waveform.set_region_edits(track.region_edits)
                else:
                    strip = TrackStrip(
                        app=self.app, stem_name=name, track=track,
                        on_region_action=self.app.apply_region_action,
                        on_refresh_waveform=self.app.refresh_track_waveform,
                        on_seek=self.app.seek_to,
                        on_export_stem=self.app.export_single_stem,
                        on_move_track=self.move_track,
                        on_reorder_track=self.reorder_tracks,
                        is_source_track=False,
                    )
                    self.app.track_strip_components[name] = strip
                self.tracks_column.controls.append(strip.row)

        if not self.app.stem_tracks and self.source_strip:
            self.tracks_column.controls.append(
                ft.Container(
                    key="no_stems",
                    bgcolor=SLATE,
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.35, GOLD)),
                    border_radius=6,
                    padding=16,
                    alignment=ft.Alignment(0, 0),
                    content=ft.Row(
                        alignment=ft.MainAxisAlignment.CENTER,
                        spacing=8,
                        controls=[
                            ft.Icon(ft.Icons.CALL_SPLIT, size=18, color=ROSE),
                            ft.Text(
                                t("empty_no_stems", lang=self.app.settings.language),
                                size=13,
                                weight=ft.FontWeight.BOLD,
                                color=WHITE,
                            ),
                        ],
                    ),
                )
            )
        self.apply_viewport()
        try: self.tracks_column.update()
        except Exception: pass
