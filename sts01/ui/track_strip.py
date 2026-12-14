"""Horizontal DAW Track Strip component: Left Mixer Head + Right Waveform Timeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import flet as ft

from sts01.audio.editor import StemTrack
from sts01.i18n.manager import t
from sts01.ui.theme import BORDER, CRIMSON, GOLD, MUTED, MUTED_DARK, NAVY, SLATE, STEM_COLORS, WHITE
from sts01.ui.waveform import WaveformCanvas

if TYPE_CHECKING:
    from sts01.ui.app import WorkstationApp


class TrackStrip:
    """Manages linked Left Mixer Head and Right Waveform Lane for one audio stem."""

    def __init__(
        self,
        app: WorkstationApp,
        stem_name: str,
        track: StemTrack,
        on_region_action: Callable[[str, str], None],
        on_refresh_waveform: Callable[[str], None],
        on_seek: Callable[[float], None] | None = None,
        on_export_stem: Callable[[StemTrack], None] | None = None,
        on_move_track: Callable[[str, int], None] | None = None,
        on_reorder_track: Callable[[str, str], None] | None = None,
        is_source_track: bool = False,
    ) -> None:
        self.app, self.stem_name, self.track = app, stem_name, track
        self.on_region_action, self.on_refresh_waveform = on_region_action, on_refresh_waveform
        self.on_seek, self.on_export_stem = on_seek, on_export_stem
        self.on_move_track, self.on_reorder_track, self.is_source = on_move_track, on_reorder_track, is_source_track

        # Muted stem accent color
        self.stem_color = GOLD if is_source_track else STEM_COLORS.get(stem_name, GOLD)

        # Waveform canvas handle with 3-layer architecture & anchored viewport
        self.waveform = WaveformCanvas(
            stem_name=stem_name,
            color=self.stem_color,
            height=84,
            on_region_selected=self._on_region_selected,
            on_seek=on_seek,
            on_zoom_anchor=self.app.zoom_timeline_anchor,
            on_pan_viewport=self.app.pan_timeline_viewport,
            on_double_click=self.app.select_all_timeline,
            on_clear_selection=self.app.clear_all_regions,
            is_ctrl_pressed=lambda: getattr(self.app, "is_ctrl_down", False),
        )

        # Dynamic label handles
        lang = self.app.settings.language
        self.gain_label = ft.Text(f"{track.gain_db:+.0f}dB", size=9, font_family="monospace", color=MUTED, width=34, text_align=ft.TextAlign.RIGHT, tooltip=t("tooltip_reset_gain_0db", lang=lang))
        self.pan_label = ft.Text("C", size=9, font_family="monospace", color=MUTED, width=34, text_align=ft.TextAlign.RIGHT, tooltip=t("tooltip_reset_pan", lang=lang))
        self.gain_slider: ft.Slider | None = None
        self.pan_slider: ft.Slider | None = None
        self.solo_btn: ft.Button | None = None
        self.mute_btn: ft.Button | None = None

        self.drag_target: ft.DragTarget | None = None
        self.mixer_head = self._build_mixer_head()
        self.waveform_lane = self._build_timeline_lane()
        self.row = ft.Row(
            key=self.stem_name,
            spacing=6,
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[self.mixer_head, self.waveform_lane],
        )

        if track.raw_audio is not None and track.raw_audio.shape[1] > 0:
            self.waveform.set_audio(track.raw_audio)
            self.waveform.set_region_edits(track.region_edits)

    def _build_mixer_head(self) -> ft.Container:
        lang = self.app.settings.language
        include_chk = ft.Checkbox(
            value=self.track.include_in_mix,
            tooltip=t("tooltip_include_in_mix", lang=lang),
            visible=not self.is_source,
            scale=0.75,
            visual_density=ft.VisualDensity.COMPACT,
            on_change=self._on_include_change,
        )

        strip_key = "strip_name_source" if self.is_source else f"strip_name_{self.stem_name}"
        display_name = t(strip_key, lang=lang)
        if display_name == strip_key:
            display_name = self.stem_name.upper()
        name_text = ft.Text(display_name, size=9, weight=ft.FontWeight.W_900, color=self.stem_color, no_wrap=True)

        btn_style = ft.ButtonStyle(padding=0, visual_density=ft.VisualDensity.COMPACT)
        self.solo_text = ft.Text("S", size=9, weight=ft.FontWeight.BOLD, color=NAVY if self.track.solo else WHITE)
        self.solo_btn = ft.Button(
            content=self.solo_text,
            bgcolor=GOLD if self.track.solo else BORDER, width=20, height=18, style=btn_style, tooltip=t("tooltip_solo_track", lang=lang), on_click=self._handle_solo,
        )
        self.mute_text = ft.Text("M", size=9, weight=ft.FontWeight.BOLD, color=WHITE)
        self.mute_btn = ft.Button(
            content=self.mute_text,
            bgcolor=CRIMSON if self.track.mute else BORDER, width=20, height=18, style=btn_style, tooltip=t("tooltip_mute_track", lang=lang), on_click=self._handle_mute,
        )

        reorder_btn_style = ft.ButtonStyle(padding=0, visual_density=ft.VisualDensity.COMPACT)
        self.up_btn = ft.IconButton(
            icon=ft.Icons.KEYBOARD_ARROW_UP_ROUNDED, icon_size=16, icon_color=GOLD,
            tooltip=t("tooltip_move_up", lang=lang), width=22, height=22, style=reorder_btn_style,
            on_click=lambda _: self.on_move_track(self.stem_name, -1) if self.on_move_track else None,
        )
        self.down_btn = ft.IconButton(
            icon=ft.Icons.KEYBOARD_ARROW_DOWN_ROUNDED, icon_size=16, icon_color=GOLD,
            tooltip=t("tooltip_move_down", lang=lang), width=22, height=22, style=reorder_btn_style,
            on_click=lambda _: self.on_move_track(self.stem_name, 1) if self.on_move_track else None,
        )

        drag_feedback = ft.Container(
            bgcolor=SLATE, border=ft.Border.all(1, GOLD), border_radius=4, padding=ft.Padding.symmetric(horizontal=8, vertical=4),
            content=ft.Row(spacing=6, controls=[ft.Icon(ft.Icons.DRAG_INDICATOR, size=16, color=GOLD), ft.Text(t("drag_move_prefix", lang=lang, name=display_name), size=11, weight=ft.FontWeight.BOLD, color=WHITE)]),
        )
        self.drag_grip = ft.Draggable(
            group="tracks", data=self.stem_name,
            content=ft.Container(content=ft.Icon(ft.Icons.DRAG_INDICATOR, size=15, color=MUTED), tooltip=t("tooltip_drag_reorder", lang=lang), padding=ft.Padding.symmetric(horizontal=1)),
            content_feedback=drag_feedback,
        )
        self.reorder_handle = ft.ReorderableDragHandle(content=self.drag_grip, mouse_cursor=ft.MouseCursor.GRAB)

        top_controls: list[ft.Control] = [
            ft.Row(spacing=2, vertical_alignment=ft.CrossAxisAlignment.CENTER, controls=[self.reorder_handle, include_chk, name_text] if not self.is_source else [self.reorder_handle, name_text]),
            ft.Row(spacing=2, vertical_alignment=ft.CrossAxisAlignment.CENTER, controls=[self.up_btn, self.down_btn, self.solo_btn, self.mute_btn]),
        ]

        top_row = ft.Row(
            spacing=2, height=20, vertical_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN, controls=top_controls,
        )

        self.gain_slider = ft.Slider(
            min=-24.0, max=6.0, divisions=60, value=self.track.gain_db,
            expand=True, active_color=GOLD, thumb_color=GOLD, height=16,
            on_change=self._on_gain_change,
        )
        gain_row = ft.Row(
            spacing=2, height=18, vertical_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.START,
            controls=[
                ft.Text("Vol:", size=9, weight=ft.FontWeight.BOLD, color=MUTED, width=22),
                ft.GestureDetector(content=self.gain_slider, expand=True, on_double_tap=self._reset_gain),
                ft.GestureDetector(content=self.gain_label, on_double_tap=self._reset_gain),
            ],
        )

        self.pan_slider = ft.Slider(
            min=-1.0, max=1.0, divisions=40, value=self.track.pan,
            expand=True, active_color=GOLD, thumb_color=GOLD, height=16,
            on_change=self._on_pan_change,
        )
        pan_row = ft.Row(
            spacing=2, height=18, vertical_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.START,
            controls=[
                ft.Text("Pan:", size=9, weight=ft.FontWeight.BOLD, color=MUTED, width=22),
                ft.GestureDetector(content=self.pan_slider, expand=True, on_double_tap=self._reset_pan),
                ft.GestureDetector(content=self.pan_label, on_double_tap=self._reset_pan),
            ],
        )

        def _on_drop(e: Any) -> None:
            if not self.on_reorder_track: return
            src = None
            if hasattr(e, "src") and e.src and hasattr(e.src, "data"):
                src = str(e.src.data)
            elif hasattr(e, "data") and isinstance(e.data, str) and not e.data.startswith("{"):
                src = e.data
            elif hasattr(e, "data") and isinstance(e.data, str) and e.data.startswith("{"):
                try:
                    import json
                    d = json.loads(e.data)
                    sid = d.get("src_id")
                    if sid and hasattr(e, "page") and e.page:
                        c = e.page.get_control(sid)
                        src = getattr(c, "data", None)
                except Exception: pass
            if not src and hasattr(e, "src_id") and e.src_id and hasattr(e, "page") and e.page:
                c = e.page.get_control(e.src_id)
                src = getattr(c, "data", None)
            if src: self.on_reorder_track(str(src), self.stem_name)

        self.drag_target = ft.DragTarget(
            group="tracks",
            content=ft.Column(spacing=2, alignment=ft.MainAxisAlignment.CENTER, controls=[top_row, gain_row, pan_row]),
            on_accept=_on_drop,
        )

        return ft.Container(
            width=240,
            height=86,
            bgcolor=SLATE,
            border_radius=4,
            padding=ft.Padding.symmetric(horizontal=6, vertical=5),
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
            border=ft.Border.only(
                left=ft.BorderSide(3, self.stem_color),
                top=ft.BorderSide(1, BORDER),
                right=ft.BorderSide(1, BORDER),
                bottom=ft.BorderSide(1, BORDER),
            ),
            content=self.drag_target,
        )

    def _build_timeline_lane(self) -> ft.Container:
        return ft.Container(
            height=86,
            expand=True,
            bgcolor=NAVY,
            border=ft.Border.all(1, BORDER),
            border_radius=4,
            padding=0,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
            content=self.waveform,
        )

    def _handle_solo(self, _: Any) -> None:
        self.track.solo = not self.track.solo
        if self.solo_btn:
            self.solo_btn.bgcolor = GOLD if self.track.solo else BORDER
            if hasattr(self, "solo_text"):
                self.solo_text.color = NAVY if self.track.solo else WHITE
            try: self.solo_btn.update()
            except Exception: pass
        self.app.sync_playback_tracks()

    def _handle_mute(self, _: Any) -> None:
        self.track.mute = not self.track.mute
        if self.mute_btn:
            self.mute_btn.bgcolor = CRIMSON if self.track.mute else BORDER
            try:
                self.mute_btn.update()
            except Exception:
                pass
        self.app.sync_playback_tracks()

    def _on_include_change(self, e: Any) -> None:
        self.track.include_in_mix = bool(e.control.value)
        self.app.sync_playback_tracks()

    def _on_gain_change(self, e: Any) -> None:
        val = float(e.control.value)
        self.track.gain_db = val
        self.gain_label.value = f"{val:+.0f}dB"
        try:
            self.gain_label.update()
        except Exception:
            pass
        self.app.sync_playback_tracks()

    def _on_pan_change(self, e: Any) -> None:
        val = float(e.control.value)
        self.track.pan = val
        if abs(val) < 0.05:
            self.pan_label.value = "C"
        else:
            side = "L" if val < 0 else "R"
            self.pan_label.value = f"{side}{int(abs(val) * 100)}"
        try:
            self.pan_label.update()
        except Exception:
            pass
        self.app.sync_playback_tracks()

    def _reset_gain(self, _: Any = None) -> None:
        self.track.gain_db = 0.0
        if self.gain_slider:
            self.gain_slider.value = 0.0
            try: self.gain_slider.update()
            except Exception: pass
        self.gain_label.value = "+0dB"
        try: self.gain_label.update()
        except Exception: pass
        self.app.sync_playback_tracks()

    def _reset_pan(self, _: Any = None) -> None:
        self.track.pan = 0.0
        if self.pan_slider:
            self.pan_slider.value = 0.0
            try: self.pan_slider.update()
            except Exception: pass
        self.pan_label.value = "C"
        try: self.pan_label.update()
        except Exception: pass
        self.app.sync_playback_tracks()

    def _on_region_selected(self, stem: str, s: float, en: float) -> None:
        self.app.on_region_selected(s, en, from_stem=stem)
