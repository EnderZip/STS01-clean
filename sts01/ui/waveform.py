"""Hardware-accelerated 3-layer native Waveform Canvas with anchored wheel zoom and right-drag pan."""

from __future__ import annotations

import time
from typing import Any, Callable

import flet as ft
import flet.canvas as cv
import numpy as np

from sts01.audio.editor import RegionEdit
from sts01.ui.theme import BORDER, CRIMSON, GOLD, NAVY, WHITE


class WaveformCanvas(ft.Container):
    """3-layer Skia waveform with anchored wheel zoom, right-drag pan, and region select."""

    def __init__(
        self, stem_name: str, color: str = "#7195CD", height: int = 56,
        on_region_selected: Callable[[str, float, float], None] | None = None,
        on_seek: Callable[[float], None] | None = None,
        on_zoom_anchor: Callable[[float, float], None] | None = None,
        on_pan_viewport: Callable[[float], None] | None = None,
        on_double_click: Callable[[], None] | None = None,
        on_clear_selection: Callable[[], None] | None = None,
        is_ctrl_pressed: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(height=height, expand=True, bgcolor=NAVY, padding=0, clip_behavior=ft.ClipBehavior.HARD_EDGE, on_size_change=self._on_size_change)
        self.stem_name, self.wave_color, self.wf_height = stem_name, color, height
        self.on_region_selected, self.on_seek = on_region_selected, on_seek
        self.on_zoom_anchor, self.on_pan_viewport = on_zoom_anchor, on_pan_viewport
        self.on_double_click, self.on_clear_selection = on_double_click, on_clear_selection
        self.is_ctrl_pressed = is_ctrl_pressed

        self.duration_sec, self.v_start, self.v_end = 0.0, 0.0, 0.0
        self.raw_mono: np.ndarray | None = None
        self.peaks: list[float] = []
        self.active_region: tuple[float, float] | None = None
        self.playhead_sec: float | None = None
        self.region_edits: list[RegionEdit] = []

        self._current_width, self._has_dragged, self._drag_mode = 850.0, False, "new"
        self._drag_start_x: float | None = None
        self._pan_origin_x: float | None = None
        self._accumulated_dx: float = 0.0
        self._last_scroll_time: float = 0.0
        self._last_pan_time: float = 0.0

        # 3-Layer Skia Canvas Stack
        self.wave_canvas = cv.Canvas(height=height, expand=True)
        self.selection_canvas = cv.Canvas(height=height, expand=True)
        self.playhead_canvas = cv.Canvas(height=height, expand=True)

        self.stack = ft.Stack(
            controls=[self.wave_canvas, self.selection_canvas, self.playhead_canvas],
            height=height, expand=True,
        )

        self.gesture = ft.GestureDetector(
            content=self.stack,
            drag_interval=25,
            hover_interval=25,
            on_tap_up=self._on_tap_up,
            on_pan_start=self._on_pan_start,
            on_pan_update=self._on_pan_update,
            on_pan_end=self._on_pan_end,
            on_right_pan_start=self._on_right_pan_start,
            on_right_pan_update=self._on_right_pan_update,
            on_right_pan_end=self._on_right_pan_end,
            on_scroll=self._on_scroll,
            on_double_tap=self._on_double_tap,
        )

        self.content = self.gesture
        self._render_empty()

    def _on_size_change(self, e: ft.LayoutSizeChangeEvent) -> None:
        if e.width and e.width > 60 and abs(self._current_width - float(e.width)) > 5.0:
            self._current_width = float(e.width)
            self._redraw_waves()
            self._redraw_selection()
            self.set_playhead(self.playhead_sec)

    def set_viewport(self, v_start: float, v_end: float) -> None:
        if self.duration_sec <= 0: return
        new_start = max(0.0, v_start)
        new_end = min(self.duration_sec, max(new_start + 0.1, v_end))
        is_zero_zoom = (new_end - new_start) >= (self.duration_sec - 0.001)
        was_zero_zoom = (self.v_end - self.v_start) >= (self.duration_sec - 0.001)
        if is_zero_zoom and was_zero_zoom and self.peaks and len(self.peaks) > 0:
            if self.active_region or self.region_edits or self.selection_canvas.shapes: self._redraw_selection()
            if self.playhead_sec is not None or self.playhead_canvas.shapes: self.set_playhead(self.playhead_sec)
            return
        if abs(self.v_start - new_start) < 0.001 and abs(self.v_end - new_end) < 0.001: return
        self.v_start, self.v_end = new_start, new_end
        self._recompute_peaks_viewport()
        self._redraw_waves()
        if self.active_region or self.region_edits or self.selection_canvas.shapes:
            self._redraw_selection()
        if self.playhead_sec is not None or self.playhead_canvas.shapes:
            self.set_playhead(self.playhead_sec)

    def set_audio(self, audio_data: np.ndarray, sample_rate: int = 44100) -> None:
        if audio_data.ndim == 2:
            self.raw_mono = np.max(np.abs(audio_data), axis=0)
        else:
            self.raw_mono = np.abs(audio_data)

        tot_samples = len(self.raw_mono)
        self.duration_sec = tot_samples / sample_rate
        self.v_start = 0.0
        self.v_end = self.duration_sec
        if tot_samples == 0:
            self._render_empty()
            return
        self._recompute_peaks_viewport()
        self._redraw_waves()

    def _recompute_peaks_viewport(self) -> None:
        if self.raw_mono is None or len(self.raw_mono) == 0 or self.duration_sec <= 0:
            return
        tot = len(self.raw_mono)
        s_idx = int(max(0.0, self.v_start / self.duration_sec) * tot)
        e_idx = int(min(1.0, self.v_end / self.duration_sec) * tot)
        if e_idx <= s_idx:
            e_idx = min(tot, s_idx + 240)

        view = self.raw_mono[s_idx:e_idx]
        L = len(view)
        n_bars = 240
        if L >= n_bars:
            trunc = L - (L % n_bars)
            peaks = np.max(view[:trunc].reshape(n_bars, -1), axis=1)
            # Scaled to fixed 1.0 full-scale ceiling (0 dBFS) instead of dynamic loudest spike
            peaks = np.clip(peaks / 1.0, 0.01, 1.0)
            self.peaks = peaks.tolist()
        else:
            self.peaks = [0.01] * n_bars

    def _redraw_waves(self) -> None:
        mid_y = self.wf_height / 2.0
        shapes: list[cv.Shape] = [
            cv.Line(x1=0, y1=mid_y, x2=self._current_width, y2=mid_y, paint=ft.Paint(color=BORDER, stroke_width=1))
        ]
        if self.peaks:
            bar_spacing = max(2.5, self._current_width / len(self.peaks))
            stroke_w = max(1.2, bar_spacing - 1.5)
            pts: list[tuple[float, float]] = []
            for i, peak in enumerate(self.peaks):
                bx = i * bar_spacing + 1.5
                bar_h = peak * (mid_y - 3.0)
                pts.append((bx, mid_y - bar_h))
                pts.append((bx, mid_y + bar_h))
            shapes.append(
                cv.Points(
                    points=pts,
                    point_mode=cv.PointMode.LINES,
                    paint=ft.Paint(
                        color=ft.Colors.with_opacity(0.65, self.wave_color),
                        stroke_width=stroke_w,
                        stroke_cap=ft.StrokeCap.ROUND,
                    ),
                )
            )

        self.wave_canvas.shapes = shapes
        try: self.wave_canvas.update()
        except Exception: pass

    def _redraw_selection(self) -> None:
        shapes: list[cv.Shape] = []
        v_len = max(0.01, self.v_end - self.v_start)

        if self.duration_sec > 0 and self.region_edits:
            for edit in self.region_edits:
                if edit.end_sec < self.v_start or edit.start_sec > self.v_end: continue
                s_c = max(self.v_start, min(self.v_end, edit.start_sec))
                e_c = max(self.v_start, min(self.v_end, edit.end_sec))
                rx = ((s_c - self.v_start) / v_len) * self._current_width
                rw = max(2.0, ((e_c - s_c) / v_len) * self._current_width)
                col = CRIMSON if edit.action == "silence" else GOLD
                shapes.append(cv.Rect(x=rx, y=0, width=rw, height=self.wf_height, paint=ft.Paint(color=ft.Colors.with_opacity(0.30, col), style=ft.PaintingStyle.FILL)))

        if self.active_region and self.duration_sec > 0:
            s_sec, en_sec = self.active_region
            if not (en_sec < self.v_start or s_sec > self.v_end):
                s_c = max(self.v_start, min(self.v_end, s_sec))
                e_c = max(self.v_start, min(self.v_end, en_sec))
                rx = ((s_c - self.v_start) / v_len) * self._current_width
                rw = max(3.0, ((e_c - s_c) / v_len) * self._current_width)
                shapes.append(cv.Rect(x=rx, y=0, width=rw, height=self.wf_height, paint=ft.Paint(color=ft.Colors.with_opacity(0.35, GOLD), style=ft.PaintingStyle.FILL)))
                if s_sec >= self.v_start:
                    shapes.extend([cv.Line(x1=rx, y1=0, x2=rx, y2=self.wf_height, paint=ft.Paint(color=GOLD, stroke_width=2.5)), cv.Rect(x=rx - 4, y=4, width=6, height=self.wf_height - 8, border_radius=3, paint=ft.Paint(color=GOLD, style=ft.PaintingStyle.FILL)), cv.Line(x1=rx - 1, y1=self.wf_height / 2 - 5, x2=rx - 1, y2=self.wf_height / 2 + 5, paint=ft.Paint(color=NAVY, stroke_width=1.5))])
                if en_sec <= self.v_end:
                    shapes.extend([cv.Line(x1=rx + rw, y1=0, x2=rx + rw, y2=self.wf_height, paint=ft.Paint(color=GOLD, stroke_width=2.5)), cv.Rect(x=rx + rw - 2, y=4, width=6, height=self.wf_height - 8, border_radius=3, paint=ft.Paint(color=GOLD, style=ft.PaintingStyle.FILL)), cv.Line(x1=rx + rw + 1, y1=self.wf_height / 2 - 5, x2=rx + rw + 1, y2=self.wf_height / 2 + 5, paint=ft.Paint(color=NAVY, stroke_width=1.5))])

        if not shapes and not self.selection_canvas.shapes: return
        self.selection_canvas.shapes = shapes
        try: self.selection_canvas.update()
        except Exception: pass

    def set_playhead(self, sec: float | None) -> None:
        self.playhead_sec = sec
        v_len = max(0.01, self.v_end - self.v_start)
        if sec is None or self.duration_sec <= 0 or sec < self.v_start or sec > self.v_end:
            if not self.playhead_canvas.shapes: return
            self.playhead_canvas.shapes = []
        else:
            px = ((sec - self.v_start) / v_len) * self._current_width
            self.playhead_canvas.shapes = [cv.Line(x1=px, y1=0, x2=px, y2=self.wf_height, paint=ft.Paint(color=CRIMSON, stroke_width=2.5)), cv.Line(x1=px, y1=0, x2=px, y2=self.wf_height, paint=ft.Paint(color=WHITE, stroke_width=1.0))]
        try: self.playhead_canvas.update()
        except Exception: pass

    def set_region_edits(self, edits: list[RegionEdit]) -> None:
        self.region_edits = list(edits); self._redraw_selection()

    def clear_region(self) -> None:
        self.active_region, self._drag_start_x = None, None; self._redraw_selection()

    def _render_empty(self) -> None:
        mid_y = self.wf_height / 2.0
        self.wave_canvas.shapes = [cv.Line(x1=0, y1=mid_y, x2=3000, y2=mid_y, paint=ft.Paint(color=BORDER, stroke_width=1))]
        self.selection_canvas.shapes, self.playhead_canvas.shapes = [], []

    # ------ Gestures & Controls ------

    def _get_x(self, e: Any) -> float:
        if hasattr(e, "local_position") and e.local_position is not None:
            return float(getattr(e.local_position, "x", 0.0) or 0.0)
        return float(getattr(e, "local_x", 0.0) or self._current_width / 2.0)

    def _on_pan_start(self, e: ft.DragStartEvent) -> None:
        self._drag_start_x = self._get_x(e); self._has_dragged = False; self._drag_mode = "new"
        if self.active_region and self.duration_sec > 0:
            v_len = max(0.01, self.v_end - self.v_start)
            s_px = ((self.active_region[0] - self.v_start) / v_len) * self._current_width
            e_px = ((self.active_region[1] - self.v_start) / v_len) * self._current_width
            if abs(self._drag_start_x - s_px) <= 14.0: self._drag_mode, self._has_dragged = "handle_start", True
            elif abs(self._drag_start_x - e_px) <= 14.0: self._drag_mode, self._has_dragged = "handle_end", True

    def _on_pan_update(self, e: ft.DragUpdateEvent) -> None:
        if self._drag_start_x is None or self.duration_sec <= 0: return
        cur_x = self._get_x(e); v_len = max(0.01, self.v_end - self.v_start)
        cur_t = max(0.0, min(self.duration_sec, self.v_start + (cur_x / max(1.0, self._current_width)) * v_len))
        if self._drag_mode == "handle_start" and self.active_region:
            self.active_region = (min(cur_t, self.active_region[1] - 0.05), self.active_region[1])
            self._redraw_selection()
        elif self._drag_mode == "handle_end" and self.active_region:
            self.active_region = (self.active_region[0], max(cur_t, self.active_region[0] + 0.05))
            self._redraw_selection()
        else:
            if not self._has_dragged and abs(cur_x - self._drag_start_x) >= 4.0: self._has_dragged = True
            if self._has_dragged:
                x1, x2 = max(0.0, min(self._drag_start_x, cur_x)), min(self._current_width, max(self._drag_start_x, cur_x))
                self.active_region = (self.v_start + (x1 / self._current_width) * v_len, self.v_start + (x2 / self._current_width) * v_len)
                self._redraw_selection()

    def _on_tap_up(self, e: ft.TapEvent) -> None:
        if self._has_dragged or self.duration_sec <= 0:
            return
        pos_x, mid_y = self._get_x(e), self.wf_height / 2.0
        try: pos_y = float(e.local_position.y)
        except Exception: pos_y = mid_y
        idx = int((pos_x / max(1.0, self._current_width)) * len(self.peaks)) if self.peaks else 0
        peak = self.peaks[idx] if (self.peaks and 0 <= idx < len(self.peaks)) else 0.0
        is_on_wave = bool(self.peaks) and (0.0 <= pos_x <= max(1.0, self._current_width)) and (abs(pos_y - mid_y) <= max(14.0, peak * (mid_y - 3.0) + 4.0))
        if is_on_wave and self.on_seek:
            seek_time = self.v_start + (pos_x / max(1.0, self._current_width)) * (self.v_end - self.v_start)
            self.on_seek(max(0.0, min(self.duration_sec, seek_time)))
        self._drag_start_x = None

    def _on_pan_end(self, _: ft.DragEndEvent) -> None:
        if self._has_dragged and self.active_region and self.on_region_selected:
            self.on_region_selected(self.stem_name, self.active_region[0], self.active_region[1])
        self._drag_start_x, self._has_dragged, self._drag_mode = None, False, "new"

    def _on_scroll(self, e: ft.ScrollEvent) -> None:
        if not hasattr(e, "scroll_delta") or e.scroll_delta is None:
            return
        dx = getattr(e.scroll_delta, "x", 0.0) or 0.0
        dy = getattr(e.scroll_delta, "y", 0.0) or 0.0
        now = time.time()
        if now - self._last_scroll_time < 0.03:
            return
        self._last_scroll_time = now

        if abs(dy) > 0.05:
            pos_x = self._get_x(e)
            anchor = max(0.0, min(1.0, pos_x / max(1.0, self._current_width)))
            mult = 1.25 if dy < 0 else 0.8
            if self.on_zoom_anchor:
                self.on_zoom_anchor(mult, anchor)
        elif abs(dx) > 0.05:
            if self.duration_sec > 0 and (self.v_end - self.v_start) >= (self.duration_sec - 0.001): return
            shift = (dx / max(1.0, self._current_width)) * (self.v_end - self.v_start)
            if self.on_pan_viewport: self.on_pan_viewport(shift)

    def _on_right_pan_start(self, e: Any) -> None:
        if self.duration_sec > 0 and (self.v_end - self.v_start) >= (self.duration_sec - 0.001): return
        self._pan_origin_x, self._accumulated_dx, self._last_pan_time = self._get_x(e), 0.0, time.time()

    def _on_right_pan_update(self, e: Any) -> None:
        if self.duration_sec > 0 and (self.v_end - self.v_start) >= (self.duration_sec - 0.001): return
        cur_x = self._get_x(e)
        if self._pan_origin_x is None:
            self._pan_origin_x, self._accumulated_dx, self._last_pan_time = cur_x, 0.0, time.time(); return
        dx = cur_x - self._pan_origin_x
        self._pan_origin_x = cur_x
        self._accumulated_dx += dx

        now = time.time()
        # Smooth dispatch: every 25ms (~40 FPS) or on movements >= 3px
        if abs(self._accumulated_dx) >= 3.0 or (now - self._last_pan_time) >= 0.025:
            v_len = self.v_end - self.v_start
            shift = -(self._accumulated_dx / max(1.0, self._current_width)) * v_len
            self._accumulated_dx = 0.0
            self._last_pan_time = now
            if self.on_pan_viewport:
                self.on_pan_viewport(shift)

    def _on_right_pan_end(self, _: Any = None) -> None:
        if abs(getattr(self, "_accumulated_dx", 0.0)) > 0.01:
            shift = -(self._accumulated_dx / max(1.0, self._current_width)) * (self.v_end - self.v_start)
            self._accumulated_dx = 0.0
            if self.on_pan_viewport: self.on_pan_viewport(shift)
        self._pan_origin_x = None
        if self.on_pan_viewport: self.on_pan_viewport(0.0)

    @property
    def _right_drag_x(self) -> float | None: return self._pan_origin_x

    _on_right_down, _on_right_update, _on_right_up = _on_right_pan_start, _on_right_pan_update, _on_right_pan_end

    def _on_double_tap(self, _: ft.TapEvent) -> None:
        if self.on_double_click: self.on_double_click()
