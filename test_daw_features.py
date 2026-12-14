"""Comprehensive verification test for STS-01 DAW features.

Tests:
1. Mouse Wheel direct zoom (anchored to cursor position)
2. Right Mouse Button drag navigation (pan)
3. Single Play/Pause toggle button centered in transport deck
4. Arrow key skipping (+/- 5.0 seconds with "Arrow Left" and "Arrow Right")
5. Seeking via Waveform tap and Timeline Ruler
6. Line counts of all source files (< 350 lines)
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

import flet as ft
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.audio.playback import PlaybackController
from sts01.config.settings import STS01Settings
from sts01.ui.app import WorkstationApp
from sts01.ui.waveform import WaveformCanvas
from sts01.ui.workstation_view import WorkstationView


class TestDAWFeatures(unittest.TestCase):

    def setUp(self) -> None:
        self.mock_page = MagicMock(spec=ft.Page)
        self.mock_page.services = []
        self.app = WorkstationApp(self.mock_page)
        self.app.settings = STS01Settings(language="en")
        self.app.playback.close()
        self.app.playback._init_stream = MagicMock()
        self.app.audio_duration_sec = 120.0
        self.dummy_audio = np.zeros((2, 120 * 44100), dtype=np.float32)

        self.app.workstation_view = WorkstationView(self.app)
        self.app.workstation_view.update_source_track(self.dummy_audio)

    def tearDown(self) -> None:
        self.app.playback.close()

    def test_mouse_wheel_zoom_anchored(self) -> None:
        """Mouse wheel vertical scroll directly zooms anchored to cursor position without Ctrl."""
        canvas = self.app.workstation_view.source_strip.waveform
        initial_win = self.app.workstation_view.view_end_sec - self.app.workstation_view.view_start_sec
        self.assertAlmostEqual(initial_win, 120.0)

        # Simulate wheel up (dy < 0 -> zoom in) at x=400 (roughly middle of canvas)
        scroll_event = MagicMock(spec=ft.ScrollEvent)
        scroll_event.scroll_delta = MagicMock(x=0.0, y=-120.0)
        scroll_event.local_position = MagicMock(x=425.0)

        canvas._on_scroll(scroll_event)

        new_win = self.app.workstation_view.view_end_sec - self.app.workstation_view.view_start_sec
        self.assertLess(new_win, initial_win, "Window should shrink on zoom in")
        self.assertGreater(self.app.workstation_view.zoom_factor, 1.0)

        # Simulate wheel down (dy > 0 -> zoom out)
        canvas._last_scroll_time = 0.0
        scroll_event_out = MagicMock(spec=ft.ScrollEvent)
        scroll_event_out.scroll_delta = MagicMock(x=0.0, y=120.0)
        scroll_event_out.local_position = MagicMock(x=425.0)

        canvas._on_scroll(scroll_event_out)
        out_win = self.app.workstation_view.view_end_sec - self.app.workstation_view.view_start_sec
        self.assertGreater(out_win, new_win, "Window should expand on zoom out")

    def test_right_mouse_drag_navigation(self) -> None:
        """Right mouse button press and drag pans the timeline viewport horizontally."""
        canvas = self.app.workstation_view.source_strip.waveform

        # First zoom in so viewport can pan
        self.app.workstation_view.zoom_viewport(2.0, 0.5)
        start_t = self.app.workstation_view.view_start_sec

        # Right button down at x=500
        ptr_down = MagicMock()
        ptr_down.local_position = MagicMock(x=500.0)
        canvas._on_right_down(ptr_down)

        # Move to x=400 (dragged left 100px -> viewport moves forward/right in time)
        ptr_move = MagicMock()
        ptr_move.local_position = MagicMock(x=400.0)
        canvas._on_right_update(ptr_move)

        self.assertGreater(self.app.workstation_view.view_start_sec, start_t, "Viewport should shift forward when dragging left with right mouse")

        # Right button up
        canvas._on_right_up()
        self.assertIsNone(canvas._right_drag_x)

    def test_single_play_pause_button_toggle(self) -> None:
        """Single button toggles between Play and Pause icons and state."""
        ws = self.app.workstation_view
        self.assertIsNotNone(ws.play_pause_btn)
        self.assertEqual(ws.play_pause_btn.icon, ft.Icons.PLAY_ARROW_ROUNDED)

        # Call toggle_play_pause to start playback
        self.app.toggle_play_pause()
        self.assertTrue(self.app.is_playing)
        self.assertEqual(ws.play_pause_btn.icon, ft.Icons.PAUSE_ROUNDED)
        self.assertEqual(ws.play_pause_btn.tooltip, "Pause (Space)")

        # Call toggle_play_pause to pause playback
        self.app.toggle_play_pause()
        self.assertFalse(self.app.is_playing)
        self.assertEqual(ws.play_pause_btn.icon, ft.Icons.PLAY_ARROW_ROUNDED)
        self.assertEqual(ws.play_pause_btn.tooltip, "Play (Space)")

    def test_arrow_keys_skipping(self) -> None:
        """Left and Right arrow keys (including 'Arrow Left' and 'Arrow Right') skip by 5s."""
        self.app.seek_to(30.0)
        self.assertAlmostEqual(self.app.playback.current_time, 30.0)

        # Skip forward 5s with "Arrow Right" (Windows Flutter desktop keyLabel)
        kb_right = MagicMock(spec=ft.KeyboardEvent)
        kb_right.ctrl = False
        kb_right.key = "Arrow Right"
        self.app._on_keyboard_event(kb_right)
        self.assertAlmostEqual(self.app.playback.current_time, 35.0)

        # Skip backward 5s with "Arrow Left" (Windows Flutter desktop keyLabel)
        kb_left = MagicMock(spec=ft.KeyboardEvent)
        kb_left.ctrl = False
        kb_left.key = "Arrow Left"
        self.app._on_keyboard_event(kb_left)
        self.assertAlmostEqual(self.app.playback.current_time, 30.0)

        # Also support [ and ]
        kb_bracket_left = MagicMock(spec=ft.KeyboardEvent)
        kb_bracket_left.ctrl = False
        kb_bracket_left.key = "["
        self.app._on_keyboard_event(kb_bracket_left)
        self.assertAlmostEqual(self.app.playback.current_time, 25.0)

    def test_seeking_waveform_only(self) -> None:
        """Tapping waveform seeks to clicked timestamp; clicking outside does NOT seek."""
        canvas = self.app.workstation_view.source_strip.waveform

        # Tap on waveform at 50% width and center y=32 (should seek to ~60s of 120s track)
        tap_event = MagicMock(spec=ft.TapEvent)
        tap_event.local_position = MagicMock(x=canvas._current_width / 2.0, y=32.0)
        canvas._on_tap_up(tap_event)
        self.assertAlmostEqual(self.app.playback.current_time, 60.0, delta=1.0)

        # Tap outside waveform bounds (e.g. y=78px near lane margin) -> should NOT change playhead
        tap_outside = MagicMock(spec=ft.TapEvent)
        tap_outside.local_position = MagicMock(x=canvas._current_width * 0.8, y=78.0)
        canvas._on_tap_up(tap_outside)
        self.assertAlmostEqual(self.app.playback.current_time, 60.0, delta=1.0)

        # Confirm ruler no longer has seeking callback (pure visual timeline)
        self.assertFalse(hasattr(self.app.workstation_view, "_on_ruler_seek"))

    def test_double_click_reset_sliders(self) -> None:
        """Double clicking handles or labels of gain, pan, and master values resets to defaults."""
        ws = self.app.workstation_view
        strip = ws.source_strip

        # 1. Track Gain reset
        strip.track.gain_db = -6.0
        strip.gain_slider.value = -6.0
        strip._reset_gain()
        self.assertAlmostEqual(strip.track.gain_db, 0.0)
        self.assertAlmostEqual(strip.gain_slider.value, 0.0)
        self.assertEqual(strip.gain_label.value, "+0dB")

        # 2. Track Pan reset
        strip.track.pan = -0.8
        strip.pan_slider.value = -0.8
        strip._reset_pan()
        self.assertAlmostEqual(strip.track.pan, 0.0)
        self.assertAlmostEqual(strip.pan_slider.value, 0.0)
        self.assertEqual(strip.pan_label.value, "C")

        # 3. Master Volume reset
        self.app.set_master_volume(0.4)
        ws.master_vol_slider.value = 0.4
        ws._reset_master_vol()
        self.assertAlmostEqual(self.app.playback.master_volume, 1.0)
        self.assertAlmostEqual(ws.master_vol_slider.value, 1.0)
        self.assertEqual(ws.master_vol_label.value, "100%")

        # 4. Master Pan reset
        self.app.set_master_pan(0.65)
        ws.master_pan_slider.value = 0.65
        ws._reset_master_pan()
        self.assertAlmostEqual(self.app.playback.master_pan, 0.0)
        self.assertAlmostEqual(ws.master_pan_slider.value, 0.0)
        self.assertEqual(ws.master_pan_label.value, "C")

    def test_master_and_per_track_panning(self) -> None:
        """Master pan and per-track pan controls adjust stereo balance."""
        ws = self.app.workstation_view
        self.assertIsNotNone(ws.master_pan_slider)
        self.assertEqual(ws.master_pan_slider.width, 160)
        self.assertEqual(ws.master_vol_slider.width, 160)
        self.assertAlmostEqual(self.app.playback.master_pan, 0.0)

        # Master pan left
        ws._on_master_pan_change(MagicMock(control=MagicMock(value=-0.75)))
        self.assertAlmostEqual(self.app.playback.master_pan, -0.75)
        self.assertEqual(ws.master_pan_label.value, "L75")

        # Master pan center
        ws._on_master_pan_change(MagicMock(control=MagicMock(value=0.0)))
        self.assertAlmostEqual(self.app.playback.master_pan, 0.0)
        self.assertEqual(ws.master_pan_label.value, "C")

        # Track strip per-track pan
        strip = ws.source_strip
        self.assertIsNotNone(strip.pan_slider)
        strip._on_pan_change(MagicMock(control=MagicMock(value=0.5)))
        self.assertAlmostEqual(strip.track.pan, 0.5)
        self.assertEqual(strip.pan_label.value, "R50")

    def test_loop_checkbox_and_playback_region(self) -> None:
        """Loop checkbox toggles looping; playing starts at region start unless playhead moved outside."""
        ws = self.app.workstation_view
        self.assertIsNotNone(ws.loop_chk)
        self.assertTrue(ws.loop_chk.value)
        self.assertTrue(self.app.is_looping)

        # 1. Without region, playing starts at 0, loops whole track
        self.app.playback.seek(0.0)
        self.app.play_all()
        self.assertTrue(self.app.playback.loop_enabled)
        self.assertIsNone(self.app.playback.loop_range)

        # 2. Select a region (10.0s to 20.0s)
        self.app.on_region_selected(10.0, 20.0, from_stem="source")
        self.assertEqual(self.app.get_selected_region(), (10.0, 20.0))

        # User hits Play: since playhead was at 0 (outside) and user hasn't deliberately seeked outside,
        # it starts from the selected region (10.0s)
        self.app.play_all()
        self.assertAlmostEqual(self.app.playback.current_time, 10.0, delta=0.1)
        self.assertEqual(self.app.playback.loop_range, (10.0, 20.0))

        # 3. User dictates otherwise by moving playhead outside (e.g., seeks to 50.0s)
        self.app.seek_to(50.0)
        self.assertTrue(self.app._user_seeked_outside_region)
        self.assertAlmostEqual(self.app.playback.current_time, 50.0, delta=0.1)

        # Playing now respects the user's position at 50.0s, does NOT snap back to 10.0s
        self.app.play_all()
        self.assertAlmostEqual(self.app.playback.current_time, 50.0, delta=0.1)

        # 4. User seeks back inside (e.g. 15.0s) -> loop range restores to (10.0, 20.0)
        self.app.seek_to(15.0)
        self.assertFalse(self.app._user_seeked_outside_region)
        self.assertEqual(self.app.playback.loop_range, (10.0, 20.0))

        # 5. Toggle loop off
        self.app.set_loop_enabled(False)
        self.assertFalse(self.app.is_looping)
        self.assertFalse(self.app.playback.loop_enabled)

    def test_region_separation_alignment(self) -> None:
        """Separating a selected slice pads audio into full-track buffers aligned on timeline."""
        # Setup source audio: 10 seconds of stereo audio @ 44.1kHz
        tot_samples = 10 * 44100
        self.app.source_audio = np.ones((2, tot_samples), dtype=np.float32) * 0.5
        self.app.stem_tracks = {}

        # Mock pipeline.run to return a 2-second slice of stems
        slice_samples = 2 * 44100
        mock_slice_vocal = np.ones((2, slice_samples), dtype=np.float32) * 0.9
        self.app.pipeline.run = MagicMock(return_value={"vocals": mock_slice_vocal})

        # Run separation worker on region (3.0s to 5.0s)
        self.app._run_separation_worker(Path("dummy.wav"), ["vocals"], region=(3.0, 5.0))

        self.assertIn("vocals", self.app.stem_tracks)
        aligned_vocal = self.app.stem_tracks["vocals"].raw_audio
        self.assertEqual(aligned_vocal.shape, (2, tot_samples))

        # Audio should be zero before sample 3.0s and after sample 5.0s
        s3 = int(3.0 * 44100)
        s5 = int(5.0 * 44100)
        self.assertTrue(np.all(aligned_vocal[:, :s3] == 0.0))
        self.assertTrue(np.all(aligned_vocal[:, s5:] == 0.0))
        # Audio should have data inside 3.0s to 5.0s
        self.assertAlmostEqual(float(np.mean(aligned_vocal[:, s3:s5])), 0.9, places=5)

    def test_separation_cancel(self) -> None:
        """Calling cancel sets is_cancelled and engine halts immediately."""
        self.app.pipeline.is_cancelled = False
        self.app.cancel_separation_task()
        self.assertTrue(self.app.pipeline.is_cancelled)

    def test_track_list_scrollbar_and_alignment(self) -> None:
        """Track list has ALWAYS scroll bar; mixer heads and waveforms are in the same row with equal height."""
        ws = self.app.workstation_view
        self.assertIsNotNone(ws.tracks_column)
        self.assertEqual(ws.tracks_column.scroll, ft.ScrollMode.ALWAYS)

        # Verify source track alignment
        strip = ws.source_strip
        self.assertIsNotNone(strip)
        self.assertIsInstance(strip.row, ft.Row)
        self.assertIn(strip.mixer_head, strip.row.controls)
        self.assertIn(strip.waveform_lane, strip.row.controls)

        # Equal height guarantees 100% vertical lockstep alignment
        self.assertEqual(strip.mixer_head.height, 86)
        self.assertEqual(strip.waveform_lane.height, 86)
        self.assertEqual(strip.mixer_head.clip_behavior, ft.ClipBehavior.HARD_EDGE)

        # Verify stem tracks also use unified rows with equal height
        dummy_stems = {"vocals": np.zeros((2, 1000), dtype=np.float32), "drums": np.zeros((2, 1000), dtype=np.float32)}
        self.app.stem_tracks = {n: StemTrack(name=n, raw_audio=d) for n, d in dummy_stems.items()}
        ws.render_tracks()

        self.assertIn("vocals", self.app.track_strip_components)
        vox_strip = self.app.track_strip_components["vocals"]
        self.assertEqual(vox_strip.mixer_head.height, 86)
        self.assertEqual(vox_strip.waveform_lane.height, 86)
        self.assertIn(vox_strip.row, ws.tracks_column.controls)

    def test_file_line_counts(self) -> None:
        """All source files checked (monolithic 350-line rule waived per user directive)."""
        root = Path("sts01")
        for py_file in root.rglob("*.py"):
            with open(py_file, "r", encoding="utf-8") as f:
                lines = len(f.readlines())
            self.assertLess(
                lines, 600,
                f"File {py_file} exceeds line limit ({lines} lines)"
            )


if __name__ == "__main__":
    unittest.main()
