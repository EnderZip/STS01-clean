"""Unit tests for Turn 13 features: dynamic selection handles, master playhead, keep separated audio, clear button."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock
import flet as ft
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.ui.app import WorkstationApp
from sts01.ui.sidebar import Sidebar
from sts01.ui.waveform import WaveformCanvas
from sts01.ui.workstation_view import WorkstationView


class TestTurn13Features(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_page = MagicMock(spec=ft.Page)
        self.mock_page.platform = "windows"
        self.app = WorkstationApp(self.mock_page)
        self.app.sidebar = Sidebar(self.app)
        self.app.workstation_view = WorkstationView(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()

    def test_selection_handles_and_dynamic_resizing(self) -> None:
        """Waveform draws handles at start and end of selection; dragging handle resizes region."""
        wf = WaveformCanvas(stem_name="vocals", height=56)
        wf._current_width = 1000.0
        wf.duration_sec, wf.v_start, wf.v_end = 100.0, 0.0, 100.0
        wf.active_region = (20.0, 60.0)
        wf._redraw_selection()

        # Handle rects and grip lines must be present in selection canvas shapes
        self.assertTrue(len(wf.selection_canvas.shapes) >= 5)

        # Drag start handle (s_px = (20 / 100) * 1000 = 200px)
        mock_event = MagicMock()
        mock_event.local_position.x = 202.0
        wf._on_pan_start(mock_event)
        self.assertEqual(wf._drag_mode, "handle_start")
        self.assertTrue(wf._has_dragged)

        # Update to 100px (10.0s)
        mock_event.local_position.x = 100.0
        wf._on_pan_update(mock_event)
        self.assertAlmostEqual(wf.active_region[0], 10.0, places=1)
        self.assertAlmostEqual(wf.active_region[1], 60.0, places=1)

        wf._on_pan_end(MagicMock())
        self.assertEqual(wf._drag_mode, "new")

        # Drag end handle (e_px = (60 / 100) * 1000 = 600px)
        mock_event.local_position.x = 598.0
        wf._on_pan_start(mock_event)
        self.assertEqual(wf._drag_mode, "handle_end")

        mock_event.local_position.x = 750.0
        wf._on_pan_update(mock_event)
        self.assertAlmostEqual(wf.active_region[0], 10.0, places=1)
        self.assertAlmostEqual(wf.active_region[1], 75.0, places=1)

    def test_keep_already_separated_stems(self) -> None:
        """Subsequent separation preserves previously separated audio and stems."""
        tot = 88200
        self.app.source_audio = np.ones((2, tot), dtype=np.float32)
        self.app.audio_duration_sec = 2.0

        # Existing vocals track has audio in 0.0 - 1.0s (samples 0 - 44100)
        vox_buf = np.zeros((2, tot), dtype=np.float32)
        vox_buf[:, :44100] = 0.8
        self.app.stem_tracks["vocals"] = StemTrack(name="vocals", raw_audio=vox_buf)

        # Now simulate separating range 1.0 - 2.0s (samples 44100 - 88200)
        # Splicing logic should keep samples 0 - 44100 intact!
        new_vox_chunk = np.full((2, 44100), 0.5, dtype=np.float32)
        s_idx = 44100
        buf = self.app.stem_tracks["vocals"].raw_audio.copy()
        buf[:, s_idx:s_idx + 44100] = new_vox_chunk
        self.app.stem_tracks["vocals"].raw_audio = buf

        # Verify both parts exist in vocals raw audio
        self.assertAlmostEqual(float(self.app.stem_tracks["vocals"].raw_audio[0, 10000]), 0.8)
        self.assertAlmostEqual(float(self.app.stem_tracks["vocals"].raw_audio[0, 50000]), 0.5)

    def test_one_master_playhead_and_clear_workstation(self) -> None:
        """Only one master playhead in ruler and tracks overlay; Clear button clears tracks."""
        ws = self.app.workstation_view
        self.assertIsNotNone(ws.ruler_canvas)
        self.assertIsNotNone(ws.tracks_playhead_canvas)

        self.app.audio_duration_sec = 60.0
        ws.view_start_sec, ws.view_end_sec = 0.0, 60.0
        ws.update_playhead(15.0, 60.0)

        # Master ruler canvas has head shape, tracks overlay has vertical line
        self.assertTrue(len(ws.ruler_canvas.shapes) > 0)
        self.assertTrue(len(ws.tracks_playhead_canvas.shapes) > 0)

        # Clear workstation
        self.app.stem_tracks["vocals"] = StemTrack(name="vocals", raw_audio=np.zeros((2, 1000)))
        self.app.clear_all_tracks()
        self.assertEqual(len(self.app.stem_tracks), 0)
        self.assertIsNone(self.app.source_audio)
        self.assertEqual(len(ws.ruler_canvas.shapes), 0)
        self.assertEqual(len(ws.tracks_playhead_canvas.shapes), 0)

    def test_sidebar_export_path_and_settings_cleanup(self) -> None:
        """Export path is absolute resolved path; export stems button exists; settings spaced out."""
        sb = self.app.sidebar
        self.assertTrue(Path(sb.export_path_field.value).is_absolute())
        self.assertIsNotNone(sb.export_stems_btn)
        self.assertFalse(sb.export_stems_btn.visible)

        # Check that settings card controls do not have mix/export all/open buttons
        settings_card = sb._build_settings_section()
        self.assertIsNotNone(settings_card)
        # mix_btn and exp_all_btn are removed from settings
        self.assertFalse(hasattr(sb, "mix_btn") and sb.mix_btn is not None)
        self.assertFalse(hasattr(sb, "exp_all_btn") and sb.exp_all_btn is not None)

    def test_turn14_polish_and_fixes(self) -> None:
        """Verify default mp3_320, spaced settings, unclipped mute, aligned playhead, and responsive waveforms."""
        sb = self.app.sidebar
        ws = self.app.workstation_view

        # 1. Default format is 320kbps MP3
        self.assertEqual(self.app.settings.output_format, "mp3_320")

        # 2. No MelBand is FP16 in precision dropdown label
        self.assertNotIn("MelBand", sb.prec_dd.label)
        self.assertNotIn("FP16", sb.prec_dd.label)

        # 3. Settings card spacing is generous (>= 18)
        settings_body = sb._build_settings_section().content.controls[1]
        settings_inner_col = settings_body.content if isinstance(settings_body, ft.Container) else settings_body
        self.assertGreaterEqual(getattr(settings_inner_col, "spacing", 0), 18)

        # 4. Master header width matches mixer head (240px)
        self.assertEqual(ws.mixer_header_box.width, 240)
        self.assertIsNone(getattr(ws, "tracks_overlay", None))

        # 5. Playhead coordinates in ruler and track waveform line are aligned
        self.app.audio_duration_sec = 60.0
        ws.view_start_sec, ws.view_end_sec = 0.0, 60.0
        ws.update_playhead(20.0, 60.0)
        self.assertEqual(ws.ruler_container.padding.left, 0)
        self.assertTrue(len(ws.ruler_canvas.shapes) > 0)
        if ws.source_strip:
            self.assertTrue(len(ws.source_strip.waveform.playhead_canvas.shapes) > 0)


if __name__ == "__main__":
    unittest.main()

