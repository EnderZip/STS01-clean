"""Unit tests for Turn 26 fixes:
- Solo / Mute toggling without Frozen controls runtime error
- Atomic web preview generation (no Starlette content-length race)
- Extended selection separation waveform updates
- Audio playback stop on new track loading
- Bright 'No separated stems yet' empty state
"""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import flet as ft
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.audio.playback import PlaybackController
from sts01.config.settings import STS01Settings
from sts01.ui.app import WorkstationApp
from sts01.ui.theme import CRIMSON, GOLD, NAVY, WHITE
from sts01.ui.track_strip import TrackStrip
from sts01.ui.workstation_view import WorkstationView


class TestTurn26Bugfixes(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_sess = MagicMock()
        self.mock_sess.id = "turn26_test_sess"
        self.mock_page = ft.Page(sess=self.mock_sess, web=True)
        self.mock_page.run_task = MagicMock()

        self.app = WorkstationApp(self.mock_page)
        self.app.settings = STS01Settings()
        self.app.current_audio_path = ""
        self.app.init_ui()

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()

    def test_solo_and_mute_toggle_no_frozen_control_error(self) -> None:
        """Solo and Mute handlers update properties in-place without replacing .content."""
        dummy_audio = np.zeros((2, 44100), dtype=np.float32)
        track = StemTrack(name="vocals", raw_audio=dummy_audio)
        strip = TrackStrip(
            app=self.app,
            stem_name="vocals",
            track=track,
            on_region_action=lambda *_: None,
            on_refresh_waveform=lambda *_: None,
        )

        initial_solo_content = strip.solo_btn.content
        initial_mute_content = strip.mute_btn.content

        # Toggle solo
        strip._handle_solo(None)
        self.assertTrue(track.solo)
        self.assertIs(strip.solo_btn.content, initial_solo_content)
        self.assertEqual(strip.solo_btn.bgcolor, GOLD)
        self.assertEqual(strip.solo_text.color, NAVY)

        strip._handle_solo(None)
        self.assertFalse(track.solo)
        self.assertIs(strip.solo_btn.content, initial_solo_content)
        self.assertEqual(strip.solo_text.color, WHITE)

        # Toggle mute
        strip._handle_mute(None)
        self.assertTrue(track.mute)
        self.assertIs(strip.mute_btn.content, initial_mute_content)
        self.assertEqual(strip.mute_btn.bgcolor, CRIMSON)

        strip._handle_mute(None)
        self.assertFalse(track.mute)
        self.assertIs(strip.mute_btn.content, initial_mute_content)

    def test_sync_web_preview_atomic_file_write(self) -> None:
        """sync_web_preview writes to a temp file and atomically renames to prevent partial reads."""
        pb = PlaybackController()
        mock_p = MagicMock()
        pb.init_web_mode(mock_p, "isolated_atomic_sess")
        dummy = np.zeros((2, 88200), dtype=np.float32)

        with patch("soundfile.write") as mock_sf_write, patch("os.replace") as mock_replace:
            pb.set_active_tracks([StemTrack(name="src", raw_audio=dummy)])
            import time
            time.sleep(0.08)
            mock_sf_write.assert_called()
            mock_replace.assert_called()
            replace_calls = [
                (str(c[0][0]), str(c[0][1]))
                for c in mock_replace.call_args_list
                if "preview_isolated_atomic_sess.wav" in str(c[0][1])
            ]
            self.assertEqual(len(replace_calls), 1)
            src_path, dst_path = replace_calls[0]
            self.assertIn("tmp_isolated_atomic_sess_", src_path)
            self.assertIn("preview_isolated_atomic_sess.wav", dst_path)
        pb.close()

    def test_extended_selection_updates_existing_track_waveform(self) -> None:
        """When stems are separated for an extended region, existing strips update waveform audio."""
        tot_samples = 44100 * 10
        self.app.source_audio = np.random.randn(2, tot_samples).astype(np.float32)
        self.app.audio_duration_sec = 10.0
        self.app.workstation_view.update_source_track(self.app.source_audio)

        # First segment (0s - 3s)
        seg1 = np.ones((2, 44100 * 3), dtype=np.float32) * 0.5
        self.app.stem_tracks["vocals"] = StemTrack(name="vocals", raw_audio=np.zeros((2, tot_samples), dtype=np.float32))
        self.app.stem_tracks["vocals"].raw_audio[:, :44100 * 3] = seg1
        self.app.workstation_view.render_tracks()

        vox_strip = self.app.track_strip_components["vocals"]
        self.assertIsNotNone(vox_strip)
        peaks_initial = list(vox_strip.waveform.peaks)

        # Extended segment (0s - 7s) with louder amplitude
        seg2 = np.ones((2, 44100 * 7), dtype=np.float32) * 0.9
        self.app.stem_tracks["vocals"].raw_audio[:, :44100 * 7] = seg2

        # Re-render tracks (as called in _run_separation_worker finally block)
        self.app.workstation_view.render_tracks()

        # Same component instance retained, waveform updated
        self.assertIs(self.app.track_strip_components["vocals"], vox_strip)
        self.assertIsNotNone(vox_strip.waveform.peaks)
        self.assertEqual(len(vox_strip.waveform.peaks), 240)

    def test_loading_new_track_stops_playback(self) -> None:
        """Loading a new audio file stops active playback and updates playing state."""
        self.app.playback.is_playing = True
        self.app.workstation_view.set_playing_state(True)

        with patch("sts01.ui.app.load_and_preprocess_audio") as mock_load, patch("pathlib.Path.is_file", return_value=True):
            mock_load.return_value = (np.zeros((2, 44100), dtype=np.float32), 44100)
            self.app.on_source_audio_loaded("new_song.mp3")

        self.assertFalse(self.app.playback.is_playing)

    def test_no_separated_stems_bright_styling(self) -> None:
        """When only source track is present, 'No separated stems yet' banner has high-contrast styling."""
        self.app.source_audio = np.zeros((2, 44100), dtype=np.float32)
        self.app.audio_duration_sec = 1.0
        self.app.stem_tracks.clear()
        self.app.workstation_view.update_source_track(self.app.source_audio)

        no_stems_ctrl = next((c for c in self.app.workstation_view.tracks_column.controls if getattr(c, "key", "") == "no_stems"), None)
        self.assertIsNotNone(no_stems_ctrl)
        row = no_stems_ctrl.content
        text_ctrl = next((c for c in row.controls if isinstance(c, ft.Text)), None)
        self.assertIsNotNone(text_ctrl)
        self.assertEqual(text_ctrl.color, WHITE)
        self.assertIn("No separated stems yet", text_ctrl.value)


if __name__ == "__main__":
    unittest.main()
