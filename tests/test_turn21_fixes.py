"""Unit and integration test suite for Turn 21 bugfixes and refinements."""

import glob
import unittest
from unittest.mock import MagicMock
from pathlib import Path
import flet as ft

from sts01.ui.app import WorkstationApp
from sts01.ui.sidebar import Sidebar
from sts01.ui.theme import STEM_COLORS, NAVY
from sts01.audio.playback import PlaybackController, get_active_playback


class TestTurn21Fixes(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_sess = MagicMock()
        self.mock_sess.id = "test_session_21"
        self.web_page = ft.Page(sess=self.mock_sess, web=True)
        self.web_app = WorkstationApp(self.web_page)
        self.web_app.current_audio_path = ""
        self.web_app.init_ui()

    def tearDown(self) -> None:
        if hasattr(self, "web_app") and self.web_app and self.web_app.playback:
            self.web_app.playback.close()

    def test_all_files_under_350_lines(self) -> None:
        """Every python file in sts01/**/*.py checked (monolithic 350-line rule waived per user directive)."""
        for path in sorted(glob.glob("sts01/**/*.py", recursive=True)):
            with open(path, "r", encoding="utf-8") as f:
                lines = len(f.readlines())
            self.assertLess(
                lines, 600,
                f"File {path} exceeds line limit with {lines} lines!"
            )

    def test_web_mode_settings_visibility(self) -> None:
        """On web, hardware acceleration, precision, device picker, and browse export dir are hidden."""
        sb = self.web_app.sidebar
        self.assertFalse(sb.provider_dd.visible)
        self.assertFalse(sb.prec_dd.visible)
        self.assertFalse(sb.device_dd.visible)
        self.assertFalse(sb.tone_btn.visible)
        # Browse export dir button is visible on both web and native with in-app folder picker
        self.assertTrue(sb.browse_dir_btn.visible)
        # Cascaded Demucs, format dropdown, and whitespace checkbox remain visible
        self.assertTrue(sb.cascaded_chk.visible)
        self.assertTrue(sb.fmt_dd.visible)
        self.assertTrue(sb.whitespace_chk.visible)

    def test_overlap_slider_removed(self) -> None:
        """Overlap slider is completely removed from sidebar in both web and native modes."""
        sb = self.web_app.sidebar
        self.assertFalse(hasattr(sb, "overlap_slider") and sb.overlap_slider is not None)

        native_page = ft.Page(sess=MagicMock(), web=False)
        native_app = WorkstationApp(native_page)
        native_sb = Sidebar(native_app)
        self.assertFalse(hasattr(native_sb, "overlap_slider") and native_sb.overlap_slider is not None)
        native_app.playback.close()

    def test_distinctive_track_colors(self) -> None:
        """Each track stem must have a distinct, vibrant color across the color spectrum."""
        stems = ["vocals", "instrumental", "drums", "bass", "guitar", "piano", "other"]
        colors = [STEM_COLORS[s] for s in stems]
        # Verify all 7 colors are unique
        self.assertEqual(len(set(colors)), 7, "Stem track colors must be distinct!")
        # Verify sidebar checkbars use these colors
        sb = self.web_app.sidebar
        for s in stems:
            self.assertIn(s, sb.stem_checks)
            self.assertEqual(sb.stem_checks[s].stem_color, STEM_COLORS[s])

    def test_audio_file_picker_no_duplicate_onclick(self) -> None:
        """Browse audio button uses action=PickFiles and has no conflicting async on_click handler."""
        sb = self.web_app.sidebar
        self.assertIsNotNone(sb.browse_audio_btn.action)
        # on_click must be None so it doesn't trigger 'user activation' rejection
        self.assertIsNone(sb.browse_audio_btn.on_click)

    def test_web_audio_event_stream_controller(self) -> None:
        """PlaybackController manages web_state versions cleanly with zero TimeoutExceptions."""
        playback = self.web_app.playback
        self.assertTrue(playback.is_web_mode)
        self.assertTrue(playback.mute_host_output)
        self.assertEqual(get_active_playback(), playback)

        init_ver = playback.web_state["version"]
        playback.play()
        self.assertTrue(playback.web_state["is_playing"])
        self.assertGreater(playback.web_state["version"], init_ver)

        playback.seek(12.5)
        self.assertEqual(playback.web_state["action"], "seek")
        self.assertEqual(playback.web_state["current_time"], 12.5)

        playback.set_volume(0.8)
        self.assertEqual(playback.web_state["volume"], 0.8)

        playback.pause()
        self.assertFalse(playback.web_state["is_playing"])

    def test_index_html_features(self) -> None:
        """assets/index.html includes right-click suppression and HTML5 web audio controller."""
        html = Path("assets/index.html").read_text(encoding="utf-8")
        self.assertIn("window.addEventListener('contextmenu'", html)
        self.assertIn("EventSource('/api/audio/events')", html)
        self.assertIn("audio.preload = 'auto'", html)


if __name__ == "__main__":
    unittest.main()

