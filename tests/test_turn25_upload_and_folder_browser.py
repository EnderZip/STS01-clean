"""Unit tests for Turn 25: Track upload freeze fix, playback auto-stop, and native export folder browser."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.config.settings import STS01Settings
from sts01.ui.app import WorkstationApp
from sts01.ui.sidebar import Sidebar
from sts01.ui.workstation_view import WorkstationView


class TestTurn25UploadAndFolderBrowser(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_page = MagicMock()
        self.mock_page.platform = "windows"
        self.mock_page.web = True
        self.mock_page.services = []
        self.mock_page.overlay = []
        self.mock_page.controls = []
        self.app = WorkstationApp(self.mock_page)
        self.app.settings = STS01Settings()
        self.app.audio_duration_sec = 50.0
        self.app.workstation_view = WorkstationView(self.app)
        self.app.sidebar = Sidebar(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()

    def test_track_upload_stops_playback_and_resets_stems(self) -> None:
        """When a new track is loaded, active playback stops, stems clear, and view resets."""
        # 1. Simulate active playback and separated stems
        self.app.playback.play()
        self.assertTrue(self.app.playback.is_playing)
        dummy_audio = np.zeros((2, 44100), dtype=np.float32)
        self.app.stem_tracks["vocals"] = StemTrack(name="vocals", raw_audio=dummy_audio)
        self.app.sidebar.export_stems_btn.visible = True

        # 2. Mock load_and_preprocess_audio to avoid disk/librosa
        with patch("sts01.ui.app.load_and_preprocess_audio", return_value=(dummy_audio, 44100)):
            with patch("pathlib.Path.is_file", return_value=True):
                self.app.on_source_audio_loaded("dummy_new_song.wav")

        # 3. Assert playback stopped immediately
        self.assertFalse(self.app.playback.is_playing)
        # 4. Assert previous stems cleared
        self.assertEqual(len(self.app.stem_tracks), 0)
        # 5. Assert export stems button hidden
        self.assertFalse(self.app.sidebar.export_stems_btn.visible)

    def test_file_picker_callback_stops_playback_immediately(self) -> None:
        """Selecting a new file in the file picker immediately stops playback before background loading."""
        self.app.playback.play()
        self.assertTrue(self.app.playback.is_playing)

        mock_event = MagicMock()
        mock_file = MagicMock()
        mock_file.path = "some_track.mp3"
        mock_event.files = [mock_file]

        with patch("threading.Thread") as mock_thread:
            self.app.sidebar._on_file_picked(mock_event)

        # Playback must have stopped synchronously before the thread starts
        self.assertFalse(self.app.playback.is_playing)
        mock_thread.assert_called_once()

    def test_native_export_folder_browser_callable_without_web_exception(self) -> None:
        """Folder browser on Windows launches native dialog without raising FletUnsupportedPlatformException."""
        with patch("threading.Thread") as mock_thread:
            self.app.sidebar._browse_export_dir_native()
            mock_thread.assert_called_once()

    def test_export_triggers_web_download_event(self) -> None:
        """Exporting a single stem in web mode triggers a download SSE event."""
        self.app.playback.init_web_mode(self.mock_page, "session_test")
        dummy_audio = np.zeros((2, 44100), dtype=np.float32)
        track = StemTrack(name="vocals", raw_audio=dummy_audio)

        with patch("sts01.audio.editor.AudioEditor.export_audio"):
            self.app.export_single_stem(track)

        self.assertEqual(self.app.playback.web_state["action"], "download")
        self.assertIn("/api/download?file=", self.app.playback.web_state["download_url"])
        self.assertTrue(self.app.playback.web_state["download_name"].startswith("vocals."))

    def test_export_all_stems_zips_and_triggers_download_in_web_mode(self) -> None:
        """Exporting individual stems in web mode archives them into a zip and triggers browser download."""
        self.app.playback.init_web_mode(self.mock_page, "session_test")
        dummy_audio = np.zeros((2, 44100), dtype=np.float32)
        self.app.stem_tracks["vocals"] = StemTrack(name="vocals", raw_audio=dummy_audio)
        self.app.stem_tracks["drums"] = StemTrack(name="drums", raw_audio=dummy_audio)
        self.app.current_audio_path = "song.mp3"

        with patch("sts01.audio.editor.AudioEditor.export_audio"):
            with patch("threading.Thread") as mock_thread:
                self.app.handle_export_individual()
                # Run worker directly
                worker_fn = mock_thread.call_args[1]["target"]
                with patch("zipfile.ZipFile") as mock_zip:
                    worker_fn()

        self.assertEqual(self.app.playback.web_state["action"], "download")
        self.assertIn("song_stems.zip", self.app.playback.web_state["download_name"])

    def test_export_path_hidden_in_web_mode_and_shown_in_native(self) -> None:
        """Export folder path picker is hidden in web mode and visible in native mode."""
        # 1. In web mode (setUp used web=True)
        web_section = self.app.sidebar._build_source_and_separation_section()
        web_row_controls = [c for c in web_section.content.controls if getattr(c, "controls", None)]
        has_export_field_web = any(self.app.sidebar.export_path_field in r.controls for r in web_row_controls)
        self.assertFalse(has_export_field_web)

        # 2. In native mode (web=False)
        self.mock_page.web = False
        native_sidebar = Sidebar(self.app)
        native_section = native_sidebar._build_source_and_separation_section()
        native_row_controls = [c for c in native_section.content.controls if getattr(c, "controls", None)]
        has_export_field_native = any(native_sidebar.export_path_field in r.controls for r in native_row_controls)
        self.assertTrue(has_export_field_native)


if __name__ == "__main__":
    unittest.main()

