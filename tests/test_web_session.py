"""Unit tests verifying web session initialization and Flet dataclass integrity."""

import unittest
from unittest.mock import MagicMock
import flet as ft
from flet.controls.context import _context_page
from flet.messaging.protocol import Message, MessageAction, PatchControlBody

from sts01.config.settings import STS01Settings
from sts01.ui.app import WorkstationApp
from sts01.ui.sidebar import Sidebar
from sts01.ui.waveform import WaveformCanvas
from sts01.ui.workstation_view import WorkstationView


class TestWebSessionInitialization(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_session = MagicMock()
        self.page = ft.Page(sess=self.mock_session, web=True)
        self.page.run_task = MagicMock()
        self.token = _context_page.set(self.page)

        self.app = WorkstationApp(self.page)
        self.app.settings = STS01Settings()
        self.app.current_audio_path = ""

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()
        _context_page.reset(self.token)

    def test_sidebar_has_control_id_and_repr_safe(self) -> None:
        """Sidebar initializes BaseControl immediately so dataclass __repr__ never fails."""
        sb = Sidebar(self.app)
        self.assertTrue(hasattr(sb, "_i"))
        self.assertIsNotNone(sb._i)

        # Ensure repr(sb) does not raise AttributeError
        r = repr(sb)
        self.assertIn("Sidebar", r)
        self.assertIn(f"_i={sb._i}", r)

    def test_workstation_view_and_waveform_have_control_id(self) -> None:
        """WorkstationView and WaveformCanvas have initialized _i on creation."""
        wv = WorkstationView(self.app)
        self.assertTrue(hasattr(wv, "_i"))
        self.assertIn("WorkstationView", repr(wv))

        wc = WaveformCanvas(stem_name="vocals", height=56)
        self.assertTrue(hasattr(wc, "_i"))
        self.assertIn("WaveformCanvas", repr(wc))

    def test_patch_control_message_repr_with_file_picker(self) -> None:
        """Simulate flet_web transport_log.debug(f'send_message: {message}') on patch."""
        sb = Sidebar(self.app)
        msg = Message(
            action=MessageAction.PATCH_CONTROL,
            body=PatchControlBody("0", [["replace", [0, "services"], [sb.file_picker]]]),
        )
        # In flet_web line 418, transport_log evaluates repr(msg)
        log_str = f"send_message: {msg}"
        self.assertIn("PATCH_CONTROL", log_str)
        self.assertIn("FilePicker", log_str)

    def test_init_ui_web_mode(self) -> None:
        """Full init_ui() completes cleanly without crashing when in web mode."""
        self.app.init_ui()
        self.assertIsNotNone(self.app.sidebar)
        self.assertIsNotNone(self.app.workstation_view)
        self.assertEqual(len(self.page.controls), 1)

    def test_browse_dir_web_mode(self) -> None:
        """Browse dir calls native folder browser without throwing."""
        sb = Sidebar(self.app)
        sb._browse_export_dir_native = MagicMock()
        sb._on_browse_dir(None)
        sb._browse_export_dir_native.assert_called_once()

    def test_file_picker_web_upload_bytes(self) -> None:
        """File picker in web mode handles bytes when path is None."""
        from pathlib import Path
        from unittest.mock import patch
        sb = Sidebar(self.app)
        event = MagicMock()
        mock_file = MagicMock()
        mock_file.path = None
        mock_file.name = "test_web_track.wav"
        mock_file.bytes = b"RIFFtestdummybytes"
        event.files = [mock_file]

        applied_paths = []
        sb._apply_audio_path = lambda p: applied_paths.append(p)
        try:
            with patch("threading.Thread") as mock_thread:
                sb._on_file_picked(event)
                mock_thread.assert_called_once()
                # Execute worker synchronously
                worker_fn = mock_thread.call_args[1]["target"]
                worker_fn()

            self.assertEqual(len(applied_paths), 1)
            self.assertTrue(applied_paths[0].endswith("test_web_track.wav"))
        finally:
            Path("uploads/test_web_track.wav").unlink(missing_ok=True)

    def test_web_vs_native_audio_mode(self) -> None:
        """Verify web mode mutes host soundcard output and initializes web audio state."""
        # 1. Web Mode
        self.app.init_ui()
        self.assertTrue(self.app.playback.is_web_mode)
        self.assertTrue(self.app.playback.mute_host_output)
        self.assertIsNotNone(self.app.playback.web_state)
        self.assertEqual(self.app.playback.web_state["action"], "init")

        # 2. Native Mode Simulation
        native_page = ft.Page(sess=MagicMock(), web=False)
        native_app = WorkstationApp(native_page)
        self.assertFalse(native_app.playback.is_web_mode)
        self.assertFalse(native_app.playback.mute_host_output)
        self.assertIsNone(native_app.playback.web_audio)
        native_app.playback.close()


if __name__ == "__main__":
    unittest.main()

