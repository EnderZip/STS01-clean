"""Unit tests for Turn 16: Zero-zoom navigation avoidance, MP3 export, and whitespace trimming."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np

from sts01.audio.editor import AudioEditor, StemTrack
from sts01.config.settings import STS01Settings
from sts01.ui.app import WorkstationApp, _FMT_EXT
from sts01.ui.sidebar import Sidebar
from sts01.ui.waveform import WaveformCanvas
from sts01.ui.workstation_view import WorkstationView


class TestTurn16Features(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_page = MagicMock()
        self.mock_page.platform = "windows"
        self.mock_page.services = []
        self.mock_page.overlay = []
        self.mock_page.controls = []
        self.app = WorkstationApp(self.mock_page)
        self.app.settings = STS01Settings()
        self.app.audio_duration_sec = 100.0
        self.app.workstation_view = WorkstationView(self.app)
        self.app.sidebar = Sidebar(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()

    def test_zero_zoom_navigation_avoids_re_rendering(self) -> None:
        """When zero zooming is happening, set_viewport and pan_viewport skip wave redraws."""
        wf = WaveformCanvas(stem_name="vocals", height=56)
        wf._current_width = 800.0
        # Initialize audio of 100 seconds
        audio = np.full((2, 44100 * 10), 0.3, dtype=np.float32)
        wf.set_audio(audio)
        self.assertEqual(len(wf.peaks), 240)
        initial_shapes = list(wf.wave_canvas.shapes)

        # Mock _redraw_waves to count calls
        wf._redraw_waves = MagicMock()
        wf._recompute_peaks_viewport = MagicMock()

        # Navigating / setting viewport with zero zoom (viewing whole track 0 -> 10.0s)
        wf.set_viewport(0.0, 10.0)
        wf._redraw_waves.assert_not_called()
        wf._recompute_peaks_viewport.assert_not_called()

        # Same viewport with small float jitter (< 0.001)
        wf.set_viewport(0.0001, 9.9999)
        wf._redraw_waves.assert_not_called()

        # WorkstationView pan_viewport when zoom is 1.0 (zero zooming) returns early
        ws = self.app.workstation_view
        self.app.audio_duration_sec = 100.0
        ws.view_start_sec, ws.view_end_sec, ws.zoom_factor = 0.0, 100.0, 1.0
        mock_strip = MagicMock()
        ws.source_strip = mock_strip
        ws.pan_viewport(5.0)
        # Did not shift viewport or call set_viewport on strips
        mock_strip.waveform.set_viewport.assert_not_called()
        self.assertEqual(ws.view_start_sec, 0.0)

    def test_mp3_export_format_and_extension(self) -> None:
        """Export format 'mp3_320' maps to .mp3 extension and encodes via ffmpeg."""
        self.assertEqual(_FMT_EXT["mp3_320"], "mp3")
        self.assertEqual(_FMT_EXT["mp3"], "mp3")

        self.app.settings.output_format = "mp3_320"
        self.assertEqual(self.app._ext(), "mp3")

        # Test AudioEditor.export_audio creates .mp3
        sr = 44100
        test_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, int(sr * 0.5))).reshape(1, -1)
        test_audio = np.repeat(test_audio, 2, axis=0).astype(np.float32)

        out_path = Path("cache") / "test_tone.mp3"
        try:
            res_path = AudioEditor.export_audio(test_audio, out_path, fmt="mp3_320", sample_rate=sr)
            self.assertEqual(res_path.suffix.lower(), ".mp3")
            self.assertTrue(res_path.is_file())
            self.assertGreater(res_path.stat().st_size, 1000)
        finally:
            if out_path.exists():
                out_path.unlink()

    def test_whitespace_trimming_on_export(self) -> None:
        """Exporting with include_whitespace=False trims leading and trailing silence."""
        sr = 44100
        # 10s track with audio only in seconds 3 to 6
        full_track = np.zeros((2, sr * 10), dtype=np.float32)
        full_track[:, sr * 3:sr * 6] = 0.5

        # 1. Direct trim_silence helper test
        trimmed = AudioEditor.trim_silence(full_track)
        self.assertEqual(trimmed.shape[0], 2)
        # Duration should be ~3s (132300 samples), not 10s
        self.assertAlmostEqual(trimmed.shape[1] / sr, 3.0, delta=0.01)

        # 2. Export with include_whitespace=False (default)
        out_trimmed = Path("cache") / "trimmed_test.wav"
        try:
            AudioEditor.export_audio(full_track, out_trimmed, fmt="wav_16", sample_rate=sr, include_whitespace=False)
            import soundfile as sf
            data, rate = sf.read(str(out_trimmed))
            self.assertAlmostEqual(len(data) / rate, 3.0, delta=0.01)
        finally:
            if out_trimmed.exists():
                out_trimmed.unlink()

        # 3. Export with include_whitespace=True preserves full length
        out_full = Path("cache") / "full_test.wav"
        try:
            AudioEditor.export_audio(full_track, out_full, fmt="wav_16", sample_rate=sr, include_whitespace=True)
            import soundfile as sf
            data, rate = sf.read(str(out_full))
            self.assertAlmostEqual(len(data) / rate, 10.0, delta=0.01)
        finally:
            if out_full.exists():
                out_full.unlink()

    def test_settings_whitespace_option_and_sidebar_checkbox(self) -> None:
        """Settings defaults export_include_whitespace to False; checkbox is wired."""
        cfg = STS01Settings()
        self.assertFalse(cfg.export_include_whitespace)

        sb = self.app.sidebar
        self.assertIsNotNone(sb.whitespace_chk)
        self.assertFalse(sb.whitespace_chk.value)

        # Toggle checkbox updates settings
        mock_e = MagicMock()
        mock_e.control.value = True
        sb.whitespace_chk.on_change(mock_e)
        self.assertTrue(self.app.settings.export_include_whitespace)


if __name__ == "__main__":
    unittest.main()
