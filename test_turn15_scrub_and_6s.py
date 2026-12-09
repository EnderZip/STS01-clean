"""Unit tests for Turn 15 features: ruler scrubbing and HTDemucs 6s guitar/piano separation."""

import unittest
from unittest.mock import MagicMock
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.core.pipeline import AVAILABLE_STEMS, SeparationPipeline
from sts01.models.htdemucs.engine import ALL_STEMS_6S, HTDemucsEngine
from sts01.ui.app import WorkstationApp
from sts01.ui.sidebar import Sidebar
from sts01.ui.theme import STEM_COLORS, STEM_GUITAR, STEM_PIANO
from sts01.ui.workstation_view import WorkstationView


class TestTurn15Features(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_page = MagicMock()
        self.mock_page.platform = "windows"
        self.mock_page.services = []
        self.mock_page.overlay = []
        self.mock_page.controls = []
        self.app = WorkstationApp(self.mock_page)
        self.app.audio_duration_sec = 100.0
        self.app.workstation_view = WorkstationView(self.app)
        self.app.sidebar = Sidebar(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()

    def test_scrubbing_and_clicking_time_bar_no_reset(self) -> None:
        """Clicking the time bar seeks accurately to clicked timestamp; scrubbing pans playhead."""
        ws = self.app.workstation_view
        ws.view_start_sec, ws.view_end_sec = 0.0, 100.0

        # Simulate clicking ruler at local_position.x = 425 (middle of 850px width -> 50.0s)
        click_event = MagicMock()
        click_event.local_position.x = 425.0
        ws._on_ruler_scrub(click_event)

        # Progress of playhead must NOT reset to 0.0! It must seek to 50.0s
        self.assertAlmostEqual(self.app.playback.current_time, 50.0, places=1)
        self.assertGreater(self.app.playback.current_time, 0.0)

        # Scrub to 75.0s (x = 637.5)
        scrub_event = MagicMock()
        scrub_event.local_position.x = 637.5
        ws._on_ruler_scrub(scrub_event)
        self.assertAlmostEqual(self.app.playback.current_time, 75.0, places=1)

    def test_guitar_piano_stems_registered(self) -> None:
        """Guitar and piano are available stems with distinct colors and checkbars."""
        self.assertIn("guitar", AVAILABLE_STEMS)
        self.assertIn("piano", AVAILABLE_STEMS)
        self.assertIn("guitar", STEM_COLORS)
        self.assertIn("piano", STEM_COLORS)
        self.assertEqual(STEM_COLORS["guitar"], STEM_GUITAR)
        self.assertEqual(STEM_COLORS["piano"], STEM_PIANO)

        # Selected stems in app and checkbars in sidebar
        self.assertIn("guitar", self.app.selected_stems)
        self.assertIn("piano", self.app.selected_stems)
        self.assertIn("guitar", self.app.sidebar.stem_checks)
        self.assertIn("piano", self.app.sidebar.stem_checks)

        # Track order places guitar, piano before other
        order = self.app.workstation_view.track_order
        self.assertIn("guitar", order)
        self.assertIn("piano", order)
        self.assertLess(order.index("guitar"), order.index("other"))
        self.assertLess(order.index("piano"), order.index("other"))

    def test_htdemucs_6s_model_resolution_and_routing(self) -> None:
        """HTDemucsEngine resolves both FP32 and FP16 6s ONNX weights."""
        engine = HTDemucsEngine(settings=self.app.settings)

        # Test FP32 precision resolution
        self.app.settings.precision = "fp32"
        p_fp32 = engine.get_model_6s_path()
        self.assertIsNotNone(p_fp32)
        self.assertEqual(p_fp32.name, "htdemucs_6s.onnx")
        self.assertTrue(p_fp32.is_file())

        # Test FP16 precision resolution
        self.app.settings.precision = "fp16"
        p_fp16 = engine.get_model_6s_path()
        self.assertIsNotNone(p_fp16)
        self.assertEqual(p_fp16.name, "htdemucs_6s_fp16weights.onnx")
        self.assertTrue(p_fp16.is_file())

        self.assertIn("guitar", ALL_STEMS_6S)
        self.assertIn("piano", ALL_STEMS_6S)
        self.assertEqual(ALL_STEMS_6S.index("guitar"), 4)
        self.assertEqual(ALL_STEMS_6S.index("piano"), 5)
        self.assertEqual(ALL_STEMS_6S.index("other"), 2)

    def test_waveform_fixed_scale_not_spike(self) -> None:
        """Waveform scaling is fixed to 1.0 (0 dBFS full scale) and not stretched to loudest spike."""
        from sts01.ui.waveform import WaveformCanvas
        wf = WaveformCanvas(stem_name="vocals", height=56)
        wf._current_width = 800.0

        # Create audio with quiet signal (amplitude 0.25)
        quiet_audio = np.full((2, 44100), 0.25, dtype=np.float32)
        wf.set_audio(quiet_audio)

        # Under fixed scaling, peaks should reflect ~0.25 (not normalized to 1.0)
        mean_peak = float(np.mean(wf.peaks))
        self.assertAlmostEqual(mean_peak, 0.25, places=1)
        self.assertLess(mean_peak, 0.5)

    def test_cache_directory_for_link_downloads(self) -> None:
        """Downloads from links store files in 'cache' directory alongside main.py."""
        from sts01.audio.url_loader import get_cache_dir
        from pathlib import Path
        cache_d = get_cache_dir()
        self.assertTrue(cache_d.is_dir())
        self.assertEqual(cache_d.name, "cache")
        # Check that main.py exists in cache's parent directory
        main_py = cache_d.parent / "main.py"
        self.assertTrue(main_py.is_file())


if __name__ == "__main__":
    unittest.main()
