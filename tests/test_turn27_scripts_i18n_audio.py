"""Unit tests for Turn 27: start scripts, full EN/VI i18n, settings padding, and clean audio devices."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import flet as ft
import numpy as np
import soundfile as sf

from sts01.audio.editor import StemTrack
from sts01.audio.playback import list_clean_output_devices
from sts01.config.settings import STS01Settings
from sts01.i18n.locales import LOCALES
from sts01.i18n.manager import t
from sts01.ui.app import WorkstationApp
from sts01.ui.header import create_header
from sts01.ui.track_strip import TrackStrip


class TestTurn27ScriptsI18nAudio(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_sess = MagicMock()
        self.mock_sess.id = "turn27_test_sess"
        self.native_page = ft.Page(sess=self.mock_sess, web=False)
        self.native_page.run_task = MagicMock()
        self.app = WorkstationApp(self.native_page)
        self.app.settings = STS01Settings(language="vi")
        self.app.current_audio_path = ""

    def tearDown(self) -> None:
        if hasattr(self, "app") and hasattr(self.app, "playback"):
            self.app.playback.close()

    def test_start_scripts_exist_and_activate_venv(self) -> None:
        """start_native.bat and start_web.bat activate .venv and launch main.py in respective modes."""
        native_bat = Path("start_native.bat")
        web_bat = Path("start_web.bat")
        self.assertTrue(native_bat.is_file())
        self.assertTrue(web_bat.is_file())

        native_txt = native_bat.read_text(encoding="utf-8")
        web_txt = web_bat.read_text(encoding="utf-8")
        self.assertIn(r".venv\Scripts\activate.bat", native_txt)
        self.assertIn("main.py --native", native_txt)
        self.assertIn(r".venv\Scripts\activate.bat", web_txt)
        self.assertIn("main.py --server", web_txt)

    def test_locales_keys_match_and_non_empty(self) -> None:
        """EN and VI localization dictionaries share identical key sets and non-empty strings."""
        en_keys = set(LOCALES["en"].keys())
        vi_keys = set(LOCALES["vi"].keys())
        self.assertEqual(en_keys, vi_keys)
        for k in en_keys:
            self.assertTrue(LOCALES["en"][k].strip(), f"Empty EN string for key '{k}'")
            self.assertTrue(LOCALES["vi"][k].strip(), f"Empty VI string for key '{k}'")

    def test_translation_formatting_and_fallback(self) -> None:
        """t() formats keyword placeholders and falls back safely on unknown keys or bad args."""
        self.assertEqual(t("msg_audio_ready", lang="vi", name="song.mp3", dur=12.34), "Sẵn sàng: song.mp3 (12.3s)")
        self.assertEqual(t("msg_audio_ready", lang="en", name="song.mp3", dur=12.34), "Ready: song.mp3 (12.3s)")
        self.assertEqual(t("nonexistent_key_123", lang="vi"), "nonexistent_key_123")
        # Bad format args fall back to raw template rather than raising
        self.assertIn("{name}", t("msg_audio_ready", lang="en", wrong_arg="x"))

    def test_vietnamese_ui_rendering_across_components(self) -> None:
        """Header, sidebar, workstation view, track strips, and audio probing render VI strings."""
        self.app.init_ui()
        sb = self.app.sidebar
        wv = self.app.workstation_view

        self.assertEqual(self.native_page.title, t("page_title", lang="vi"))
        self.assertEqual(sb.device_dd.label, t("label_output_device", lang="vi"))
        self.assertEqual(sb.tone_btn.content.value, t("btn_test_tone", lang="vi"))
        self.assertEqual(sb.fmt_dd.label, t("label_export_format", lang="vi"))
        self.assertEqual(sb.input_path_field.hint_text, t("hint_audio_path", lang="vi"))
        self.assertEqual(sb.link_input_field.hint_text, t("hint_link_input", lang="vi"))
        self.assertEqual(sb.export_path_field.hint_text, t("hint_export_path", lang="vi"))

        self.assertEqual(wv.mixer_header_box.content.value, t("header_tracks", lang="vi"))
        self.assertEqual(wv.loop_chk.label, t("label_loop", lang="vi"))

        # Empty state (no audio loaded)
        empty_ctrl = wv.tracks_column.controls[0]
        empty_texts = [c.value for c in empty_ctrl.content.controls if isinstance(c, ft.Text)]
        self.assertIn(t("empty_no_audio_title", lang="vi"), empty_texts)
        self.assertIn(t("empty_no_audio_hint", lang="vi"), empty_texts)

        # Header check
        hdr = create_header(current_lang="vi", on_lang_toggle=lambda: None, is_web=True)
        self.assertIn(t("mode_server", lang="vi"), hdr.content.controls[1].controls[0].content.controls[1].value)

        # Probe audio in VI
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            sf.write(str(tmp_wav), np.zeros((4410, 2), dtype=np.float32), 44100)
            sb._probe_audio(str(tmp_wav))
            self.assertTrue(sb.info_duration.value.startswith("Thời lượng:"))
            self.assertTrue(sb.info_samplerate.value.startswith("Tần số mẫu:"))
            self.assertTrue(sb.info_channels.value.startswith("Kênh:"))
            self.assertTrue(sb.info_format.value.startswith("Định dạng:"))
        finally:
            tmp_wav.unlink(missing_ok=True)

        # Source track + 'No separated stems yet' + TrackStrip VI
        self.app.source_audio = np.zeros((2, 4410), dtype=np.float32)
        self.app.audio_duration_sec = 0.1
        wv.update_source_track(self.app.source_audio)
        self.assertEqual(wv.source_strip.solo_btn.tooltip, t("tooltip_solo_track", lang="vi"))
        no_stems = next(c for c in wv.tracks_column.controls if getattr(c, "key", "") == "no_stems")
        self.assertEqual(no_stems.content.controls[1].value, t("empty_no_stems", lang="vi"))

        vox_strip = TrackStrip(
            app=self.app, stem_name="vocals", track=StemTrack(name="vocals", raw_audio=self.app.source_audio),
            on_region_action=lambda *_: None, on_refresh_waveform=lambda *_: None,
        )
        self.assertEqual(vox_strip.solo_btn.tooltip, t("tooltip_solo_track", lang="vi"))
        self.assertEqual(vox_strip.mute_btn.tooltip, t("tooltip_mute_track", lang="vi"))

    def test_toggle_language_rebuilds_track_strips(self) -> None:
        """toggle_language() clears cached track_strip_components and re-renders strips in new language."""
        self.app.init_ui()
        self.app.source_audio = np.zeros((2, 4410), dtype=np.float32)
        self.app.audio_duration_sec = 0.1
        self.app.stem_tracks["vocals"] = StemTrack(name="vocals", raw_audio=self.app.source_audio)
        self.app.workstation_view.update_source_track(self.app.source_audio)
        old_strip = self.app.track_strip_components["vocals"]

        with patch("sts01.ui.app.save_settings"):
            self.app.toggle_language()

        self.assertEqual(self.app.settings.language, "en")
        new_strip = self.app.track_strip_components["vocals"]
        self.assertIsNot(new_strip, old_strip)
        self.assertEqual(new_strip.solo_btn.tooltip, t("tooltip_solo_track", lang="en"))

    def test_settings_box_has_top_padding(self) -> None:
        """Settings card wraps controls in a Container with top padding >= 10."""
        self.app.init_ui()
        card = self.app.sidebar._build_settings_section()
        body_container = card.content.controls[1]
        self.assertIsInstance(body_container, ft.Container)
        self.assertIsNotNone(body_container.padding)
        self.assertGreaterEqual(body_container.padding.top, 10)

    def test_list_clean_output_devices_filtering_and_fallback(self) -> None:
        """list_clean_output_devices picks DirectSound, removes WDM-KS/mappers/dups, and falls back safely."""
        mock_hostapis = [
            {"name": "MME", "default_output_device": 1},
            {"name": "Windows DirectSound", "default_output_device": 3},
            {"name": "Windows WASAPI", "default_output_device": 5},
            {"name": "Windows WDM-KS", "default_output_device": 6},
        ]
        mock_devices = [
            {"name": "Mic Input", "hostapi": 1, "max_output_channels": 0},
            {"name": "Microsoft Sound Mapper - Output", "hostapi": 0, "max_output_channels": 2},
            {"name": "Speakers (Realtek(R) Audio)", "hostapi": 0, "max_output_channels": 2},
            {"name": "Primary Sound Driver", "hostapi": 1, "max_output_channels": 2},
            {"name": "Speakers (Realtek(R) Audio)", "hostapi": 1, "max_output_channels": 2},
            {"name": "Speakers (Realtek(R) Audio)", "hostapi": 1, "max_output_channels": 2},  # dup
            {"name": "Speakers (Realtek(R) Audio)", "hostapi": 2, "max_output_channels": 2},  # WASAPI
            {"name": "Headphones ()", "hostapi": 3, "max_output_channels": 2},
            {"name": r"Headset (@System32\drivers\bthhfenum.sys,#2;Q20i)", "hostapi": 3, "max_output_channels": 1},
            {"name": "Speakers (Nahimic Wave Speaker)", "hostapi": 3, "max_output_channels": 8},
        ]
        with patch("sounddevice.query_hostapis", return_value=mock_hostapis), patch("sounddevice.query_devices", return_value=mock_devices):
            cleaned = list_clean_output_devices()
        self.assertEqual(cleaned, [(4, "Speakers (Realtek(R) Audio)")])

        # Fallback when only mapper device exists
        mapper_only = [
            {"name": "Primary Sound Driver", "hostapi": 1, "max_output_channels": 2},
        ]
        with patch("sounddevice.query_hostapis", return_value=mock_hostapis), patch("sounddevice.query_devices", return_value=mapper_only):
            fb = list_clean_output_devices()
        self.assertEqual(fb, [(0, "Primary Sound Driver")])

    def test_device_select_updates_playback_device(self) -> None:
        """Selecting a device in Sidebar updates playback controller's output device."""
        self.app.init_ui()
        with patch.object(self.app.playback, "set_device") as mock_set_dev:
            evt = MagicMock(data="7")
            self.app.sidebar._on_device_select(evt)
            mock_set_dev.assert_called_once_with(7)

    def test_setup_bat_invokes_setup_workspace_and_checks_python(self) -> None:
        """setup.bat exists, verifies Python 3.10+, and invokes setup_workspace.py."""
        setup_bat = Path("setup.bat")
        self.assertTrue(setup_bat.is_file())
        txt = setup_bat.read_text(encoding="utf-8")
        self.assertIn("setup_workspace.py", txt)
        self.assertIn("sys.version_info >= (3, 10)", txt)
        self.assertIn("--recreate-venv", txt)
        self.assertIn("--no-pause", txt)

    def test_are_models_downloaded_rejects_lfs_stub_files(self) -> None:
        """are_models_downloaded() returns False for tiny (<1000 byte) LFS pointer stubs."""
        from sts01.models.downloader import are_models_downloaded

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "melband_roformer").mkdir(parents=True)
            (base / "htdemucs_ft").mkdir(parents=True)
            stub = b"version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123456\n"
            (base / "melband_roformer" / "MelBandRoformer_fp16.onnx").write_bytes(stub)
            for s in ("vocals", "drums", "bass", "other"):
                (base / "htdemucs_ft" / f"htdemucs_ft_{s}_fp16weights.onnx").write_bytes(stub)
            self.assertFalse(are_models_downloaded(base))

            # Larger real-sized files pass validation
            real = b"\x00" * 2048
            (base / "melband_roformer" / "MelBandRoformer_fp16.onnx").write_bytes(real)
            for s in ("vocals", "drums", "bass", "other"):
                (base / "htdemucs_ft" / f"htdemucs_ft_{s}_fp16weights.onnx").write_bytes(real)
            self.assertTrue(are_models_downloaded(base))

    def test_cuda_and_directml_setup_bats(self) -> None:
        """setup_cuda.bat and setup_directml.bat delegate to setup.bat with backend flags."""
        cuda_bat = Path("setup_cuda.bat")
        dml_bat = Path("setup_directml.bat")
        self.assertTrue(cuda_bat.is_file())
        self.assertTrue(dml_bat.is_file())
        self.assertIn("setup.bat\" --backend cuda", cuda_bat.read_text(encoding="utf-8"))
        self.assertIn("setup.bat\" --backend directml", dml_bat.read_text(encoding="utf-8"))

    def test_setup_workspace_backend_selection(self) -> None:
        """setup_ort_backends honors backend and skip_cuda_libs selections."""
        import setup_workspace as sw

        fake_py = Path("python.exe")

        with patch.object(sw, "install_isolated_backend") as mock_inst, \
             patch.object(sw, "install_cuda_runtime_libs") as mock_cuda_libs, \
             patch.object(sw, "verify_ort_backend") as mock_verify:
            sw.setup_ort_backends(fake_py, backend="all")
            self.assertEqual([c.args[0] for c in mock_inst.call_args_list], ["CUDA", "DirectML"])
            mock_cuda_libs.assert_called_once()
            self.assertEqual([c.args[0] for c in mock_verify.call_args_list], ["CUDA", "DirectML"])

        with patch.object(sw, "install_isolated_backend") as mock_inst, \
             patch.object(sw, "install_cuda_runtime_libs") as mock_cuda_libs, \
             patch.object(sw, "verify_ort_backend") as mock_verify:
            sw.setup_ort_backends(fake_py, backend="cuda")
            self.assertEqual([c.args[0] for c in mock_inst.call_args_list], ["CUDA"])
            mock_cuda_libs.assert_called_once()
            self.assertEqual([c.args[0] for c in mock_verify.call_args_list], ["CUDA"])

        with patch.object(sw, "install_isolated_backend") as mock_inst, \
             patch.object(sw, "install_cuda_runtime_libs") as mock_cuda_libs, \
             patch.object(sw, "verify_ort_backend") as mock_verify:
            sw.setup_ort_backends(fake_py, backend="directml")
            self.assertEqual([c.args[0] for c in mock_inst.call_args_list], ["DirectML"])
            mock_cuda_libs.assert_not_called()
            self.assertEqual([c.args[0] for c in mock_verify.call_args_list], ["DirectML"])

        with patch.object(sw, "install_isolated_backend") as mock_inst, \
             patch.object(sw, "install_cuda_runtime_libs") as mock_cuda_libs, \
             patch.object(sw, "verify_ort_backend") as mock_verify:
            sw.setup_ort_backends(fake_py, backend="cpu")
            mock_inst.assert_not_called()
            mock_cuda_libs.assert_not_called()
            mock_verify.assert_not_called()

        with patch.object(sw, "install_isolated_backend") as mock_inst, \
             patch.object(sw, "install_cuda_runtime_libs") as mock_cuda_libs, \
             patch.object(sw, "verify_ort_backend"):
            sw.setup_ort_backends(fake_py, backend="cuda", skip_cuda_libs=True)
            self.assertEqual([c.args[0] for c in mock_inst.call_args_list], ["CUDA"])
            mock_cuda_libs.assert_not_called()

    def test_downloader_cancel_cleans_part_file_on_windows(self) -> None:
        """Cancelling download_models closes the file handle before unlinking .part on Windows."""
        import io
        from sts01.models.downloader import download_models

        class _FakeResp(io.BytesIO):
            def info(self):
                return {"Content-Length": str(65536 * 4)}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        checks = {"n": 0}

        def _cancel() -> bool:
            checks["n"] += 1
            return checks["n"] >= 2

        with tempfile.TemporaryDirectory() as td:
            with patch("urllib.request.urlopen", return_value=_FakeResp(b"x" * (65536 * 4))):
                with self.assertRaises(InterruptedError):
                    download_models(weights_dir=td, is_cancelled=_cancel)
            leftover_parts = list(Path(td).rglob("*.part"))
            self.assertEqual(leftover_parts, [])

    def test_htdemucs_get_model_path_falls_back_to_fp16(self) -> None:
        """HTDemucsEngine.get_model_path falls back to fp16 weights when fp32 is missing."""
        from sts01.models.htdemucs.engine import HTDemucsEngine

        with tempfile.TemporaryDirectory() as td:
            ft_dir = Path(td) / "htdemucs_ft"
            ft_dir.mkdir(parents=True)
            fp16_file = ft_dir / "htdemucs_ft_drums_fp16weights.onnx"
            fp16_file.write_bytes(b"\x00" * 2048)

            engine = HTDemucsEngine(weights_dir=td, settings=STS01Settings(precision="fp32"))
            resolved = engine.get_model_path("drums")
            self.assertEqual(resolved.name, "htdemucs_ft_drums_fp16weights.onnx")


if __name__ == "__main__":
    unittest.main()
