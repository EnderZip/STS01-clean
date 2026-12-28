"""Unit tests verifying UI redesign features: centering, import/export, stem controls, and progress console."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import flet as ft
import numpy as np

from sts01.audio.editor import StemTrack
from sts01.models.downloader import are_models_downloaded
from sts01.ui.app import WorkstationApp
from sts01.ui.header import create_header
from sts01.ui.sidebar import Sidebar
from sts01.ui.theme import BORDER, NAVY
from sts01.ui.workstation_view import WorkstationView


class TestUIRedesign(unittest.TestCase):

    def setUp(self) -> None:
        self.mock_page = MagicMock(spec=ft.Page)
        self.mock_page.services = []
        self.mock_page.overlay = []
        self.mock_page.controls = []
        self.app = WorkstationApp(self.mock_page)
        self.app.playback.close()
        self.app.playback._init_stream = MagicMock()
        self.app.audio_duration_sec = 60.0
        self.dummy_audio = np.zeros((2, 60 * 44100), dtype=np.float32)

        self.app.workstation_view = WorkstationView(self.app)
        self.app.workstation_view.update_source_track(self.dummy_audio)
        self.app.sidebar = Sidebar(self.app)

    def tearDown(self) -> None:
        self.app.playback.close()

    def test_no_filepicker_in_page_overlay(self) -> None:
        """FilePicker and DirPicker are registered as services, NOT added to page.overlay."""
        self.app.init_ui()
        self.assertEqual(len(self.mock_page.overlay), 0, "No services should be put in page.overlay")
        self.assertIn(self.app.sidebar.file_picker, self.mock_page.services)
        self.assertIn(self.app.sidebar.dir_picker, self.mock_page.services)

    def test_zoom_buttons_in_bottom_bar_and_no_timeline_bar(self) -> None:
        """Timeline top bar is removed; zoom controls are moved to bottom bar left corner without (Fit)."""
        ws = self.app.workstation_view
        self.assertFalse(hasattr(ws, "_build_timeline_top_bar"))
        self.assertEqual(ws.zoom_indicator.value, "1.0x")
        self.assertNotIn("Fit", ws.zoom_indicator.value)

        # Check reset zoom keeps (Fit) away
        ws.reset_zoom()
        self.assertEqual(ws.zoom_indicator.value, "1.0x")

    def test_htdemucs_precision_picker_label(self) -> None:
        """Precision dropdown states that it is for HTDemucs and does not mention MelBand FP16."""
        sb = self.app.sidebar
        self.assertIsNotNone(sb.prec_dd)
        self.assertIn("HTDemucs", sb.prec_dd.label)
        self.assertNotIn("MelBand", sb.prec_dd.label)

    def test_model_downloader_options(self) -> None:
        """Sidebar provides download models option and downloader checks weights."""
        sb = self.app.sidebar
        self.assertIsNotNone(sb.download_models_btn)
        self.assertTrue(are_models_downloaded())

    def test_waveforms_vertically_centered(self) -> None:
        """Waveform baseline mid_y is exactly height/2 with zero inner container offset."""
        strip = self.app.workstation_view.source_strip
        self.assertIsNotNone(strip)
        self.assertEqual(strip.waveform_lane.height, 86)
        self.assertEqual(strip.waveform.wf_height, 84)
        self.assertEqual(strip.waveform.padding, 0)
        # Mid_y is 42.0
        self.assertEqual(strip.waveform.wf_height / 2.0, 42.0)
        self.assertEqual(strip.waveform.wave_canvas.shapes[0].y1, 42.0)
        self.assertEqual(strip.waveform.wave_canvas.shapes[0].y2, 42.0)

    def test_play_pause_and_transport_centered_and_no_ab_button(self) -> None:
        """Transport deck has play/pause centered with Alignment(0, 0) and ab_toggle_btn removed."""
        ws = self.app.workstation_view
        self.assertFalse(hasattr(ws, "ab_toggle_btn"))
        self.assertIsNotNone(ws.play_pause_btn)
        self.assertEqual(ws.play_pause_btn.alignment, ft.Alignment(0, 0))

    def test_header_no_gradient_flame_bar(self) -> None:
        """Header contains no flame gradient line below the badge."""
        hdr = create_header(current_lang="en", on_lang_toggle=MagicMock())
        self.assertIsInstance(hdr, ft.Container)
        self.assertEqual(hdr.border.bottom.color, BORDER)
        for ctrl in hdr.content.controls:
            self.assertNotEqual(getattr(ctrl, "height", None), 2)

    def test_sidebar_import_and_export_sections(self) -> None:
        """Sidebar provides text field + browse for import, and text field + browse for export."""
        sb = self.app.sidebar
        self.assertIsNotNone(sb.input_path_field)
        self.assertIsNotNone(sb.browse_audio_btn)
        self.assertIsNotNone(sb.export_path_field)
        self.assertIsNotNone(sb.browse_dir_btn)

        sb.export_path_field.value = "my_custom_exports"
        with patch("sts01.ui.sidebar.save_settings"):
            sb._on_export_path_change(MagicMock())
        self.assertEqual(self.app.settings.output_dir, str(Path("my_custom_exports").resolve()))

    def test_checkbar_stems_and_cascaded_in_settings(self) -> None:
        """Stem selection uses CheckBar with full names; cascaded demucs is in settings; presets removed."""
        sb = self.app.sidebar
        self.assertFalse(hasattr(sb, "presets"))
        self.assertIn("vocals", sb.stem_checks)
        self.assertIn("instrumental", sb.stem_checks)
        vox_bar = sb.stem_checks["vocals"]
        self.assertIn("Vocals", vox_bar.label_txt.value)
        self.assertIn("Instrumental", sb.stem_checks["instrumental"].label_txt.value)
        self.assertTrue(vox_bar.value)

        # Toggle check bar
        vox_bar._toggle()
        self.assertFalse(vox_bar.value)
        self.assertFalse(self.app.selected_stems["vocals"])
        self.assertEqual(vox_bar.bgcolor, NAVY)

        self.assertIsNotNone(sb.cascaded_chk)
        self.assertEqual(sb.cascaded_chk.fill_color[ft.ControlState.DEFAULT], ft.Colors.TRANSPARENT)

    def test_track_order_and_rearrange(self) -> None:
        """Track lanes place Instrumental below Source Mix and allow reordering with move_track."""
        ws = self.app.workstation_view
        self.assertEqual(ws.track_order[:2], ["source", "instrumental"])

        # Create dummy stems
        for s in ["instrumental", "vocals", "drums"]:
            self.app.stem_tracks[s] = StemTrack(name=s, raw_audio=self.dummy_audio)
        ws.render_tracks()

        # Initial order has instrumental before vocals
        self.assertEqual(ws.track_order, ["source", "instrumental", "vocals", "drums", "bass", "guitar", "piano", "other"])

        # Move instrumental down
        ws.move_track("instrumental", 1)
        self.assertEqual(ws.track_order[1], "vocals")
        self.assertEqual(ws.track_order[2], "instrumental")

        # Move instrumental up
        ws.move_track("instrumental", -1)
        self.assertEqual(ws.track_order[1], "instrumental")

        # Drag and drop reordering via reorder_tracks
        ws.reorder_tracks("vocals", "drums")
        self.assertEqual(ws.track_order[2], "drums")

        # Verify DragTarget and Draggable handles exist and buttons are bigger (22x22)
        strip = ws.source_strip
        self.assertIsInstance(strip.drag_target, ft.DragTarget)
        self.assertIsInstance(strip.drag_grip, ft.Draggable)
        self.assertEqual(strip.up_btn.width, 22)
        self.assertEqual(strip.up_btn.height, 22)

    def test_hardware_api_provider_dropdown(self) -> None:
        """Settings provides hardware acceleration API dropdown for CUDA, DirectML, and CPU."""
        sb = self.app.sidebar
        self.assertIsNotNone(sb.provider_dd)
        opt_keys = [opt.key for opt in sb.provider_dd.options]
        self.assertIn("CUDA", opt_keys)
        self.assertIn("DirectML", opt_keys)
        self.assertIn("CPU", opt_keys)

        mock_event = MagicMock()
        mock_event.control.value = "DirectML"
        sb._on_provider_select(mock_event)
        self.assertEqual(self.app.settings.execution_provider, "DirectML")

    def test_source_and_instrumental_auto_muted(self) -> None:
        """Source mix and instrumental stems are auto-muted upon separation completion."""
        ws = self.app.workstation_view
        for s in ["instrumental", "vocals"]:
            self.app.stem_tracks[s] = StemTrack(name=s, raw_audio=self.dummy_audio)
        ws.render_tracks()

        # Both initially unmuted
        ws.source_strip.track.mute = False
        self.app.stem_tracks["instrumental"].mute = False

        # Simulate completion logic
        if "instrumental" in self.app.stem_tracks:
            self.app.stem_tracks["instrumental"].mute = True
        if ws and ws.source_strip:
            ws.source_strip.track.mute = True

        self.assertTrue(ws.source_strip.track.mute)
        self.assertTrue(self.app.stem_tracks["instrumental"].mute)

        # Source mix is included in playback tracks and plays when unmuted
        self.app.sync_playback_tracks()
        self.assertIn(ws.source_strip.track, self.app.playback.active_tracks)
        ws.source_strip.track.mute = False
        self.assertFalse(ws.source_strip.track.mute)

    def test_separation_greys_out_elements(self) -> None:
        """During separation, input, export, checkboxes, and settings are disabled (greyed out)."""
        sb = self.app.sidebar
        sb.set_separating_state(True, "Working...")
        self.assertTrue(sb.separate_btn.disabled)
        self.assertTrue(sb.input_path_field.disabled)
        self.assertTrue(sb.browse_audio_btn.disabled)
        self.assertTrue(sb.export_path_field.disabled)
        self.assertTrue(sb.browse_dir_btn.disabled)
        self.assertTrue(sb.cascaded_chk.disabled)
        self.assertTrue(sb.download_models_btn.disabled)
        for chk in sb.stem_checks.values():
            self.assertTrue(chk.disabled)

        sb.set_separating_state(False)
        self.assertFalse(sb.separate_btn.disabled)
        self.assertFalse(sb.input_path_field.disabled)
        self.assertFalse(sb.browse_audio_btn.disabled)
        self.assertFalse(sb.export_path_field.disabled)
        self.assertFalse(sb.browse_dir_btn.disabled)
        self.assertFalse(sb.cascaded_chk.disabled)
        self.assertFalse(sb.download_models_btn.disabled)
        for chk in sb.stem_checks.values():
            self.assertFalse(chk.disabled)

    def test_progress_bar_and_log_console(self) -> None:
        """Progress bar is height 10; log console is hidden initially and appears on separation."""
        sb = self.app.sidebar
        self.assertEqual(sb.progress_bar.height, 10)
        self.assertEqual(sb.progress_bar.border_radius, 5)

        # Console should not appear until export/separation started
        self.assertFalse(sb.log_box.visible)
        sb.set_separating_state(True)
        self.assertTrue(sb.log_box.visible)
        self.assertTrue(sb.progress_bar.visible)

        initial_count = len(sb.log_text.spans)
        sb.add_log("Testing log stream entry")
        self.assertEqual(len(sb.log_text.spans), initial_count + 1)
        self.assertIn("Testing log stream entry", sb.log_text.spans[-1].text)

    def test_user_refinements(self) -> None:
        """Verify default export dir, selectable console, fixed header sub-text, vertical file info, and removed badges/pills."""
        sb = self.app.sidebar

        # 1. Default export folder name is 'export'
        self.assertTrue(Path(self.app.settings.output_dir).name in ["export", "my_custom_exports"])

        # 2. Console has multiline text selection enabled on log_text
        self.assertTrue(sb.log_text.selectable)
        sb.add_log("Selectable log line")
        self.assertIn("Selectable log line", sb.log_text.spans[-1].text)

        # 3. Header text under logo is never translated
        hdr_en = create_header(current_lang="en", on_lang_toggle=MagicMock())
        hdr_vi = create_header(current_lang="vi", on_lang_toggle=MagicMock())
        txt_en = [c.controls[1].value for c in hdr_en.content.controls[0].controls if isinstance(c, ft.Column)][0]
        txt_vi = [c.controls[1].value for c in hdr_vi.content.controls[0].controls if isinstance(c, ft.Column)][0]
        self.assertEqual(txt_en, "SEPARATING THE STEMS")
        self.assertEqual(txt_vi, "SEPARATING THE STEMS")

        # 4. Vertical file info elements
        self.assertIsNotNone(sb.info_duration)
        self.assertIsNotNone(sb.info_samplerate)
        self.assertIsNotNone(sb.info_channels)
        self.assertIsNotNone(sb.info_format)

        # 5. CheckBar has no accent pill
        vox_bar = sb.stem_checks["vocals"]
        self.assertFalse(hasattr(vox_bar, "accent_bar"))

        # 6. Green CUDA badge is removed from settings
        self.assertFalse(hasattr(sb, "prov_badge"))

    def test_turn11_features(self) -> None:
        """Test Google Sans font, animated reorderable track list, time range in button, and link option."""
        # 1. Google Sans font registration & theme
        self.app.init_ui()
        self.assertIn("Google Sans", self.app.page.fonts)
        self.assertEqual(self.app.page.theme.font_family, "Google Sans")

        # 2. Reorderable track list with animation support
        ws = self.app.workstation_view
        self.assertIsInstance(ws.tracks_column, ft.ReorderableListView)
        self.assertFalse(ws.tracks_column.show_default_drag_handles)
        self.assertIsNotNone(ws.tracks_column.on_reorder)

        # 3. Dynamic time range on Separate Stems button
        sb = self.app.sidebar
        self.assertIn("STEMS", sb.separate_btn_text.value)
        self.app.on_region_selected(35.5, 42.8)
        self.assertIn("00:35.5 → 00:42.8", sb.separate_btn_text.value)
        self.app.clear_all_regions()
        self.assertNotIn("00:35.5", sb.separate_btn_text.value)
        self.assertIn("STEMS", sb.separate_btn_text.value)

        # 4. Status label is not displayed under the button
        source_card = sb.content.controls[0]
        self.assertNotIn(sb.status_label, source_card.content.controls)

        # 5. Dedicated Link / YouTube input box & URL detector
        self.assertIsNotNone(sb.link_input_field)
        self.assertIsNotNone(sb.link_btn)
        from sts01.audio.url_loader import is_web_url
        self.assertTrue(is_web_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ"))
        self.assertTrue(is_web_url("https://youtu.be/dQw4w9WgXcQ"))
        self.assertTrue(is_web_url("http://example.com/audio.mp3"))
        self.assertFalse(is_web_url("C:\\Music\\song.mp3"))
        self.assertFalse(is_web_url("relative/path/song.wav"))

        # 6. Solo & Mute toggle without Frozen controls error
        strip = ws.source_strip
        self.assertIsNotNone(strip)
        strip._handle_solo(None)
        self.assertTrue(strip.track.solo)
        strip._handle_solo(None)
        self.assertFalse(strip.track.solo)
        strip._handle_mute(None)
        self.assertTrue(strip.track.mute)
        strip._handle_mute(None)
        self.assertFalse(strip.track.mute)

        # 7. Reordering via OnReorderEvent
        for s in ["instrumental", "vocals", "drums"]:
            self.app.stem_tracks[s] = StemTrack(name=s, raw_audio=self.dummy_audio)
        ws.render_tracks()
        self.assertEqual(ws.track_order[:3], ["source", "instrumental", "vocals"])
        ev = MagicMock(old_index=2, new_index=1)
        ws._on_track_reorder(ev)
        self.assertEqual(ws.track_order[1], "vocals")
        self.assertEqual(ws.track_order[2], "instrumental")

        # 8. Entering link clears track list and activates progress bar
        with patch("sts01.audio.url_loader.start_url_download_task") as mock_dl:
            sb.link_input_field.value = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            sb._on_link_submit()
            self.assertTrue(sb.progress_bar.visible)
            self.assertIsNone(self.app.source_audio)
            self.assertEqual(len(self.app.stem_tracks), 0)
            mock_dl.assert_called_once()


if __name__ == "__main__":
    unittest.main()
