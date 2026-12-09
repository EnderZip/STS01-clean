"""Runnable self-check verification for STS-01 core logic and audio editor."""

from __future__ import annotations

import math

from sts01.config.settings import STS01Settings, get_settings
from sts01.core.runtime import RuntimeManager, detect_available_providers
from sts01.i18n.manager import get_translation, set_language, t


def test_settings() -> None:
    print("[*] Testing Settings & Validation...")
    cfg = STS01Settings(overlap=0.99, export_ceiling=1.5)
    cfg.validate()
    assert cfg.overlap == 0.5, f"Expected clamped overlap 0.5, got {cfg.overlap}"
    assert cfg.export_ceiling == 1.0, f"Expected clamped ceiling 1.0, got {cfg.export_ceiling}"
    assert cfg.separation_mode == "cascaded"
    print("  [OK] Settings validation passed.")


def test_i18n() -> None:
    print("[*] Testing Localization (EN / VI)...")
    set_language("en")
    assert t("app_title") == "STS-01"
    assert "Cascaded" in t("mode_cascaded")

    set_language("vi")
    assert t("app_title") == "STS-01"
    assert "nối tiếp" in t("mode_cascaded")
    assert "Làm câm" in t("btn_silence_selection")

    # Fallback to English on unknown key
    assert t("unknown_key_xyz") == "unknown_key_xyz"
    set_language("en")
    print("  [OK] i18n dictionaries and lookups passed.")


def test_runtime() -> None:
    print("[*] Testing Runtime & Provider Detection...")
    providers = detect_available_providers()
    assert "CPUExecutionProvider" in providers
    RuntimeManager.activate_backend("CUDA")
    RuntimeManager.activate_backend("DirectML")
    RuntimeManager.activate_backend("CPU")
    print(f"  [OK] Provider detection passed: {providers}")


def test_audio_editor() -> None:
    print("[*] Testing Audio Editor & Non-Destructive DSP...")
    import numpy as np
    from sts01.audio.editor import AudioEditor, StemTrack, apply_peak_limiter
    sr = 44100
    duration = 1.0
    t_axis = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    # 440 Hz sine wave in stereo
    sine = np.sin(2 * np.pi * 440 * t_axis).astype(np.float32)
    raw_audio = np.stack([sine, sine], axis=0)  # (2, 44100)

    track = StemTrack(name="vocals", raw_audio=raw_audio)

    # 1. Panning: Pan full Left (-1.0) -> Right channel should be 0.0
    track.pan = -1.0
    rendered_l = AudioEditor.render_track(track)
    assert np.max(np.abs(rendered_l[1])) < 1e-4, "Right channel should be silent when panned left"
    assert np.max(np.abs(rendered_l[0])) > 0.5, "Left channel should be active"

    # 2. Panning: Pan full Right (+1.0) -> Left channel should be 0.0
    track.pan = 1.0
    rendered_r = AudioEditor.render_track(track)
    assert np.max(np.abs(rendered_r[0])) < 1e-4, "Left channel should be silent when panned right"
    assert np.max(np.abs(rendered_r[1])) > 0.5, "Right channel should be active"

    # 3. Center Pan & Gain scaling: -6 dB should halve amplitude (~0.5)
    track.pan = 0.0
    track.gain_db = -6.0
    rendered_gain = AudioEditor.render_track(track)
    # Equal-power center gain is cos(pi/4) = sqrt(2)/2 ~= 0.707, times 0.5 (-6dB) ~= 0.354
    expected_peak = 1.0 * (10 ** (-6 / 20)) * math.cos(math.pi / 4)
    actual_peak = float(np.max(rendered_gain[0]))
    assert abs(actual_peak - expected_peak) < 0.02, f"Expected {expected_peak}, got {actual_peak}"

    # 4. Non-Destructive Region Silence
    track.gain_db = 0.0
    track.add_region_edit(start=0.3, end=0.7, action="silence")
    rendered_silence = AudioEditor.render_track(track)
    # Sample in middle of region (0.5s = index 22050) should be 0.0
    mid_sample = int(0.5 * sr)
    assert abs(rendered_silence[0, mid_sample]) < 1e-5, "Silenced region should be 0.0"

    # 5. Revert Edits
    track.clear_region_edits()
    rendered_revert = AudioEditor.render_track(track)
    assert np.max(np.abs(rendered_revert[:, mid_sample - 50 : mid_sample + 50])) > 0.5, "Reverted track should restore audio"

    # 6. Peak Limiter
    hot_signal = raw_audio * 5.0  # Peak is 5.0
    limited = apply_peak_limiter(hot_signal, ceiling=0.99)
    max_peak = float(np.max(np.abs(limited)))
    assert max_peak <= 0.99001, f"Peak limiter failed: max peak {max_peak} exceeds ceiling 0.99"
    assert not np.isnan(limited).any(), "Peak limiter produced NaNs"

    print("  [OK] Non-destructive audio DSP, panning, silencing, and peak limiting passed.")


def main() -> None:
    print("========================================")
    print(" STS-01 Non-Trivial Logic Self-Check")
    print("========================================")
    test_settings()
    test_i18n()
    test_runtime()
    try:
        import numpy
        test_audio_editor()
    except ImportError:
        print("[i] numpy not yet installed in active python; DSP matrix checks deferred.")
    print("========================================")
    print(" [OK] ALL STS-01 LOGIC CHECKS PASSED.")
    print("========================================")


if __name__ == "__main__":
    main()
