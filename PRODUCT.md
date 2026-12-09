# Product

<!-- impeccable:product-schema 1 -->

## Platform
web

## Stack
Flet (Flutter for Python), Python 3.10+, SoundDevice, ONNX Runtime (isolated CUDA / DirectML / CPU), SoundFile, Scipy, FFmpeg

## Users
Intermediate-to-advanced audio engineers, music producers, remixers, and sound designers who require surgical-grade stem separation (Vocals, Drums, Bass, Other, Instrumental) with DAW-grade inspection, non-destructive region editing, and custom mix-down capabilities.

## Product Purpose
STS-01 ("Separate The Stems - 01") is a production-grade, modular audio stem separation workstation. It delivers ultra-high-fidelity stem demixing through hybrid cascaded/parallel pipelines (combining Mel-Band RoFormer and HTDemucs FT ONNX specialists), interactive multi-track waveform analysis, non-destructive bleed silencing, and artifact-free peak-limited audio mastering.

## Positioning
Unlike black-box web separation tools or monolithic command-line scripts, STS-01 provides full local hardware control (zero-collision CUDA/DirectML backend switching, low-VRAM offload, FP16/FP32 precision), visual interactive DAW editing with native hardware-accelerated Skia waveforms and region silence/attenuation, and dual web/native desktop deployment.

## Operating Context
Studio control rooms, laptop production rigs (e.g., 6GB laptop GPUs with memory limits), mastering suites, and batch offline rendering sessions. Operates either locally as a native Flutter desktop application (`--native`) or as a networked studio web server (`--port`).

## Capabilities and Constraints
- Separation Pipelines: Cascaded Hybrid (Mel-Band -> HTDemucs, skipping vocals specialist for 25% compute reduction), Parallel, and Single-Model (Mel-Band only / HTDemucs only).
- Hardware Runtime: Dynamic CUDA / DirectML / CPU Execution Provider routing via isolated `.ort_backends` namespaces; dynamic VRAM offload and session garbage collection.
- Multi-Track Waveform Workstation: Synchronized play/pause, zero-return, seek, per-stem mute/solo, gain (-24dB to +6dB), equal-power stereo pan (-1.0 to +1.0), trim, and fade-in/fade-out envelopes.
- Non-Destructive Region Editing: Silence selection (bleed muting with click-free crossfade), attenuate selection (-6 dB), and one-click raw revert.
- Stem Mixer & Mastering: Export individual stems or mix down checked stems into a single file with true peak limiting (0.99 ceiling).
- Formats: WAV (16, 24, 32-bit float), FLAC (24-bit), MP3 (320 kbps), and OGG Vorbis.
- Localization: Instant EN/VI bilingual switching with industry-standard audio engineering terminology.

## Brand Commitments
- Visual Identity: NASA STS-1 Mission Badge (Space Shuttle Columbia) aesthetic. Deep Space Navy (`#0B0F19`), Orbital Slate (`#111827`), panel borders (`#1E293B`), Columbia Mission Gold (`#F59E0B`, `#D97706`), Re-entry Flame Orange/Crimson (`#EA580C`, `#DC2626`), Titanium White (`#F8FAFC`), and Muted Telemetry Gray (`#94A3B8`).
- Header Badge: Dedicated styled placeholder badge container for `LOGO SLOT (STS-01 PATCH)`.
- Tone: Technical, precise, authoritative, DAW-standard. No patronizing metaphors or consumer fluff.

## Product Principles
1. Zero Monoliths, Single Responsibility: Every module under ~300-350 lines, strictly typed, clean separation between audio ML, signal processing, and NiceGUI presentation.
2. Production Sound Quality First: Equal-power panning, Hann window overlap-add crossfading, brickwall 0.99 limiting to eliminate inter-stem clipping artifacts.
3. Hardware Agnostic & Resource Gentle: Run gracefully on 6GB VRAM laptops without OOM crashes through sequential session offloading and memory arena tuning.
4. Non-Destructive Integrity: Raw separation waveforms are preserved in memory; non-destructive edits apply in real-time or at mixdown without re-running models.

## Accessibility & Inclusion
- High contrast DAW UI meeting WCAG AA standards (≥4.5:1 text contrast).
- Full bilingual support (English and natural Vietnamese technical DAW terminology).
- Clear telemetry indicators, keyboard-accessible transport controls, and unambiguous error states.

