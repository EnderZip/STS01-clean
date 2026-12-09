---
name: STS-01 Workstation
description: NASA STS-1 Mission Badge DAW Stem Separation Interface
colors:
  navy: "#0B0F19"
  slate: "#111827"
  border-panel: "#1E293B"
  gold: "#F59E0B"
  amber: "#D97706"
  flame: "#EA580C"
  crimson: "#DC2626"
  white: "#F8FAFC"
  muted: "#94A3B8"
  muted-dark: "#64748B"
  stem-instrumental: "#38BDF8"
  stem-instrumental-dark: "#0284C7"
  stem-drums: "#EF4444"
  stem-bass: "#10B981"
  stem-bass-dark: "#059669"
  stem-other: "#A855F7"
  stem-other-dark: "#7C3AED"
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
  full: "9999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
components:
  button-primary:
    backgroundColor: "{colors.gold}"
    textColor: "{colors.navy}"
    rounded: "{rounded.md}"
    padding: "8px 24px"
  button-secondary:
    backgroundColor: "{colors.border-panel}"
    textColor: "{colors.white}"
    rounded: "{rounded.md}"
    padding: "6px 16px"
---

# Design System: STS-01 ("Separate The Stems - 01")

## Overview
STS-01 is a production-grade audio stem separation workstation styled after the NASA STS-1 Space Shuttle Columbia mission badge. The interface balances high-density DAW controls (equal-power panning, gain trims, silence bleed, multi-track waveforms) with an aerospace telemetry aesthetic.

## Colors
- **Deep Space Navy (`#0B0F19`)**: Primary canvas ground. Minimizes eye fatigue in studio lighting.
- **Orbital Slate (`#111827`)**: Elevated panel surfaces, track strips, and dialog cards.
- **Panel Borders (`#1E293B`)**: Crisp 1px division between track channels and telemetry readouts.
- **Columbia Mission Gold (`#F59E0B`)**: Primary CTA accents, transport status, active stem markers.
- **Re-Entry Flame Orange (`#EA580C`)**: Secondary progress indicators, waveform scrubheads.
- **Crimson (`#DC2626`)**: Critical mutes, emergency stops, peak overload alerts.
- **Titanium White (`#F8FAFC`)**: High-contrast labels (≥4.5:1 contrast against `#111827`).
- **Telemetry Gray (`#94A3B8`)**: Secondary units (dB, Hz, timecodes) and inactive sliders.

## Typography
- System Sans Stack: `-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif`.
- Display / Headers: Heavy bold tracking (0.5px letter-spacing), uppercase telemetry headers.
- Data / Numeric: Tabular numbers for accurate dB levels, pan positions, and timestamps.

## Layout
- Dual view hierarchy: Workstation Tab (multi-track waveform editor, master limiter mixer) and Settings Tab (CUDA/DirectML backend switching, low-VRAM toggles).
- Compact track strips: 72px waveform height with direct region drag-selection and inline mixer controls.

## Elevation & Depth
- 1px hairline borders (`#1E293B`) replace artificial heavy shadows.
- Glow accents reserved for telemetry active states (`box-shadow: 0 0 10px rgba(245, 158, 11, 0.25)`).
- Flame bar gradient beneath header (`linear-gradient(90deg, #F59E0B, #EA580C, #DC2626)`).

## Shapes
- Circular logo badge container: 54px diameter dashed border placeholder for `LOGO SLOT (STS-01 PATCH)`.
- Rounded buttons: 6px radius for DAW utility.

## Components
- **Hardware-Accelerated Multi-Track Waveforms**: Synchronized transport (Play All, Pause All, RTZ), drag-selection region editing on Flet Canvas.
- **Stem Mixer Strips**: Include checkbox, Solo, Mute, Gain dB, Pan, Trim In/Out, Fade In/Out.
- **Brickwall Limiter Card**: Master mixdown with 0.99 ceiling and multi-format export.

## Do's and Don'ts
- **Do**: Maintain high-contrast text ratios (≥4.5:1).
- **Do**: Use aerospace flame orange and Columbia gold sparingly as focal accents.
- **Don't**: Introduce neon gradients, blurry dropshadows, or patronizing consumer metaphors.
- **Don't**: Obscure waveform data with floating overlays.

