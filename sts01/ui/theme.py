"""NASA STS-1 Mission Badge visual theme and color palette for Flet."""

from __future__ import annotations

from pathlib import Path
import flet as ft

from sts01.i18n.manager import t

# ------------------------------------------------------------------
# Palette constants (Deep Studio Scheme with 5-Color Harmonic Anchors)
# 7195CD (Slate Blue), F5F0E3 (Cream), AA1E22 (Ruby Crimson),
# 3C1417 (Mahogany Accent), E34067 (Coral Rose)
# ------------------------------------------------------------------
NAVY = "#120507"          # Deep Obsidian Mahogany - Main Background
SLATE = "#1E0B0E"         # Dark Maroon Card Surface
BORDER = "#361418"        # Crisp border delimiter
GOLD = "#7195CD"          # Soft Slate Blue (Timeline, Accents, Ticks)
ROSE = "#E34067"          # Coral Rose (Primary Actions, Playhead, Active Highlights)
CRIMSON = "#AA1E22"       # Deep Ruby Red (Mute, Danger, Cancel)
WHITE = "#F5F0E3"         # Cream / Off-white (High Contrast Primary Text)
MUTED = "#B3A4A1"         # Warm Muted Cream (Secondary Labels, Timestamps)
MUTED_DARK = "#48181D"    # Dark Muted Tint
AMBER = "#E34067"
FLAME = "#AA1E22"

# DAW Stem track accent colors - high-contrast distinctive palette
STEM_VOCALS = "#E34067"             # Coral Rose
STEM_INSTRUMENTAL = "#00C49F"       # Electric Teal / Mint
STEM_DRUMS = "#E63946"              # Vibrant Red
STEM_BASS = "#9D4EDD"               # Neon Violet / Purple
STEM_GUITAR = "#FFB703"             # Warm Amber / Golden Yellow
STEM_PIANO = "#48CAE4"              # Bright Sky Cyan
STEM_OTHER = "#A7C957"              # Fresh Apple Lime / Olive

STEM_COLORS: dict[str, str] = {
    "vocals": STEM_VOCALS,
    "instrumental": STEM_INSTRUMENTAL,
    "drums": STEM_DRUMS,
    "bass": STEM_BASS,
    "guitar": STEM_GUITAR,
    "piano": STEM_PIANO,
    "other": STEM_OTHER,
}


def create_flame_bar() -> ft.Container:
    """STS-01 Mission Accent Bar."""
    return ft.Container(
        height=3,
        gradient=ft.LinearGradient(
            begin=ft.Alignment(-1, 0),
            end=ft.Alignment(1, 0),
            colors=[GOLD, ROSE, CRIMSON],
        ),
        shadow=ft.BoxShadow(
            spread_radius=1,
            blur_radius=8,
            color=ft.Colors.with_opacity(0.35, ROSE),
            offset=ft.Offset(0, 2),
        ),
    )


def create_logo_badge(lang: str = "en") -> ft.Container:
    """NASA STS-1 Columbia Mission Badge container."""
    logo_path = Path("assets/logo.png")
    if not logo_path.is_file():
        logo_path = Path(r"E:\.classpython\Sts-1-patch-logo-512.png")

    if logo_path.is_file():
        try:
            import base64
            b64_str = base64.b64encode(logo_path.read_bytes()).decode("ascii")
            content = ft.Image(src=b64_str, width=46, height=46, fit=ft.BoxFit.CONTAIN)
        except Exception:
            content = ft.Image(src="/logo.png", width=46, height=46, fit=ft.BoxFit.CONTAIN)
    else:
        content = ft.Text(
            "STS-01\nPATCH", size=8, weight=ft.FontWeight.BOLD,
            color=GOLD, text_align=ft.TextAlign.CENTER, style=ft.TextStyle(height=1.0),
        )

    return ft.Container(
        width=46, height=46,
        alignment=ft.Alignment(0, 0),
        tooltip=t("badge_tooltip", lang=lang),
        content=content,
    )


def create_telemetry_pill(text: str = "TELEMETRY ONLINE") -> ft.Container:
    """Aerospace status pill with pulsing indicator."""
    return ft.Container(
        bgcolor=NAVY,
        border=ft.Border.all(1, BORDER),
        border_radius=12,
        padding=ft.Padding.symmetric(horizontal=10, vertical=4),
        content=ft.Row(
            spacing=6,
            alignment=ft.MainAxisAlignment.CENTER,
            controls=[
                ft.Container(
                    width=8,
                    height=8,
                    border_radius=4,
                    bgcolor=GOLD,
                    shadow=ft.BoxShadow(blur_radius=6, color=GOLD),
                ),
                ft.Text(text, size=10, weight=ft.FontWeight.W_600, color=GOLD),
            ],
        ),
    )
