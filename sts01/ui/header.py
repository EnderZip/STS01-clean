"""Header component with NASA STS-1 Mission Badge and language toggle for Flet."""

from __future__ import annotations

from typing import Callable

import flet as ft

from sts01.i18n.manager import t
from sts01.ui.theme import (
    BORDER,
    GOLD,
    MUTED,
    NAVY,
    ROSE,
    SLATE,
    WHITE,
    create_logo_badge,
)


def create_header(
    current_lang: str,
    on_lang_toggle: Callable[[], None],
    is_web: bool = False,
) -> ft.Container:
    """Construct desktop top mission bar with branding, mode badge, and language switcher."""

    logo = create_logo_badge(lang=current_lang)
    sub_text = t("header_subtitle", lang=current_lang)
    title_block = ft.Column(
        spacing=0,
        controls=[
            ft.Text("STS-01", size=16, weight=ft.FontWeight.W_900, color=WHITE),
            ft.Text(
                sub_text,
                size=8,
                weight=ft.FontWeight.W_600,
                color=MUTED,
                style=ft.TextStyle(letter_spacing=0.8),
            ),
        ],
    )

    mode_text = t("mode_server", lang=current_lang) if is_web else t("mode_native", lang=current_lang)
    mode_color = GOLD if is_web else ROSE
    mode_badge = ft.Container(
        bgcolor=ft.Colors.with_opacity(0.12, mode_color),
        border=ft.Border.all(1, ft.Colors.with_opacity(0.45, mode_color)),
        border_radius=12,
        padding=ft.Padding.symmetric(horizontal=10, vertical=3),
        content=ft.Row(
            spacing=5,
            alignment=ft.MainAxisAlignment.CENTER,
            controls=[
                ft.Icon(
                    ft.Icons.CLOUD_DONE_ROUNDED if is_web else ft.Icons.DESKTOP_WINDOWS_ROUNDED,
                    size=13,
                    color=mode_color,
                ),
                ft.Text(mode_text, size=9, weight=ft.FontWeight.BOLD, color=mode_color),
            ],
        ),
        tooltip=t("mode_server_tooltip", lang=current_lang) if is_web else t("mode_native_tooltip", lang=current_lang),
    )

    lang_btn = ft.OutlinedButton(
        content=ft.Row(
            spacing=4, alignment=ft.MainAxisAlignment.CENTER,
            controls=[
                ft.Icon(ft.Icons.LANGUAGE, size=15, color=GOLD),
                ft.Text("VI" if current_lang == "vi" else "EN", size=10, weight=ft.FontWeight.BOLD, color=GOLD),
            ],
        ),
        height=26,
        style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=8)),
        tooltip=t("switch_language_tooltip", lang=current_lang),
        on_click=lambda _: on_lang_toggle(),
    )

    top_row = ft.Row(
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
        controls=[
            ft.Row(spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER, controls=[logo, title_block]),
            ft.Row(spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER, controls=[mode_badge, lang_btn]),
        ],
    )

    return ft.Container(
        bgcolor=NAVY,
        padding=ft.Padding.symmetric(horizontal=10, vertical=8),
        border=ft.Border.only(bottom=ft.BorderSide(1, BORDER)),
        content=top_row,
    )
