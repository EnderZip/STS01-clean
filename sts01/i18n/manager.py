"""Translation lookup manager for STS-01 technical UI."""

from __future__ import annotations

from sts01.config.settings import get_settings
from sts01.i18n.locales import LOCALES

_CURRENT_LANG: str | None = None


def set_language(lang: str) -> None:
    """Set active session language ('en' or 'vi')."""
    global _CURRENT_LANG
    if lang in LOCALES:
        _CURRENT_LANG = lang
        settings = get_settings()
        settings.language = lang  # type: ignore[assignment]


def get_current_language() -> str:
    """Get active language code, falling back to persistent settings or 'en'."""
    global _CURRENT_LANG
    if _CURRENT_LANG is None:
        _CURRENT_LANG = get_settings().language
    return _CURRENT_LANG if _CURRENT_LANG in LOCALES else "en"


def get_translation(key: str, lang: str | None = None) -> str:
    """Lookup translation key in active or specified language dict."""
    active_lang = lang or get_current_language()
    dict_for_lang = LOCALES.get(active_lang, LOCALES["en"])
    if key in dict_for_lang:
        return dict_for_lang[key]
    # Fallback to English
    return LOCALES["en"].get(key, key)


def t(key: str, lang: str | None = None) -> str:
    """Shorthand alias for get_translation."""
    return get_translation(key, lang)

