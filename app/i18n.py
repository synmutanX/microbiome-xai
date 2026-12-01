"""Internationalisation: t(key, **kwargs) returns the string for the current language (SPEC_UI M11).

Locales are flat YAML files under app/locales with identical key sets; English (en.yaml) is the
source of truth and the fallback, so a partially translated locale can never crash the app. The
current language lives in st.session_state["lang"], owned by the sidebar selector in the entry file.
Outside a Streamlit run (unit tests), st.session_state and st.context degrade to None, so t()
falls back to the `lang` argument or English — summary functions stay testable without Streamlit.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import streamlit as st
import yaml

LOCALES_DIR = Path(__file__).resolve().parent / "locales"
LANGUAGES = ("en", "ja", "id")
LANGUAGE_LABELS = {"en": "English", "ja": "日本語", "id": "Bahasa Indonesia"}
DEFAULT_LANG = "en"


@lru_cache(maxsize=1)
def _messages() -> dict[str, dict[str, str]]:
    """{lang: {key: text}} for every locale file present on disk; missing files are skipped."""
    out: dict[str, dict[str, str]] = {}
    for lang in LANGUAGES:
        path = LOCALES_DIR / f"{lang}.yaml"
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            out[lang] = {str(k): str(v) for k, v in data.items()}
    return out


def reload() -> None:
    """Drop the locale cache so freshly written locale files are picked up (used by tests)."""
    _messages.cache_clear()


def browser_lang() -> str:
    """The best supported language from the browser locale, if this streamlit version exposes one."""
    locale = st.context.locale  # streamlit >= 1.37; None in AppTest and bare Python
    if not locale:
        return DEFAULT_LANG
    primary = str(locale).split(",")[0].strip().lower().split("-")[0]
    return primary if primary in LANGUAGES else DEFAULT_LANG


def current_lang() -> str:
    """The session's language; English when there is no script-run context (unit tests, CLI)."""
    lang = st.session_state.get("lang")
    return lang if lang in LANGUAGES else DEFAULT_LANG


def t(key: str, lang: str | None = None, **kwargs) -> str:
    """The string for `key` in the current language, with `{placeholders}` filled from kwargs.

    A key missing from English raises KeyError (a typo in a t() call — the test suite catches
    these); a key missing from another language falls back to the English text.
    """
    lang = lang if lang in LANGUAGES else current_lang()
    messages = _messages()
    text = messages.get(lang, {}).get(key)
    if text is None:
        text = messages[DEFAULT_LANG][key]
    return text.format(**kwargs) if kwargs else text
