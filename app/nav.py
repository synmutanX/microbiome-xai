"""The guided page order and the per-page titles and icons (SPEC_UI M10.1).

The entry file builds the st.navigation list from here on every rerun, and every page calls
next_step_button() with its own filename so the trailing "Next step →" follows the same order.
Titles come from the locale files (app/i18n.t) so they follow the language selector; file names
stay as they are because the AppTest suite switches pages by path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from i18n import t  # noqa: E402

# Guided order: (file name, locale key for the title, material icon).
PAGES: list[tuple[str, str, str]] = [
    ("0_Home.py", "nav.home", ":material/home:"),
    ("2_Data.py", "nav.data", ":material/upload_file:"),
    ("3_Validation.py", "nav.validate", ":material/checklist:"),
    ("4_Global_explanation.py", "nav.global", ":material/public:"),
    ("5_Local_explanation.py", "nav.local", ":material/person_search:"),
    ("6_SHAP_PCA_subgroups.py", "nav.subgroups", ":material/bubble_chart:"),
    ("7_Download.py", "nav.download", ":material/download:"),
    ("8_Glossary.py", "nav.glossary", ":material/book:"),
    ("1_About.py", "nav.about", ":material/info:"),
]


def pages() -> list[st.Page]:
    """The st.Page list for st.navigation, in the guided order; Home is the default page."""
    default = PAGES[0][0]
    return [st.Page(f"pages/{stem}", title=t(title_key), icon=icon, default=stem == default)
            for stem, title_key, icon in PAGES]


def next_step_button(current: str) -> None:
    """The 'Next step →' button at the bottom of a page (nothing on the last page)."""
    stems = [stem for stem, _, _ in PAGES]
    if current not in stems or stems.index(current) + 1 >= len(stems):
        return
    target = stems[stems.index(current) + 1]
    if st.button(t("nav.next"), key=f"next_{current}"):
        st.switch_page(f"pages/{target}")
