"""Glossary page: one-line definitions of the terms the app uses, and why each matters here.

The terms, definitions and why-lines live in the locale files (glossary.<slug>.term/.def/.why) so
they follow the language selector; the slugs below are the single list of terms.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import nav  # noqa: E402
from i18n import t  # noqa: E402

# Locale slugs of the glossary terms, in display order.
TERMS = ["shap", "base", "localglobal", "heldout", "lodo", "auroc", "ci", "pca", "loading", "kmeans",
         "silhouette", "ari", "cramers", "prevalence", "abundance"]

st.title(t("glossary.title"))
st.caption(t("glossary.caption"))

for slug in TERMS:
    st.markdown(f"**{t(f'glossary.{slug}.term')}** — {t(f'glossary.{slug}.def')}")
    st.caption(t("glossary.why_prefix", why=t(f"glossary.{slug}.why")))
    st.divider()

nav.next_step_button(Path(__file__).name)
