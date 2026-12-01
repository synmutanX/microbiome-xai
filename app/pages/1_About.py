"""About page: what the app computes, global vs local explanation, and the citations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from i18n import t  # noqa: E402

st.title(t("about.title"))

st.warning(t("ui.disclaimer"))

st.markdown(t("about.body"))

st.subheader(t("about.citations_h"))
# Citations stay verbatim in every language (scientific references, DOI included).
st.markdown(
    "- Rynazal et al. 2023, *Genome Biology* 24:21, doi:10.1186/s13059-023-02858-4"
    " (the SHAPMAT-style local-explanation analysis this app builds on).\n"
    "- Lundberg, S. M. & Lee, S.-I. (2017). \"A Unified Approach to Interpreting Model Predictions\","
    " NeurIPS 2017 (SHAP)."
)

st.caption(t("about.caption"))
