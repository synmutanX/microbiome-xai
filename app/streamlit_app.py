"""mbxai web app entry: the shared frame (sidebar + guided navigation) around the pages.

The entry is UI chrome only — it defines the page order with st.navigation (titles and icons in
app/nav.py), the sidebar (language selector, brand, research-use disclaimer, progress through the
guided flow), and runs the selected page. Every statistic comes from mbxai.service / mbxai.local /
mbxai.report; nothing is fitted here.

The language selector is the first sidebar element below the navigation widget; its value lives in
st.session_state["lang"] and every string on every page is chosen through app/i18n.t().
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
import i18n  # noqa: E402
import nav  # noqa: E402
from i18n import t  # noqa: E402

st.set_page_config(page_title="mbxai — held-out microbiome explanations", page_icon=":microscope:",
                   layout="wide")

if "lang" not in st.session_state:
    st.session_state["lang"] = i18n.browser_lang()

with st.sidebar:
    st.selectbox(t("lang.label"), list(i18n.LANGUAGES), format_func=i18n.LANGUAGE_LABELS.get, key="lang")
    st.markdown(t("sidebar.brand"))
    st.markdown(t("sidebar.disclaimer"))
    st.divider()
    # Progress through the guided flow: which steps are done (data loaded / run finished).
    key = common.fingerprint()
    data_done = key is not None and st.session_state.get("cohorts") is not None
    run_done = data_done and any(
        st.session_state.get(name, {}).get("key") == key for name in ("last_local", "validation", "global"))
    st.markdown(f"{'✅' if data_done else '⬜'} {t('sidebar.progress_data')}")
    st.markdown(f"{'✅' if run_done else '⬜'} {t('sidebar.progress_run')}")
    cohorts = common.get_cohorts()
    source = st.session_state.get("data_source")
    if cohorts and source:
        st.caption(t("sidebar.data_info", label=source["label"], n=len(cohorts), m=sum(c.n for c in cohorts)))
    else:
        st.caption(t("sidebar.hint"))

pg = st.navigation(nav.pages())
pg.run()
