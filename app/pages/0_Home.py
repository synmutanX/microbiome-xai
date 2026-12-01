"""Home page: what the app is for, the 3-step guided flow, and one-click example/demo loaders."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
import nav  # noqa: E402
from i18n import t  # noqa: E402

st.title(t("home.title"))
st.markdown(t("home.intro"))

st.subheader(t("home.how"))
steps = [
    (":material/upload_file:", t("home.step1_t"), t("home.step1_d")),
    (":material/checklist:", t("home.step2_t"), t("home.step2_d")),
    (":material/insights:", t("home.step3_t"), t("home.step3_d")),
]
cols = st.columns(3)
for col, (icon, title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"{icon} {title}")
        st.caption(desc)

st.divider()
left, right = st.columns([2, 1])
with left:
    st.markdown(t("home.new_here"))
    if st.button(t("home.example_button"), type="primary", use_container_width=True, key="home_example"):
        if common.load_public_example(["qin2014"], common.ROOT / "configs" / "cirrhosis_china.yaml"):
            st.switch_page("pages/2_Data.py")
    st.caption(t("home.example_help"))
with right:
    with st.expander(t("home.demo_expander")):
        if st.button(t("home.demo_button"), key="home_demo"):
            common.load_demo()
            st.switch_page("pages/2_Data.py")
        st.caption(t("home.demo_help"))

st.divider()
cohorts = common.get_cohorts()
if cohorts:
    source = st.session_state.get("data_source") or {}
    st.success(t("home.loaded", label=source.get("label")))
nav.next_step_button(Path(__file__).name)
