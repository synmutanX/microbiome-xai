"""Global explanation page: out-of-fold SHAP importance per cohort and cross-cohort comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
import nav  # noqa: E402
import style  # noqa: E402
import summaries  # noqa: E402
from i18n import t  # noqa: E402

DIRECTION_COLORS = {"higher in case": style.CASE_COLOR, "higher in control": style.CONTROL_COLOR,
                    "unclear": style.UNCLEAR_COLOR}


def _top15_bar(imp: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of the 15 most important taxa, one trace per direction so the legend explains colors."""
    direction_labels = {"higher in case": t("dir.higher_case"), "higher in control": t("dir.higher_control"),
                        "unclear": t("dir.unclear")}
    top = imp.head(15).iloc[::-1]  # reversed so the most important taxon ends up on top
    fig = go.Figure()
    for direction, color in DIRECTION_COLORS.items():
        part = top[top["direction"] == direction]
        if part.empty:
            continue
        fig.add_trace(go.Bar(y=part.index, x=part["mean_abs_shap"], orientation="h",
                             name=direction_labels[direction], marker_color=color))
    fig.update_layout(title=t("glob.chart_title"), barmode="stack",
                      xaxis_title=t("glob.chart_x"),
                      yaxis={"categoryorder": "array", "categoryarray": list(top.index)}, showlegend=True)
    return fig


st.title(t("glob.title"))
st.caption(t("glob.caption"))

cohorts = common.get_cohorts()
if cohorts is None:
    st.info(t("ui.no_data"))
    st.stop()

c_model, c_top_k, c_run = st.columns(3)
with c_model:
    model = st.selectbox(t("ui.model"), ["rf", "lasso"], key="glob_model")
with c_top_k:
    top_k = st.number_input(t("glob.top_k"), min_value=5, max_value=50, value=20, key="glob_top_k")
with c_run:
    run_clicked = st.button(t("glob.run"), key="glob_run")

if run_clicked:
    key = common.fingerprint()
    with st.spinner(t("glob.spinner")):
        result = common.run_global_cached(key=key, model=model, top_k=int(top_k))
    st.session_state["global"] = {"key": key, "result": result, "model": model}

run = st.session_state.get("global")
if run is None or run["key"] != common.fingerprint():
    st.stop()

result = run["result"]
importance = result["importance"]

st.caption(t("ui.shap_space_oof", space=common.output_space(run.get("model", model))))
st.caption(t("glob.mean_caption"))

tabs = st.tabs(list(importance))
for tab, (name, imp) in zip(tabs, importance.items()):
    with tab:
        m_name, m_shap = st.columns(2)
        m_name.metric(t("glob.top_taxon"), str(imp.index[0]))
        m_shap.metric(t("glob.mean_shap"), style.fmt_dec2(float(imp.iloc[0]["mean_abs_shap"])))
        st.markdown(summaries.global_summary(name, [str(t) for t in imp.index[:3]]))
        with st.expander(t("ui.show_table")):
            st.dataframe(imp, use_container_width=True)
        st.plotly_chart(_top15_bar(imp), use_container_width=True)
        common.how_to_read("importance")

comp = result["comparison"]
if comp is not None:
    st.subheader(t("glob.comp_h"))
    pairs = pd.DataFrame(comp["pairs"])
    for col in pairs.columns:
        if col.endswith("_overlap") or col == "overlap_same_direction":
            pairs[col] = pairs[col].apply(lambda items: ", ".join(str(t) for t in items))
    with st.expander(t("ui.show_table")):
        st.dataframe(pairs, use_container_width=True, hide_index=True)
        st.caption(t("glob.comp_caption"))

nav.next_step_button(Path(__file__).name)
