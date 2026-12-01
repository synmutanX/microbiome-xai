"""Local explanation page: why THIS subject got its prediction, via a held-out SHAP waterfall."""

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

from mbxai.io import Cohort  # noqa: E402
from mbxai.local import LocalResult, waterfall_frame  # noqa: E402


def _filtered_ids(result: LocalResult, correct: pd.Series, picked_cohorts: list[str], true_sel: str,
                  pred_sel: str) -> list[str]:
    """Sample ids passing all active filters: cohort selection, true label and prediction correctness."""
    ids: list[str] = []
    for sid in result.prob.index:
        if str(result.cohort.loc[sid]) not in picked_cohorts:
            continue
        y = int(result.y.loc[sid])
        if true_sel == "cases" and y != 1:
            continue
        if true_sel == "controls" and y != 0:
            continue
        if pred_sel == "correct" and not bool(correct.loc[sid]):
            continue
        if pred_sel == "incorrect" and bool(correct.loc[sid]):
            continue
        ids.append(str(sid))
    return ids

# Internal filter values (compared in _filtered_ids) -> locale keys for their display labels.
# Internal filter values (compared in _filtered_ids) -> locale keys; the selectboxes show the
# translated labels as their values and _internal_choice maps a label back to the internal value.
_TRUE_KEYS = {"all": "loc.all", "cases": "loc.cases", "controls": "loc.controls"}
_PRED_KEYS = {"all": "loc.all", "correct": "loc.correct", "incorrect": "loc.incorrect"}


def _internal_choice(display: str, keys: dict[str, str]) -> str:
    """The internal filter value behind a translated selectbox label."""
    for internal, key in keys.items():
        if t(key) == display:
            return internal
    return display


def _default_subject_index(ids: list[str], result: LocalResult, correct: pd.Series) -> int:
    """Index of the previously chosen subject, else the best correct case (CLI rule), else 0."""
    prev = st.session_state.get("loc_subject")
    if prev is not None and prev not in ids:
        st.session_state.pop("loc_subject", None)  # stale selection: let the default take over
    if prev in ids:
        return ids.index(prev)
    best_cases = [s for s in ids if bool(correct.loc[s]) and int(result.y.loc[s]) == 1]
    if best_cases:
        return ids.index(str(result.prob.loc[best_cases].idxmax()))
    return 0


def _waterfall_figure(result: LocalResult, sid: str, top_n: int = 10) -> go.Figure:
    """Plotly waterfall for one subject: base value, per-taxon SHAP steps, model output as total."""
    wf = waterfall_frame(result, sid, top_n=top_n)
    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=["absolute"] + ["relative"] * len(wf) + ["total"],
        y=[t("loc.base_value")] + list(wf["taxon"]) + [t("loc.model_output")],
        x=[wf.attrs["base_value"]] + list(wf["shap"]) + [0],
        increasing={"marker": {"color": style.CASE_COLOR}},
        decreasing={"marker": {"color": style.CONTROL_COLOR}},
        totals={"marker": {"color": style.INK_COLOR}},
    ))
    fig.update_layout(title=t("loc.chart_title", subject=sid), xaxis_title=result.output_space,
                      height=max(320, 30 * (len(wf) + 2)), margin=dict(t=42, b=10))
    return fig


def _true_label(cohorts: list[Cohort], result: LocalResult, sid: str) -> str:
    """The owning cohort object's own case/control label for a subject's true class."""
    c = next((x for x in cohorts if x.name == str(result.cohort.loc[sid])), None)
    if c is None:
        return "case" if int(result.y.loc[sid]) == 1 else "control"
    return c.case_label if int(result.y.loc[sid]) == 1 else c.control_label


def _case_label(cohorts: list[Cohort], result: LocalResult, sid: str) -> str:
    """The owning cohort object's own label for the case class (the summary's predicted class)."""
    c = next((x for x in cohorts if x.name == str(result.cohort.loc[sid])), None)
    return c.case_label if c is not None else "case"


cohorts = common.get_cohorts()
if cohorts is None:
    st.info(t("ui.no_data"))
    st.stop()

st.title(t("loc.title"))
st.markdown(t("loc.intro"))

c_model, c_scheme, c_k, c_trees = st.columns(4)
with c_model:
    model = st.selectbox(t("ui.model"), ["rf", "lasso"], key="loc_model")
with c_scheme:
    scheme = st.selectbox(t("loc.scheme"), ["auto", "lodo", "oof"], key="loc_scheme")
with c_k:
    k = st.number_input(t("loc.k"), 2, 8, 4, key="loc_k")
with c_trees:
    trees = st.number_input(t("loc.trees"), min_value=50, max_value=1000, value=300, step=50,
                            key="loc_n_estimators", help=t("loc.trees_help"))
# the middle column is wider: the correctly-predicted checkbox label is long in ID/JA too
c_splits, c_correct, c_explainer = st.columns([1, 1.9, 1.3])
with c_splits:
    splits = st.number_input(t("loc.splits"), 2, 10, 5, key="loc_splits")
with c_correct:
    correct_only = st.checkbox(t("loc.correct_only"), value=True, key="loc_correct_only",
                               help=t("loc.correct_help"))
with c_explainer:
    explainer = st.selectbox(t("loc.explainer"), ["path_dependent", "interventional"], key="loc_explainer",
                             help=t("loc.explainer_help"))

if st.button(t("loc.run"), key="loc_run"):
    params = {"model": model, "scheme": scheme, "n_splits": int(splits), "seed": 42, "k": int(k),
              "top_n": 10, "n_boot": 50, "correct_only": bool(correct_only), "n_estimators": int(trees),
              "explainer": explainer}
    key = common.fingerprint()
    with st.spinner(t("loc.spinner")):
        common.run_local_cached(key=key, **params)
    st.session_state["last_local"] = {"key": key, "params": params}
    st.rerun()

run = st.session_state.get("last_local")
if not run or run["key"] != common.fingerprint():
    st.info(t("loc.no_run"))
    st.stop()
with st.spinner(t("ui.spinner_loading_run")):
    local = common.run_local_cached(key=run["key"], **run["params"])
result: LocalResult = local["result"]
correct: pd.Series = local["correct"]

c_coh, c_true, c_pred, c_sub = st.columns(4)
with c_coh:
    cohort_names = sorted({str(v) for v in result.cohort.unique()})
    picked = st.multiselect(t("loc.cohort"), options=cohort_names, default=cohort_names, key="loc_cohorts")
with c_true:
    true_sel = st.selectbox(t("loc.true_label"), [t(k) for k in _TRUE_KEYS.values()], key="loc_true_label")
    pred_sel = st.selectbox(t("loc.pred"), [t(k) for k in _PRED_KEYS.values()], key="loc_pred")
ids = _filtered_ids(result, correct, picked, _internal_choice(true_sel, _TRUE_KEYS),
                    _internal_choice(pred_sel, _PRED_KEYS))
if not ids:
    st.warning(t("loc.no_match"))
    st.stop()
with c_sub:
    sid = st.selectbox(t("loc.subject"), ids, index=_default_subject_index(ids, result, correct),
                       key="loc_subject")

top_n = st.number_input(t("loc.top_n"), min_value=5, max_value=30, value=10, key="loc_top_n",
                        help=t("loc.top_n_help"))

# plain-language summary first, then the numbers (SPEC_UI M10.5)
wf = waterfall_frame(result, sid, top_n=int(top_n))
# the pooled "other N taxa" row is not a real taxon — keep it out of the plain-language sentence
named = wf[~wf["taxon"].str.match(r"other \d+ taxa$")]
up = named[named["shap"] > 0].sort_values("shap", ascending=False)["taxon"].head(3).tolist()
down = named[named["shap"] < 0].sort_values("shap")["taxon"].head(3).tolist()
st.markdown(summaries.local_summary(sid, float(result.prob.loc[sid]), _case_label(cohorts, result, sid),
                                    up, down))

c_prob, c_true_lab, c_fold, c_cohort = st.columns(4)
c_prob.metric(t("loc.metric_prob"), style.fmt_pct(float(result.prob.loc[sid])))
c_true_lab.metric(t("loc.metric_true"), _true_label(cohorts, result, sid))
c_fold.metric(t("loc.metric_fold"), str(result.fold.loc[sid]))
c_cohort.metric(t("loc.metric_cohort"), str(result.cohort.loc[sid]))

st.caption(t("ui.shap_space_held", space=result.output_space))

st.plotly_chart(_waterfall_figure(result, sid, top_n=int(top_n)), use_container_width=True)
common.how_to_read("waterfall")
with st.expander(t("loc.show_table")):
    tbl = wf.copy().rename(columns={"abundance": "abundance [%]"})
    tbl["abundance [%]"] = (tbl["abundance [%]"] * 100).round(4)
    st.dataframe(tbl[["taxon", "abundance [%]", "shap", "cumulative"]], use_container_width=True)

prev2 = st.session_state.get("loc_subject2")
if prev2 is not None and prev2 not in ids:
    st.session_state.pop("loc_subject2", None)  # stale comparison: reset to "(none)"
other = st.selectbox(t("loc.compare"), [None] + ids, index=0, key="loc_subject2")
if other is not None:
    left, right = st.columns(2)
    with left:
        st.plotly_chart(_waterfall_figure(result, sid, top_n=int(top_n)), use_container_width=True)
        st.caption(t("loc.compare_prob", prob=style.fmt_pct(float(result.prob.loc[sid]))))
    with right:
        st.plotly_chart(_waterfall_figure(result, str(other), top_n=int(top_n)), use_container_width=True)
        st.caption(t("loc.compare_prob", prob=style.fmt_pct(float(result.prob.loc[other]))))

nav.next_step_button(Path(__file__).name)
