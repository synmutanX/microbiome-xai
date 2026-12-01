"""SHAP-PCA subgroups: abundance vs SHAP PCA side by side, loading arrows, elbow and case re-clustering.

Visual constants come from app/style.py (colourblind-safe case/control pair + marker shapes) so
this page cannot drift from the other charts. Loading-arrow labels are placed with a deterministic
collision-avoiding pass: at most one label per arrow tip, pushed radially outward until it clears
the labels already placed, and dropped to hover-only when it cannot (the M10 fix for labels
stacking at the centre of the panels).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from mbxai.io import Cohort
from mbxai.local import LocalResult, PCAResult

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
import nav  # noqa: E402
import style  # noqa: E402
import summaries  # noqa: E402
from i18n import t  # noqa: E402

CASE_COLOR, CONTROL_COLOR, NEUTRAL_COLOR = style.CASE_COLOR, style.CONTROL_COLOR, style.NEUTRAL_COLOR
INK_COLOR, CLUSTER_PALETTE = style.INK_COLOR, style.CLUSTER_PALETTE

ColourPlan = tuple[pd.Series | None, pd.Series | None, dict[str, str], set[str]]

# Radial pushes (multiples of the arrow tip) tried, in order, before a label is dropped.
_PUSH_LADDER = (1.15, 1.30, 1.50, 1.75, 2.05)


def _cycle(palette: list[str], labels: list[str]) -> dict[str, str]:
    """One colour per label, cycling through `palette` when there are more labels than colours."""
    return {lab: palette[i % len(palette)] for i, lab in enumerate(labels)}


def _short_taxon(name: str) -> str:
    """Short annotation label: the last `s__` token of the lineage if present, else the last 24 characters."""
    tokens = [tok.strip() for tok in str(name).replace("|", ";").split(";")]
    species = [tok for tok in tokens if tok.startswith("s__")]
    return species[-1] if species else str(name)[-24:]


def _axis_limit(*matrices: pd.DataFrame) -> float:
    """Symmetric axis limit for one PCA panel: 1.1x the largest absolute score (arrow tips stay inside)."""
    span = max(float(np.abs(m.to_numpy()).max()) for m in matrices)
    return 1.1 * span if span > 0 else 1.0


def _label_values(result: LocalResult, cohorts: list[Cohort],
                  score_index: pd.Index) -> tuple[pd.Series, dict[str, str]]:
    """Per-sample case/control label using each cohort's own wording, plus a colour per label."""
    label_of: dict[tuple[str, int], str] = {}
    colour_of: dict[str, str] = {}
    for c in cohorts:
        label_of[(c.name, 1)] = c.case_label
        label_of[(c.name, 0)] = c.control_label
        colour_of.setdefault(c.case_label, CASE_COLOR)
        colour_of.setdefault(c.control_label, CONTROL_COLOR)
    values = pd.Series([label_of[(str(result.cohort.loc[i]), int(result.y.loc[i]))] for i in score_index],
                       index=score_index)
    return values, colour_of


def _cluster_values(clusters: pd.Series,
                    score_index: pd.Index) -> tuple[pd.Series, dict[str, str], set[str]]:
    """Case points as "cluster i" categories, controls as grey "control"; only clusters get a legend entry."""
    names = {int(c): t("pca.cluster_label", i=int(c)) for c in sorted(clusters.unique())}
    values = pd.Series([names[int(clusters.loc[i])] if i in clusters.index else t("pca.control_label")
                       for i in score_index],
                       index=score_index)
    colour_of = {names[k]: CLUSTER_PALETTE[j % len(CLUSTER_PALETTE)] for j, k in enumerate(sorted(names))}
    colour_of[t("pca.control_label")] = NEUTRAL_COLOR
    return values, colour_of, set(names.values())


def _meta_values(meta: pd.DataFrame, col: str, score_index: pd.Index) -> pd.Series:
    """Metadata column as string categories with NaN mapped to "missing", aligned to the PCA rows."""
    raw = meta.reindex(score_index)[col] if col in meta.columns else pd.Series(pd.NA, index=score_index)
    return raw.map(lambda v: t("pca.missing_label") if pd.isna(v) else str(v))


def _colour_mode(colour_by: str, result: LocalResult, cohorts: list[Cohort], meta: pd.DataFrame,
                 meta_cols: list[str], clusters: pd.Series, score_index: pd.Index) -> ColourPlan:
    """Colour plan for the PCA points: (continuous series, categorical series, colour map, legend names)."""
    if colour_by == "predicted probability":
        return result.prob.reindex(score_index), None, {}, set()
    if colour_by == "true label":
        values, colour_of = _label_values(result, cohorts, score_index)
    elif colour_by == "cohort":
        values = result.cohort.reindex(score_index).astype(str)
        colour_of = _cycle(CLUSTER_PALETTE, sorted(values.unique()))
    elif colour_by == "cluster":
        values, colour_of, legend = _cluster_values(clusters, score_index)
        return None, values, colour_of, legend
    elif colour_by in meta_cols:
        values = _meta_values(meta, colour_by, score_index)
        colour_of = _cycle(CLUSTER_PALETTE, sorted(values.unique()))
    else:
        raise ValueError(f"unknown colour mode '{colour_by}'")
    return None, values, colour_of, set(values.unique())


# Internal colour-mode values (compared in _colour_mode) -> locale keys. The selectbox shows the
# translated labels as its values; _internal_colour maps a label back to the internal value (no
# format_func: it runs outside the script context in AppTest state replay, where t() would fall
# back to English and break the widget).
_COLOUR_KEYS = {"true label": "pca.col_true", "predicted probability": "pca.col_prob",
                "cohort": "pca.col_cohort", "cluster": "pca.col_cluster"}


def _internal_colour(display: str) -> str:
    """The internal colour-mode value behind a translated option (metadata columns pass through)."""
    for internal, key in _COLOUR_KEYS.items():
        if t(key) == display:
            return internal
    return display


def _add_points(fig: go.Figure, col: int, pcr: PCAResult, continuous: pd.Series | None,
                values: pd.Series | None, colour_of: dict[str, str], legend_names: set[str],
                show_legend: bool) -> None:
    """One scatter panel: traces per category (legend in the left panel only) or one continuous trace.

    Marker shapes follow the chart colours (style.marker_for_color), so cases and controls differ in
    shape as well as colour and remain separable without colour vision.
    """
    xs, ys = pcr.scores.iloc[:, 0], pcr.scores.iloc[:, 1]
    if continuous is not None:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", showlegend=False,
                                 marker={"color": continuous, "colorscale": "Viridis", "cmin": 0.0, "cmax": 1.0,
                                         "showscale": show_legend,
                                         "colorbar": {"title": {"text": t("chart.p_case"), "side": "right"}}}),
                      row=1, col=col)
        return
    for name in values.unique():
        label = str(name)
        mask = values == name
        fig.add_trace(go.Scatter(x=xs[mask], y=ys[mask], mode="markers", name=label, legendgroup=label,
                                 showlegend=show_legend and label in legend_names,
                                 marker={"color": colour_of[label], "size": 7, "opacity": 0.85,
                                         "symbol": style.marker_for_color(colour_of[label])}),
                      row=1, col=col)


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Axis-aligned box overlap test: (xmin, xmax, ymin, ymax)."""
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def _label_positions(tips: list[tuple[float, float]], n_chars: list[int],
                     lim: float) -> list[tuple[float, float] | None]:
    """Collision-avoiding label anchors for the top-N arrow tips (the M10 overlap fix).

    Each label starts 15% past its tip and is pushed radially outward along the ladder in
    _PUSH_LADDER until its approximate text box no longer overlaps a label already placed;
    labels that never clear are dropped — their taxon stays readable on the hover marker.
    Text boxes are estimated from character counts in data units (deterministic, cheap).
    """
    unit = 2.0 * lim / 440.0  # data units per pixel, assuming a ~440px panel showing 2*lim
    half_h = 7.5 * unit
    placed: list[tuple[float, float, float, float]] = []
    out: list[tuple[float, float] | None] = []
    for (x, y), n in zip(tips, n_chars):
        half_w = (2.5 * n + 4.0) * unit
        chosen: tuple[float, float] | None = None
        for push in _PUSH_LADDER:
            cx, cy = push * x, push * y
            box = (cx - half_w, cx + half_w, cy - half_h, cy + half_h)
            if not any(_boxes_overlap(box, other) for other in placed):
                chosen = (cx, cy)
                placed.append(box)
                break
        out.append(chosen)
    return out


def _add_arrows(fig: go.Figure, col: int, pcr: PCAResult, n_arrows: int, lim: float) -> None:
    """Arrows from the origin to the top-N loadings (|PC1| + |PC2|), scaled into the panel, plus a
    hoverable tip marker per loading and a collision-avoiding label per arrow (hover-only when
    a label cannot be placed without overlap)."""
    if n_arrows <= 0:
        return
    load = pcr.loadings.iloc[:, :2]
    span = float(load.abs().to_numpy().max())
    if span <= 0:
        return
    scale = 0.4 * lim / span
    xref, yref = ("x", "y") if col == 1 else ("x2", "y2")
    top = (load.assign(rank=load.iloc[:, 0].abs() + load.iloc[:, 1].abs())
           .sort_values("rank", ascending=False).head(n_arrows))
    fig.add_trace(go.Scatter(
        x=top.iloc[:, 0] * scale, y=top.iloc[:, 1] * scale, mode="markers", showlegend=False,
        hoverinfo="text",
        text=[f"{_short_taxon(name)} (PC1 {row.iloc[0]:+.2f}, PC2 {row.iloc[1]:+.2f})"
              for name, row in top.iterrows()],
        marker={"size": 7, "symbol": "x", "color": INK_COLOR, "opacity": 0.6}), row=1, col=col)
    tips = [(float(row.iloc[0]) * scale, float(row.iloc[1]) * scale) for _, row in top.iterrows()]
    labels = [_short_taxon(name) for name in top.index]
    for (tip, label, pos) in zip(tips, labels, _label_positions(tips, [len(lab) for lab in labels], lim)):
        # tail at the DATA origin (axref/ayref make ax/ay data coords, not pixel offsets); the text
        # sits at its collision-free position past the tip, or is dropped to hover-only
        if pos is None:
            fig.add_annotation(x=1.15 * tip[0], y=1.15 * tip[1], ax=0, ay=0, axref=xref, ayref=yref,
                               xref=xref, yref=yref, showarrow=True, arrowhead=2, arrowcolor=INK_COLOR,
                               text="", font={"size": 9})
        else:
            fig.add_annotation(x=pos[0], y=pos[1], ax=0, ay=0, axref=xref, ayref=yref,
                               xref=xref, yref=yref, showarrow=True, arrowhead=2, arrowcolor=INK_COLOR,
                               text=label, font={"size": 9})


def _elbow_figure(elbow: pd.DataFrame) -> go.Figure:
    """Inertia (left axis) and silhouette (right axis, undefined at k = 1) for each candidate k."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(elbow.index), y=elbow["inertia"], mode="lines+markers", name=t("pca.inertia"),
                             marker={"color": CLUSTER_PALETTE[0]}))
    fig.add_trace(go.Scatter(x=list(elbow.index), y=elbow["silhouette"], mode="lines+markers", name=t("pca.silhouette"),
                             yaxis="y2", marker={"color": CLUSTER_PALETTE[1]}))
    fig.update_layout(xaxis={"title": "k", "dtick": 1}, yaxis={"title": t("pca.inertia")},
                      yaxis2={"overlaying": "y", "side": "right", "title": t("pca.silhouette_axis")},
                      height=380, legend={"orientation": "h"})
    return fig


def _cluster_figure(scores: pd.DataFrame, clusters: pd.Series, k: int, lim: float) -> go.Figure:
    """Dedicated SHAP-PCA scatter of the re-clustered case subgroups; controls are grey background points."""
    values, colour_of, legend_names = _cluster_values(clusters, scores.index)
    fig = go.Figure()
    for name in values.unique():
        label = str(name)
        mask = values == name
        fig.add_trace(go.Scatter(x=scores.iloc[:, 0][mask], y=scores.iloc[:, 1][mask], mode="markers",
                                 name=label, legendgroup=label, showlegend=label in legend_names,
                                 marker={"color": colour_of[label], "size": 8, "opacity": 0.85,
                                         "symbol": style.marker_for_color(colour_of[label])}))
    fig.update_layout(title=t("pca.cluster_chart_title", k=k),
                      xaxis={"title": "PC1", "range": [-lim, lim]},
                      yaxis={"title": "PC2", "range": [-lim, lim]}, height=460)
    return fig


def _pca_pair_figure(apca: PCAResult, spca: PCAResult, plan: ColourPlan, n_arrows: int,
                     colour_by: str, titles: list[str]) -> go.Figure:
    """The side-by-side abundance/SHAP PCA figure: per-panel axis limits, coloured points, loading arrows."""
    continuous, values, colour_of, legend_names = plan
    lim_abun, lim_shap = _axis_limit(apca.scores), _axis_limit(spca.scores)
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles)
    _add_points(fig, 1, apca, continuous, values, colour_of, legend_names, show_legend=True)
    _add_points(fig, 2, spca, continuous, values, colour_of, legend_names, show_legend=False)
    fig.update_xaxes(range=[-lim_abun, lim_abun], row=1, col=1)
    fig.update_yaxes(range=[-lim_abun, lim_abun], row=1, col=1)
    fig.update_xaxes(range=[-lim_shap, lim_shap], row=1, col=2)
    fig.update_yaxes(range=[-lim_shap, lim_shap], row=1, col=2)
    fig.update_xaxes(title_text=f"PC1 ({apca.explained_variance_ratio[0]:.0%})", row=1, col=1)
    fig.update_yaxes(title_text=f"PC2 ({apca.explained_variance_ratio[1]:.0%})", row=1, col=1)
    fig.update_xaxes(title_text=f"PC1 ({spca.explained_variance_ratio[0]:.0%})", row=1, col=2)
    fig.update_yaxes(title_text=f"PC2 ({spca.explained_variance_ratio[1]:.0%})", row=1, col=2)
    _add_arrows(fig, 1, apca, n_arrows, lim_abun)
    _add_arrows(fig, 2, spca, n_arrows, lim_shap)
    fig.update_layout(height=470, legend={"title": {"text": colour_by}})
    return fig


def _stability_text(stab: dict) -> str:
    """The bootstrap-stability sentence under a cluster summary."""
    return t("pca.stability_text", n_boot=stab["n_boot"], mean=style.fmt_dec2(stab["mean_ari"]),
             min=style.fmt_dec2(stab["min_ari"]))


cohorts = common.get_cohorts()
if cohorts is None:
    st.info(t("ui.no_data"))
    st.stop()

run = st.session_state.get("last_local")
if run is None or run["key"] != common.fingerprint():
    st.info(t("ui.no_run"))
    st.stop()

with st.spinner(t("ui.spinner_loading_run")):
    local = common.run_local_cached(key=run["key"], **run["params"])
result: LocalResult = local["result"]

st.title(t("pca.title"))
st.caption(t("pca.caption"))
st.caption(t("ui.shap_space_short", space=result.output_space))

st.header(t("pca.transfer_h"))
transfer = local["transfer"]
m_pool, m_fold, m_conf = st.columns(3)
m_pool.metric(t("pca.metric_pooled"), style.fmt_dec2(transfer["pooled_auc"]))
m_fold.metric(t("pca.metric_min_fold"), style.fmt_dec2(transfer["min_fold_auc"]))
conf = local["cluster_confounding"] if local["cluster_confounding"] is not None else {}
if conf.get("cramers_v") is not None:
    m_conf.metric(t("pca.metric_cramers"), style.fmt_dec2(conf["cramers_v"]))
st.markdown(summaries.transfer_summary(transfer["pooled_auc"], transfer["min_fold_auc"], bool(transfer["warn"])))
if transfer["warn"]:
    # the original M7 warning stays visible; the plain-language verdict is the markdown above
    st.warning(local["transfer"]["message"] + t("pca.warn_suffix"))
with st.expander(t("pca.show_diag")):
    st.caption(t("pca.diag_caption"))
    st.dataframe(local["fold_metrics"], use_container_width=True)
    st.dataframe(local["cohort_metrics"], use_container_width=True)

per_cohort_mode = st.toggle(t("pca.per_cohort"), value=False, key="pca_per_cohort",
                            help=t("pca.per_cohort_help"))
if per_cohort_mode:
    with st.spinner(t("pca.spinner_per_cohort")):
        local = common.run_local_cached(key=run["key"], **dict(run["params"], per_cohort=True))
    st.caption(t("pca.per_cohort_note"))
elif local["cluster_confounding"] is not None:
    if conf.get("confounded"):
        st.warning(t("pca.confound_warn", reason=conf["reason"]))
        st.markdown(summaries.confounding_summary(float(conf["cramers_v"])))
        if (st.session_state.get("data_source") or {}).get("kind") == "demo":
            st.info(t("pca.demo_note"))
            st.button(t("pca.demo_switch"), key="demo_per_cohort",
                      on_click=lambda: st.session_state.update({"pca_per_cohort": True}))
    with st.expander(t("pca.show_crosstab")):
        st.dataframe(conf["crosstab"], use_container_width=True)
        st.caption(t("pca.crosstab_caption"))

meta = pd.concat([c.meta for c in cohorts])
meta_cols = sorted(set(meta.columns)) if not meta.empty else []
options = [t(key) for key in _COLOUR_KEYS.values()] + meta_cols
if st.session_state.get("pca_colour") not in options:
    st.session_state["pca_colour"] = options[0]  # stale value (e.g. other language or other data)

rc_state = st.session_state.get("reclustered")
fresh = (rc_state is not None and rc_state["key"] == run["key"]
         and bool(rc_state.get("per_cohort", False)) == per_cohort_mode)

if per_cohort_mode:
    runs: dict = local["per_cohort_runs"]
    names = sorted(runs)
    colour_by = st.selectbox(t("pca.colour_by"), options, key="pca_colour")
    n_arrows = st.number_input(t("pca.arrows"), min_value=0, max_value=20, value=5, key="pca_arrows")
    for name, tab in zip(names, st.tabs(names)):
        with tab:
            crun = runs[name]
            shown = rc_state["runs"][name] if fresh else crun
            clusters = shown["clusters"]
            c_spca, c_apca = crun["shap_pca"], crun["abundance_pca"]
            lim_shap = _axis_limit(c_spca.scores)
            plan = _colour_mode(_internal_colour(colour_by), result, cohorts, meta, meta_cols, clusters,
                                c_spca.scores.index)
            fig = _pca_pair_figure(c_apca, c_spca, plan, int(n_arrows), colour_by,
                                   [t("pca.chart_abun_cohort", name=name), t("pca.chart_shap_cohort", name=name)])
            st.plotly_chart(fig, use_container_width=True)
            common.how_to_read("pca")
            st.plotly_chart(_elbow_figure(crun["elbow"]), use_container_width=True)
            common.how_to_read("elbow")
            k_used = int(rc_state["k"]) if fresh else int(run["params"]["k"])
            st.plotly_chart(_cluster_figure(c_spca.scores, clusters, k_used, lim_shap), use_container_width=True)
            common.how_to_read("clusters")
            st.markdown(_stability_text(shown["cluster_stability"]))
            with st.expander(t("ui.show_table")):
                st.dataframe(shown["cluster_summary"], use_container_width=True)
    kk = st.slider(t("pca.k"), 2, 8, int(run["params"]["k"]), key="pca_k")
    if st.button(t("pca.recluster_all"), key="pca_cluster"):
        p = run["params"]
        with st.spinner(t("pca.spinner_recluster_all")):
            runs_new = common.recluster_cached(key=run["key"], model=p["model"], scheme=p["scheme"],
                                               n_splits=p["n_splits"], seed=p["seed"],
                                               correct_only=p["correct_only"], k=int(kk), run_k=int(p["k"]),
                                               top_n=p["top_n"], n_estimators=p["n_estimators"],
                                               explainer=p.get("explainer", "path_dependent"), per_cohort=True)
        st.session_state["reclustered"] = {"key": run["key"], "per_cohort": True, "k": int(kk),
                                           "runs": runs_new}
        st.rerun()
else:
    spca, apca = local["shap_pca"], local["abundance_pca"]
    clusters = rc_state["clusters"] if fresh else local["clusters"]
    st.header(t("pca.pca_h"))
    colour_by = st.selectbox(t("pca.colour_by"), options, key="pca_colour")
    n_arrows = st.number_input(t("pca.arrows"), min_value=0, max_value=20, value=5, key="pca_arrows")
    lim_shap = _axis_limit(spca.scores)
    plan = _colour_mode(_internal_colour(colour_by), result, cohorts, meta, meta_cols, clusters,
                        spca.scores.index)
    st.plotly_chart(_pca_pair_figure(apca, spca, plan, int(n_arrows), colour_by,
                                     [t("pca.chart_abun"), t("pca.chart_shap")]),
                    use_container_width=True)
    common.how_to_read("pca")

    st.header(t("pca.k_h"))
    st.plotly_chart(_elbow_figure(local["elbow"]), use_container_width=True)
    common.how_to_read("elbow")
    st.caption(t("pca.elbow_caption"))

    st.header(t("pca.subgroups_h"))
    kk = st.slider(t("pca.k"), 2, 8, int(run["params"]["k"]), key="pca_k")
    if st.button(t("pca.recluster"), key="pca_cluster"):
        p = run["params"]
        with st.spinner(t("pca.spinner_recluster")):
            rc_new = common.recluster_cached(key=run["key"], model=p["model"], scheme=p["scheme"],
                                             n_splits=p["n_splits"], seed=p["seed"],
                                             correct_only=p["correct_only"], k=int(kk), run_k=int(p["k"]),
                                             top_n=p["top_n"], n_estimators=p["n_estimators"],
                                             explainer=p.get("explainer", "path_dependent"), per_cohort=False)
        st.session_state["reclustered"] = {"key": run["key"], "per_cohort": False, "k": int(kk),
                                           "clusters": rc_new["clusters"],
                                           "cluster_summary": rc_new["cluster_summary"],
                                           "cluster_stability": rc_new["cluster_stability"]}
        st.rerun()

    if fresh:
        st.plotly_chart(_cluster_figure(spca.scores, rc_state["clusters"], int(rc_state["k"]), lim_shap),
                        use_container_width=True)
        common.how_to_read("clusters")
        st.markdown(_stability_text(rc_state["cluster_stability"]))
        with st.expander(t("ui.show_table")):
            st.dataframe(rc_state["cluster_summary"], use_container_width=True)
        st.caption(t("pca.stability_caption"))

nav.next_step_button(Path(__file__).name)
