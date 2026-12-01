"""Tests for the Streamlit web app (streamlit.testing.v1.AppTest).

The demo flow runs the real pipeline on simulated data with a small forest
(n_estimators=50) so this file stays well under a minute; page rendering must
be exception-free both with and without data.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "app"
MAIN = APP_DIR / "streamlit_app.py"
PAGE_FILES = sorted((APP_DIR / "pages").glob("*.py"))

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

from mbxai import service  # noqa: E402
from mbxai.local import PCAResult  # noqa: E402


def _start() -> AppTest:
    """A fresh AppTest session on the entry page; the entry must render cleanly."""
    at = AppTest.from_file(str(MAIN), default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    return at


def _load_demo(at: AppTest) -> None:
    """Load the offline demo data through the UI, as a user would."""
    at.switch_page("pages/2_Data.py").run()
    assert not at.exception, at.exception
    at.button(key="load_demo").click().run()
    assert not at.exception, at.exception
    assert at.session_state["cohorts"] is not None
    assert len(at.session_state["cohorts"]) == 3


def test_app_starts() -> None:
    assert _start()


def test_demo_flow_local() -> None:
    """Data page (demo) -> Local explanation page produces a held-out waterfall."""
    at = _start()
    _load_demo(at)
    at.switch_page("pages/5_Local_explanation.py").run()
    assert not at.exception, at.exception
    at.number_input(key="loc_n_estimators").set_value(50)
    at.button(key="loc_run").click().run()
    assert not at.exception, at.exception
    assert at.session_state["last_local"]["key"] == at.session_state["data_key"]
    assert at.session_state["last_local"]["params"]["n_estimators"] == 50
    assert at.selectbox(key="loc_subject").options          # subjects to pick from
    assert len(at.metric) >= 4                              # probability / label / fold / cohort


def test_all_pages_render() -> None:
    """After the demo load, every page renders without a run (placeholders instead)."""
    at = _start()
    _load_demo(at)
    assert PAGE_FILES, "the pages directory must not be empty"
    for path in PAGE_FILES:
        at.switch_page(f"pages/{path.name}").run()
        assert not at.exception, (path.name, at.exception)


def _run_small_local(at: AppTest) -> None:
    """Load the demo data and run a small held-out explanation (n_estimators=50) through the UI."""
    _load_demo(at)
    at.switch_page("pages/5_Local_explanation.py").run()
    assert not at.exception, at.exception
    at.number_input(key="loc_n_estimators").set_value(50)
    at.button(key="loc_run").click().run()
    assert not at.exception, at.exception


def test_pca_page_diagnostics() -> None:
    """After a small local run the PCA page renders the transfer diagnostics and the per-cohort toggle."""
    at = _start()
    _run_small_local(at)
    at.switch_page("pages/6_SHAP_PCA_subgroups.py").run()
    assert not at.exception, at.exception
    assert at.toggle(key="pca_per_cohort").value is False    # the per-cohort toggle exists, off by default
    assert len(at.dataframe) >= 2                           # fold + cohort diagnostics tables


def test_pca_page_per_cohort_mode() -> None:
    """Per-cohort mode recomputes the run and renders one tab per cohort."""
    at = _start()
    _run_small_local(at)
    at.switch_page("pages/6_SHAP_PCA_subgroups.py").run()
    at.toggle(key="pca_per_cohort").set_value(True).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 3                                # one tab per demo cohort
    assert len(at.dataframe) >= 5                           # diagnostics + 3 per-cohort cluster summaries


@pytest.fixture(scope="module")
def small_local(sim) -> dict:
    """A real, small service.run_local result on the conftest sim data, reused across the warning tests."""
    data_root, _ = sim
    config = {"seed": 42, "cohorts": [{"name": name, "type": "mlrepo", "directory": f"cohort_{name}",
                                       "task": "task-case-control.txt", "case_values": ["Case"],
                                       "control_values": ["Control"]} for name in ("A", "B", "C")]}
    cohorts = service.load_cohorts_from_config(config, data_root)
    return service.run_local(cohorts, "rf", scheme="lodo", n_splits=5, seed=42, k=2, top_n=10, n_boot=2,
                             correct_only=True, n_estimators=50)


def test_pca_page_transfer_warning(monkeypatch, small_local) -> None:
    """A run flagged as non-transferring and cohort-confounded shows both warnings on the PCA page."""
    local = dict(small_local)
    local["transfer"] = {"pooled_auc": 0.5, "min_fold_auc": 0.5, "threshold": 0.65, "warn": True,
                         "message": "held-out AUROC 0.50 ... not interpretable"}
    conf = dict(small_local["cluster_confounding"])
    conf.update({"cramers_v": 1.0, "confounded": True, "reason": "cluster 1 is 100% cohort A"})
    local["cluster_confounding"] = conf
    monkeypatch.setattr(common, "run_local_cached", lambda key, **kwargs: local)
    at = _start()
    _load_demo(at)
    params = {"model": "rf", "scheme": "auto", "n_splits": 5, "seed": 42, "k": 4, "top_n": 10, "n_boot": 50,
              "correct_only": True, "n_estimators": 50, "explainer": "path_dependent"}
    at.session_state["last_local"] = {"key": at.session_state["data_key"], "params": params}
    at.switch_page("pages/6_SHAP_PCA_subgroups.py").run()
    assert not at.exception, at.exception
    assert at.warning, "transfer / confounding warnings must show"
    assert any("held-out AUROC 0.50" in w.value for w in at.warning)
    assert any("strongly associated with cohort" in w.value for w in at.warning)


def _load_page_helpers(path: Path) -> dict:
    """The pure helpers of a page module, loaded by file path without running its UI body.

    Page filenames start with a digit (no plain import) and their module-level body is Streamlit
    script code (it reads st.session_state and stops without data), so exec only the statements
    before the first statement that calls into `st` or `common`.
    """
    keep = []
    for node in ast.parse(path.read_text()).body:
        touches_ui = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                         and isinstance(n.func.value, ast.Name) and n.func.value.id in ("st", "common")
                         for n in ast.walk(node))
        if touches_ui:
            break
        keep.append(node)
    ns: dict = {"__name__": path.stem, "__file__": str(path)}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_pca_pair_figure_axes_are_per_panel() -> None:
    """Abundance and SHAP panels each get their own axis range — one shared range squashes SHAP to a dot."""
    helpers = _load_page_helpers(APP_DIR / "pages" / "6_SHAP_PCA_subgroups.py")
    idx = [f"s{i}" for i in range(20)]
    abun_scores = pd.DataFrame(np.random.default_rng(0).uniform(-1, 1, (20, 2)), index=idx,
                               columns=["PC1", "PC2"])
    shap_scores = abun_scores * 0.01                    # SHAP PC scores are ~100x smaller
    loadings = pd.DataFrame(np.random.default_rng(1).uniform(-0.5, 0.5, (6, 2)),
                            index=[f"taxon{i}" for i in range(6)], columns=["PC1", "PC2"])
    evr = np.array([0.6, 0.3])
    apca = PCAResult(scores=abun_scores, loadings=loadings, explained_variance_ratio=evr)
    spca = PCAResult(scores=shap_scores, loadings=loadings, explained_variance_ratio=evr)
    values = pd.Series(["a", "b"] * 10, index=idx)
    plan = (None, values, {"a": "#000000", "b": "#111111"}, set())
    fig = helpers["_pca_pair_figure"](apca, spca, plan, n_arrows=3, colour_by="true label",
                                      titles=["abundance", "SHAP"])

    lim_abun = 1.1 * float(np.abs(abun_scores.to_numpy()).max())
    lim_shap = 1.1 * float(np.abs(shap_scores.to_numpy()).max())
    assert fig.layout.xaxis.range == pytest.approx((-lim_abun, lim_abun))
    assert fig.layout.xaxis2.range == pytest.approx((-lim_shap, lim_shap))
    assert fig.layout.yaxis.range == pytest.approx((-lim_abun, lim_abun))
    assert fig.layout.yaxis2.range == pytest.approx((-lim_shap, lim_shap))
    assert fig.layout.xaxis2.range != fig.layout.xaxis.range   # the reported bug: one shared range
    arrows = [a for a in fig.layout.annotations if a.showarrow]
    assert len(arrows) == 6                                    # n_arrows kept per panel
    tips = [t for t in fig.data if t.xaxis == "x2" and t.marker.symbol == "x"]
    assert tips and max(abs(v) for t in tips for v in t.x) <= 0.4 * lim_shap + 1e-12


def test_home_page_and_next_step() -> None:
    """Home is the default page with the example and demo buttons; 'Next step →' switches to Data."""
    at = _start()
    assert any(b.key == "home_example" for b in at.button)
    assert any(b.key == "home_demo" for b in at.button)
    at.switch_page("pages/0_Home.py").run()
    assert not at.exception, at.exception
    at.button(key="next_0_Home.py").click().run()
    assert not at.exception, at.exception
    assert any(b.key == "load_demo" for b in at.button)       # the Data page ran after the click


def test_pca_label_collision_avoidance() -> None:
    """Overlapping loading labels are pushed apart or dropped to hover-only, never stacked (M10 fix)."""
    helpers = _load_page_helpers(APP_DIR / "pages" / "6_SHAP_PCA_subgroups.py")
    tips = [(0.01, 0.01), (0.012, 0.008), (-0.011, 0.009), (0.30, -0.25)]
    pos = helpers["_label_positions"](tips, [12, 14, 10, 9], lim=1.0)
    assert sum(p is not None for p in pos[:3]) <= 1          # three near-identical tips: at most one label
    assert pos[3] is not None                                # the well-separated tip keeps its label
    assert pos == helpers["_label_positions"](tips, [12, 14, 10, 9], lim=1.0)   # deterministic


def test_pca_case_control_markers_differ() -> None:
    """Cases and controls differ in marker shape as well as colour (colour is never the only cue)."""
    helpers = _load_page_helpers(APP_DIR / "pages" / "6_SHAP_PCA_subgroups.py")
    import style  # noqa: E402
    from plotly.subplots import make_subplots  # noqa: E402
    idx = [f"s{i}" for i in range(10)]
    scores = pd.DataFrame(np.random.default_rng(0).normal(size=(10, 2)), index=idx, columns=["PC1", "PC2"])
    loadings = pd.DataFrame(np.random.default_rng(1).normal(size=(4, 2)),
                            index=[f"taxon{i}" for i in range(4)], columns=["PC1", "PC2"])
    pcr = PCAResult(scores=scores, loadings=loadings, explained_variance_ratio=np.array([0.5, 0.3]))
    fig = make_subplots(rows=1, cols=2)
    values = pd.Series(["Case"] * 5 + ["Control"] * 5, index=idx)
    colour_of = {"Case": style.CASE_COLOR, "Control": style.CONTROL_COLOR}
    helpers["_add_points"](fig, 1, pcr, None, values, colour_of, set(), show_legend=False)
    assert {t.marker.symbol for t in fig.data} == {style.CASE_MARKER, style.CONTROL_MARKER}
