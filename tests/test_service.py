"""Tests for the service layer (src/mbxai/service.py) and the `mbxai local` CLI command.

Small settings everywhere (n_estimators=60, n_boot=3) so the whole suite stays fast; the heavy
paths are already covered by tests/test_local.py.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mbxai import cli, service
from mbxai.io import load_mlrepo
from mbxai.simulate import simulate

TAXA = ["k__B|s__Alpha_one", "k__B|s__Beta_two", "k__B|s__Gamma_three"]


def _upload_tables(directory, suffix=".tsv"):
    """Tiny two-study upload: taxa x samples abundance table plus metadata with Study/Status columns."""
    directory.mkdir(parents=True, exist_ok=True)
    samples = ["s1", "s2", "s3", "s4", "s5", "s6"]
    ab = pd.DataFrame([[0.5, 0.2, 0.3, 0.4, 0.1, 0.5],
                       [0.3, 0.6, 0.1, 0.4, 0.6, 0.2],
                       [0.2, 0.2, 0.6, 0.2, 0.3, 0.3]], index=pd.Index(TAXA, name="taxon"), columns=samples)
    meta = pd.DataFrame({"sample_id": samples, "Study": ["S1", "S1", "S1", "S2", "S2", "S2"],
                         "Status": ["Case", "Control", "Case", "Control", "Case", "Control"]})
    sep = "," if suffix.startswith(".csv") else "\t"
    ab_path, meta_path = directory / f"abundance{suffix}", directory / f"metadata{suffix}"
    ab.to_csv(ab_path, sep=sep)
    meta.to_csv(meta_path, sep=sep, index=False)
    return ab_path, meta_path


# ------------------------------------------------------------------ uploads
def test_upload_splits_by_cohort_col(tmp_path):
    ab, meta = _upload_tables(tmp_path)
    cohorts = service.load_cohorts_from_upload(ab, meta, "sample_id", "Status", ["Case"], ["Control"],
                                               cohort_col="Study")
    assert [c.name for c in cohorts] == ["S1", "S2"]
    assert all(c.n == 3 and c.y.nunique() == 2 for c in cohorts)
    assert list(cohorts[0].X.index) == ["s1", "s2", "s3"]
    assert list(cohorts[1].X.index) == ["s4", "s5", "s6"]
    one = service.load_cohorts_from_upload(ab, meta, "sample_id", "Status", ["Case"], ["Control"])[0]
    assert one.name == "upload" and one.n == 6
    np.testing.assert_allclose(one.X.sum(axis=1), 1.0)  # load_table semantics pass through


def test_upload_csv_matches_tsv(tmp_path):
    ab_tsv, meta_tsv = _upload_tables(tmp_path, ".tsv")
    ab_csv, meta_csv = _upload_tables(tmp_path / "csv", ".csv")
    a = service.load_cohorts_from_upload(ab_tsv, meta_tsv, "sample_id", "Status", ["Case"], ["Control"])[0]
    b = service.load_cohorts_from_upload(ab_csv, meta_csv, "sample_id", "Status", ["Case"], ["Control"])[0]
    pd.testing.assert_frame_equal(a.X, b.X)
    assert a.y.equals(b.y)


def test_upload_gz_csv_matches_tsv(tmp_path):
    ab_tsv, meta_tsv = _upload_tables(tmp_path, ".tsv")
    ab_csv, meta_csv = _upload_tables(tmp_path / "gz", ".csv.gz")
    a = service.load_cohorts_from_upload(ab_tsv, meta_tsv, "sample_id", "Status", ["Case"], ["Control"])[0]
    b = service.load_cohorts_from_upload(ab_csv, meta_csv, "sample_id", "Status", ["Case"], ["Control"])[0]
    pd.testing.assert_frame_equal(a.X, b.X)


def test_upload_missing_cohort_col(tmp_path):
    ab, meta = _upload_tables(tmp_path)
    with pytest.raises(ValueError, match="cohort column"):
        service.load_cohorts_from_upload(ab, meta, "sample_id", "Status", ["Case"], ["Control"],
                                         cohort_col="Nope")


# --------------------------------------------------------------- pipelines
@pytest.fixture(scope="module")
def cohort_a(sim):
    d, _ = sim
    return load_mlrepo("A", d / "cohort_A", "task-case-control.txt", ["Case"], ["Control"])


@pytest.fixture(scope="module")
def cohorts_abc(sim):
    d, _ = sim
    return [load_mlrepo(n, d / f"cohort_{n}", "task-case-control.txt", ["Case"], ["Control"]) for n in "ABC"]


def test_run_local_auto_single_cohort(cohort_a):
    res = service.run_local([cohort_a], "rf", n_boot=3, n_estimators=60)
    assert res["scheme"] == "oof"
    for key in ("result", "correct", "shap_pca", "abundance_pca", "case_mask", "clusters", "cluster_summary",
                "cluster_stability", "elbow", "additivity_max_abs_error"):
        assert key in res
    assert res["additivity_max_abs_error"] < 1e-4
    assert set(res["clusters"].unique()) == {1, 2, 3, 4}


def test_run_local_auto_lodo(cohorts_abc):
    res = service.run_local(cohorts_abc, "rf", n_boot=3, n_estimators=60)
    assert res["scheme"] == "lodo"


def test_run_local_reports_diagnostics(cohorts_abc):
    """Every run_local call reports held-out quality, transferability and cluster-cohort confounding."""
    res = service.run_local(cohorts_abc, "rf", n_boot=2, n_estimators=60)
    fm = res["fold_metrics"]
    assert len(fm) == 3 and (fm["fold"] == fm["cohort"]).all()          # lodo: one held-out fold per cohort
    assert list(res["cohort_metrics"].index) == ["A", "B", "C"]
    tr = res["transfer"]
    assert 0 < tr["pooled_auc"] < 1 and isinstance(tr["warn"], bool)
    assert (tr["message"] is not None) == tr["warn"]                    # message only accompanies a warning
    cc = res["cluster_confounding"]
    assert isinstance(cc["cramers_v"], float) or np.isnan(cc["cramers_v"])
    assert cc["crosstab"].shape == (4, 3)                               # k clusters x n cohorts
    assert res["explainer"] == "path_dependent" and res["per_cohort"] is False


def test_run_local_explainer_passthrough(cohort_a):
    """The explainer kwarg reaches held_out_shap and is recorded on the LocalResult."""
    res = service.run_local([cohort_a], "rf", n_boot=3, n_estimators=60, explainer="interventional")
    assert res["result"].explainer == "interventional"


def test_run_local_per_cohort(cohorts_abc):
    """per_cohort=True clusters each cohort on its own PCA and drops the pooled artefacts."""
    res = service.run_local(cohorts_abc, "rf", n_boot=2, n_estimators=60, per_cohort=True)
    assert set(res["per_cohort_runs"]) == {"A", "B", "C"}
    for name, run in res["per_cohort_runs"].items():
        case_ids = set(res["result"].shap.index[(res["result"].cohort == name) & (res["result"].y == 1)])
        assert set(run["clusters"].index) <= case_ids                   # only that cohort's case subjects
        assert set(run["clusters"].unique()) <= set(range(1, 5))        # labels within 1..k
        assert run["case_mask"].index.equals(run["shap_pca"].scores.index)
    assert "shap_pca" not in res and "clusters" not in res              # no pooled PCA/clustering artefacts
    assert res["cluster_confounding"] is None
    assert res["additivity_max_abs_error"] < 1e-4
    assert len(res["fold_metrics"]) == 3


def test_run_validation_shapes(cohorts_abc):
    res = service.run_validation(cohorts_abc, "rf", n_splits=3, n_repeats=1)
    assert set(res["loso"].columns) >= {"held_out", "auc"}
    assert set(res["within"]) == {"A", "B", "C"}
    assert set(res["transfer"].index) == {"A", "B", "C"}
    one = service.run_validation([cohorts_abc[0]], "rf", n_splits=3, n_repeats=1)
    assert one["transfer"] is None and one["loso"] is None


def test_run_global_explanation_shapes(cohorts_abc):
    res = service.run_global_explanation(cohorts_abc, "rf", n_splits=3, top_k=5)
    assert set(res["importance"]) == {"A", "B", "C"} and set(res["shap"]) == {"A", "B", "C"}
    assert len(res["comparison"]["pairs"]) == 3
    one = service.run_global_explanation([cohorts_abc[0]], "rf", n_splits=3, top_k=5)
    assert one["comparison"] is None


# -------------------------------------------------------------------- CLI
def test_cli_run_parser_smoke():
    """`mbxai run` wiring is intact; behaviour is covered by test_mbxai.test_run_end_to_end."""
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--help"])
    assert e.value.code == 0


def test_cli_local_end_to_end(tmp_path):
    d = tmp_path / "data" / "simulated"
    simulate(d, n_taxa=40, n_per_cohort=40, seed=3)
    out = tmp_path / "out"
    cli.main(["local", "configs/simulated.yaml", "--out", str(out), "--data-root", str(tmp_path)])
    files = ["tables/local_shap.tsv", "tables/predictions.tsv", "tables/shap_pca.tsv", "tables/abundance_pca.tsv",
             "tables/clusters.tsv", "tables/cluster_summary.tsv", "figures/pca_shap_vs_abundance.png",
             "figures/waterfall_example.png", "local_summary.json"]
    for f in files:
        assert (out / f).exists() and (out / f).stat().st_size > 0, f
    pred = pd.read_csv(out / "tables" / "predictions.tsv", sep="\t")
    assert list(pred.columns) == ["sample", "cohort", "fold", "y", "prob", "base_value", "output"]
    assert len(pred) == 120
    summary = json.loads((out / "local_summary.json").read_text())
    assert {"scheme", "output_space", "additivity_max_abs_error", "waterfall_sample", "n_samples"} <= set(summary)
    assert summary["scheme"] == "lodo" and summary["n_samples"] == 120
    assert summary["additivity_max_abs_error"] < 1e-4


def test_cli_local_per_cohort_end_to_end(tmp_path):
    """`mbxai local --per-cohort` writes per-cohort tables/figures and the pooled ones only when pooled."""
    d = tmp_path / "data" / "simulated"
    simulate(d, n_taxa=40, n_per_cohort=40, seed=3)
    out = tmp_path / "out"
    cli.main(["local", "configs/simulated.yaml", "--out", str(out), "--data-root", str(tmp_path),
              "--explainer", "interventional", "--per-cohort"])
    always = ["tables/local_shap.tsv", "tables/predictions.tsv", "tables/fold_metrics.tsv",
              "tables/cohort_metrics.tsv", "figures/waterfall_example.png", "local_summary.json"]
    per_cohort = [f"tables/{stem}_{slug}.tsv" for slug in "abc"
                  for stem in ["shap_pca", "abundance_pca", "clusters", "cluster_summary"]]
    per_cohort += [f"figures/pca_shap_vs_abundance_{slug}.png" for slug in "abc"]
    for f in always + per_cohort:
        assert (out / f).exists() and (out / f).stat().st_size > 0, f
    for f in ["tables/shap_pca.tsv", "tables/abundance_pca.tsv", "tables/clusters.tsv",
              "tables/cluster_summary.tsv", "tables/cluster_cohort.tsv"]:
        assert not (out / f).exists(), f                                # pooled artefacts absent
    pred = pd.read_csv(out / "tables" / "predictions.tsv", sep="\t")
    assert list(pred.columns) == ["sample", "cohort", "fold", "y", "prob", "base_value", "output"]
    assert len(pred) == 120
    summary = json.loads((out / "local_summary.json").read_text())
    assert summary["explainer"] == "interventional" and summary["per_cohort"] is True
    assert isinstance(summary["transfer"], dict) and "warn" in summary["transfer"]
    assert isinstance(summary["fold_metrics"], list) and len(summary["fold_metrics"]) == 3
    assert summary["cluster_confounding"] is None
    assert set(summary["per_cohort_runs"]) == {"A", "B", "C"}


def test_download_mlrepo_unknown_dataset():
    with pytest.raises(ValueError, match="unknown dataset"):
        service.download_mlrepo(["does_not_exist"], out_dir=".")
