"""Tests for local explanations (src/mbxai/local.py).

Kept fast (< 60 s): the expensive LocalResults are module-scoped fixtures, the forests are shrunk
to n_estimators=60 through the model_kw path (which also exercises clf__ set_params), and the
determinism check is the only deliberate refit.
"""

import numpy as np
import pandas as pd
import pytest

from mbxai.io import Cohort, align_features, load_mlrepo, shared_feature_space
from mbxai.local import (
    LocalResult,
    PCAResult,
    abundance_pca,
    cluster_cases,
    cluster_cohort_association,
    cluster_stability,
    cohort_metrics,
    correctly_predicted,
    describe_clusters,
    elbow_silhouette,
    fold_metrics,
    held_out_shap,
    shap_pca,
    transferability,
    waterfall_frame,
)
from mbxai.models import make_model


@pytest.fixture(scope="module")
def cohorts(sim):
    d, _ = sim
    return [load_mlrepo(n, d / f"cohort_{n}", "task-case-control.txt", ["Case"], ["Control"])
            for n in ("A", "B", "C")]


@pytest.fixture(scope="module")
def rf_lodo(cohorts):
    return held_out_shap(cohorts, "rf", scheme="lodo", seed=42, n_estimators=60)


@pytest.fixture(scope="module")
def lasso_lodo(cohorts):
    return held_out_shap(cohorts, "lasso", scheme="lodo", seed=42)


@pytest.fixture(scope="module")
def rf_pca(rf_lodo):
    return shap_pca(rf_lodo.shap, n_components=2, seed=0)


@pytest.fixture(scope="module")
def rf_oof_single(sim):
    d, _ = sim
    a = load_mlrepo("A", d / "cohort_A", "task-case-control.txt", ["Case"], ["Control"])
    return held_out_shap([a], "rf", scheme="oof", seed=42, n_estimators=60)


# ------------------------------------------------------------ held_out_shap
def test_additivity_rf_probability(rf_lodo):
    assert rf_lodo.output_space == "probability"
    np.testing.assert_allclose(rf_lodo.base_value + rf_lodo.shap.sum(axis=1), rf_lodo.output, atol=1e-4)


def test_additivity_lasso_log_odds(lasso_lodo):
    assert lasso_lodo.output_space == "log-odds"
    np.testing.assert_allclose(lasso_lodo.base_value + lasso_lodo.shap.sum(axis=1), lasso_lodo.output, atol=1e-4)


def test_lodo_fold_is_own_cohort(rf_lodo):
    assert (rf_lodo.fold == rf_lodo.cohort).all()


def test_local_result_fields(rf_lodo, cohorts):
    assert isinstance(rf_lodo, LocalResult)
    n = len(rf_lodo.X)
    for series in (rf_lodo.base_value, rf_lodo.output, rf_lodo.prob, rf_lodo.y, rf_lodo.fold, rf_lodo.cohort):
        assert len(series) == n and list(series.index) == list(rf_lodo.X.index)
    assert list(rf_lodo.shap.index) == list(rf_lodo.X.index)
    assert list(rf_lodo.shap.columns) == shared_feature_space(cohorts)  # union kept, unused taxa zero-filled
    assert np.allclose(rf_lodo.X.sum(axis=1), 1)
    assert rf_lodo.model_name == "rf" and rf_lodo.scheme == "lodo"


def test_prob_matches_refit_fold_model(cohorts, rf_lodo):
    target = cohorts[-1]
    cols = shared_feature_space(cohorts)
    rest = [c for c in cohorts if c.name != target.name]
    X_train = pd.concat([align_features(c.X, cols) for c in rest])
    y_train = pd.concat([c.y for c in rest])
    model = make_model("rf", seed=42).set_params(clf__n_estimators=60).fit(X_train, y_train)
    expected = model.predict_proba(align_features(target.X, cols))[:, 1]
    got = rf_lodo.prob[rf_lodo.cohort == target.name]
    assert list(got.index) == list(target.X.index)
    assert np.array_equal(got.to_numpy(), expected)  # exact: same seed, same params, same fold data


def test_determinism(cohorts, rf_lodo, rf_pca):
    again = held_out_shap(cohorts, "rf", scheme="lodo", seed=42, n_estimators=60)
    assert list(again.shap.index) == list(rf_lodo.shap.index)
    np.testing.assert_allclose(again.shap.to_numpy(), rf_lodo.shap.to_numpy())
    np.testing.assert_allclose(shap_pca(again.shap).scores.to_numpy(), rf_pca.scores.to_numpy())
    case_mask = rf_lodo.y == 1
    labels = cluster_cases(rf_pca.scores, case_mask, k=3, seed=0)
    assert cluster_cases(rf_pca.scores, case_mask, k=3, seed=0).equals(labels)


def test_oof_single_cohort(sim):
    d, _ = sim
    a = load_mlrepo("A", d / "cohort_A", "task-case-control.txt", ["Case"], ["Control"])
    res = held_out_shap([a], "rf", scheme="oof", n_splits=5, seed=42, n_estimators=60)
    assert res.scheme == "oof" and set(res.fold.unique()) == {0, 1, 2, 3, 4}
    assert (res.cohort == "A").all()
    assert list(res.X.index) == list(a.X.index)  # natural sample order preserved
    np.testing.assert_allclose(res.base_value + res.shap.sum(axis=1), res.output, atol=1e-4)


def test_lodo_single_cohort_raises(sim):
    d, _ = sim
    a = load_mlrepo("A", d / "cohort_A", "task-case-control.txt", ["Case"], ["Control"])
    with pytest.raises(ValueError, match="oof"):
        held_out_shap([a], "rf", scheme="lodo")


def test_unknown_scheme_raises(cohorts):
    with pytest.raises(ValueError, match="unknown scheme"):
        held_out_shap(cohorts, "rf", scheme="nope")


# --------------------------------------- explainer modes + held-out diagnostics
def test_interventional_additivity(cohorts):
    res = held_out_shap(cohorts, "rf", scheme="lodo", seed=42, n_estimators=60, explainer="interventional")
    assert res.output_space == "probability" and res.explainer == "interventional"
    np.testing.assert_allclose(res.base_value + res.shap.sum(axis=1), res.output, atol=1e-4)


def test_default_explainer_is_path_dependent(rf_lodo):
    assert rf_lodo.explainer == "path_dependent"


def test_unknown_explainer_raises(cohorts):
    with pytest.raises(ValueError, match="explainer"):
        held_out_shap(cohorts, "rf", scheme="lodo", explainer="nope")


def test_fold_metrics_lodo(rf_lodo):
    fm = fold_metrics(rf_lodo)
    assert list(fm["fold"]) == ["A", "B", "C"]                      # row order follows the folds
    assert (fm["fold"] == fm["cohort"]).all()                       # a lodo fold is its cohort
    assert (fm["auc"].between(0, 1) | fm["auc"].isna()).all()
    assert fm["frac_pred_case"].between(0, 1).all()
    assert fm["n"].sum() == len(rf_lodo.y) and fm["n_cases"].sum() == int(rf_lodo.y.sum())


def test_cohort_metrics_pools_fold_metrics(rf_lodo):
    pooled = fold_metrics(rf_lodo).set_index("cohort").drop(columns="fold")
    assert cohort_metrics(rf_lodo).equals(pooled)                   # lodo: a cohort is one whole fold


def test_fold_metrics_oof_single_cohort(rf_oof_single):
    fm = fold_metrics(rf_oof_single)
    assert len(fm) == 5 and (fm["cohort"] == "A").all()             # one row per stratified fold
    assert fm["n"].sum() == len(rf_oof_single.y)

def test_fold_metrics_oof_multiple_cohorts(cohorts):
    res = held_out_shap(cohorts, "rf", scheme="oof", n_splits=5, seed=42, n_estimators=60)
    fm = fold_metrics(res)
    assert len(fm) == 15 and set(fm["cohort"]) == {"A", "B", "C"}   # 5 folds x 3 cohorts, not 5 rows
    assert fm["n"].sum() == len(res.y)
    assert (fm.groupby("cohort")["n"].sum() == 60).all()            # each cohort keeps its own samples


def test_transferability_thresholds(rf_lodo):
    bad = transferability(rf_lodo, threshold_auc=0.99)
    assert bad["warn"] is True and "not interpretable" in bad["message"]
    good = transferability(rf_lodo, threshold_auc=0.0)
    assert good["warn"] is False and good["message"] is None


def test_transferability_broken_signal(cohorts):
    rng = np.random.default_rng(7)
    broken = [Cohort(name=c.name, X=c.X,
                     y=pd.Series(c.y.to_numpy()[rng.permutation(len(c.y))], index=c.y.index, name=c.y.name))
              for c in cohorts]
    out = transferability(held_out_shap(broken, "rf", scheme="lodo", seed=42, n_estimators=60))
    assert out["pooled_auc"] < 0.65 and out["warn"] is True


# --------------------------------------------------------------- pca + mask
def test_pca_shapes_and_loadings(rf_lodo, rf_pca):
    assert isinstance(rf_pca, PCAResult)
    assert list(rf_pca.scores.columns) == ["PC1", "PC2"]
    kept = rf_lodo.shap.loc[:, (rf_lodo.shap != 0).any()]
    assert rf_pca.scores.index.equals(kept.index)
    assert rf_pca.loadings.shape == (kept.shape[1], 2)
    assert rf_pca.loadings.index.equals(kept.columns)
    assert len(rf_pca.explained_variance_ratio) == 2
    assert np.all(np.diff(rf_pca.explained_variance_ratio) <= 0)


def test_shap_pca_drops_all_zero_columns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(20, 3)), columns=["a", "b", "zero"])
    df["zero"] = 0.0
    res = shap_pca(df, n_components=2)
    assert "zero" not in res.loadings.index and {"a", "b"} <= set(res.loadings.index)


def test_abundance_pca_transforms(rf_lodo):
    log = abundance_pca(rf_lodo.X, transform="log", seed=0)
    raw = abundance_pca(rf_lodo.X, transform="none", seed=0)
    assert log.scores.shape == raw.scores.shape == (len(rf_lodo.X), 2)
    assert not np.allclose(log.scores.to_numpy(), raw.scores.to_numpy())
    with pytest.raises(ValueError, match="transform"):
        abundance_pca(rf_lodo.X, transform="clr")


# ---------------------------------------------------------------- clustering
def test_cluster_cases_labels_and_index(rf_lodo, rf_pca):
    scores, case_mask = rf_pca.scores, rf_lodo.y == 1
    labels = cluster_cases(scores, case_mask, k=3, seed=0)
    assert set(labels.unique()) == {1, 2, 3}
    assert set(labels.index) == set(scores.index[case_mask])  # only case subjects, all of them
    assert (rf_lodo.y.loc[labels.index] == 1).all()
    assert cluster_cases(scores, case_mask.to_numpy(), k=3, seed=0).equals(labels)  # positional branch


def test_elbow_silhouette(rf_pca):
    tab = elbow_silhouette(rf_pca.scores, ks=range(1, 5))
    assert list(tab.index) == [1, 2, 3, 4] and tab.index.name == "k"
    assert pd.isna(tab.loc[1, "silhouette"])
    assert (np.diff(tab["inertia"].to_numpy()) < 0).all()
    assert tab.loc[2:, "silhouette"].notna().all()


def test_cluster_stability(rf_lodo, rf_pca):
    out = cluster_stability(rf_pca.scores, rf_lodo.y == 1, k=3, n_boot=5, seed=0)
    assert set(out) == {"n_boot", "subsample_frac", "mean_ari", "min_ari", "max_ari"}
    assert out["n_boot"] == 5 and out["subsample_frac"] == 0.8
    assert -1 <= out["mean_ari"] <= 1 and out["min_ari"] <= out["mean_ari"] <= out["max_ari"]


def test_cluster_stability_too_few_cases(rf_pca):
    mask = pd.Series(False, index=rf_pca.scores.index)
    mask.iloc[:2] = True
    with pytest.raises(ValueError, match="case samples"):
        cluster_stability(rf_pca.scores, mask, k=3, n_boot=2)


# ---------------------------------------------- cluster-cohort confounding
def test_cluster_cohort_association_confounded(rf_lodo):
    case_cohort = rf_lodo.cohort[rf_lodo.y == 1]
    clusters = case_cohort.map({"A": 1, "B": 2, "C": 3}).rename("cluster")   # cohort -> its own cluster id
    out = cluster_cohort_association(rf_lodo, clusters)
    assert out["confounded"] is True and out["cramers_v"] == pytest.approx(1.0)
    assert set(out["dominant_share"].values()) == {1.0}
    ct = out["crosstab"].to_numpy()
    assert not (ct - np.diag(np.diag(ct))).any()                    # diagonal: every cluster is one cohort


def test_cluster_cohort_association_balanced(rf_lodo):
    case_cohort = rf_lodo.cohort[rf_lodo.y == 1]
    clusters = (case_cohort.groupby(case_cohort).cumcount() % 2 + 1).rename("cluster")
    out = cluster_cohort_association(rf_lodo, clusters)
    assert out["confounded"] is False and out["cramers_v"] < 0.5
    assert ">" not in out["reason"]                                 # summary line, no trigger named


def test_cluster_cohort_association_single_cohort(rf_oof_single):
    scores = shap_pca(rf_oof_single.shap, n_components=2, seed=0).scores
    clusters = cluster_cases(scores, rf_oof_single.y == 1, k=2, seed=0)
    out = cluster_cohort_association(rf_oof_single, clusters)
    assert out["confounded"] is False and np.isnan(out["cramers_v"])
    assert "single cohort" in out["reason"]
    assert set(out["dominant_share"].values()) == {1.0}


# ----------------------------------------------------------------- summaries
def test_describe_clusters(rf_lodo, rf_pca, cohorts):
    clusters = cluster_cases(rf_pca.scores, rf_lodo.y == 1, k=3, seed=0)
    tab = describe_clusters(rf_lodo, clusters, top_n=5)
    assert set(tab.index) == {1, 2, 3}
    assert tab["n"].sum() == len(clusters) and (tab["n"] > 0).all()
    assert len(tab["top_taxa"].iloc[0].split(", ")) == 5
    meta = pd.concat([c.meta for c in cohorts]).reindex(rf_lodo.X.index)
    tab_meta = describe_clusters(rf_lodo, clusters, top_n=5, meta=meta, meta_col="Drug")
    assert {"Drug_yes", "Drug_no"} <= set(tab_meta.columns)
    assert (tab_meta[["Drug_yes", "Drug_no"]].sum(axis=1) == tab_meta["n"]).all()


def test_correctly_predicted(rf_lodo):
    correct = correctly_predicted(rf_lodo)
    assert correct.dtype == bool and correct.any()
    assert list(correct.index) == list(rf_lodo.prob.index)
    assert (correct == ((rf_lodo.prob > 0.5) == rf_lodo.y)).all()


def test_waterfall_frame(rf_lodo):
    sid = rf_lodo.shap.index[0]
    n_nonzero = int((rf_lodo.shap.loc[sid] != 0).sum())       # zero-SHAP taxa (dropped by a fold filter) never count
    wf = waterfall_frame(rf_lodo, sid, top_n=10)
    assert list(wf.columns) == ["taxon", "abundance", "shap", "cumulative"]
    assert len(wf) == min(10, n_nonzero) + (1 if n_nonzero > 10 else 0)
    if n_nonzero > 10:
        assert wf["taxon"].iloc[-1] == f"other {n_nonzero - 10} taxa"
        order = rf_lodo.shap.loc[sid][rf_lodo.shap.loc[sid] != 0].abs().sort_values(ascending=False).index
        assert wf["abundance"].iloc[-1] == pytest.approx(float(rf_lodo.X.loc[sid, order[10:]].sum()))
    total = float(wf["cumulative"].iloc[-1])
    assert wf.attrs["base_value"] + total == pytest.approx(wf.attrs["output"], abs=1e-6)
    assert total == pytest.approx(float(rf_lodo.shap.loc[sid].sum()))
    assert wf.attrs["sample_id"] == sid and wf.attrs["output_space"] == "probability"
    big = waterfall_frame(rf_lodo, sid, top_n=rf_lodo.shap.shape[1] + 5)
    assert len(big) == n_nonzero and "other" not in big["taxon"].iloc[-1]
    with pytest.raises(KeyError, match="not part of this LocalResult"):
        waterfall_frame(rf_lodo, "no_such_sample")


def test_waterfall_frame_counts_only_nonzero_shap():
    """Taxa with SHAP exactly 0 are absent from the rows AND from the "other N taxa" count."""
    shap = pd.DataFrame([[0.5, 0.3, 0.0, 0.0, -0.2]], index=["s1"], columns=list("abcde"))
    X = pd.DataFrame([[0.10, 0.20, 0.30, 0.05, 0.02]], index=["s1"], columns=list("abcde"))
    res = LocalResult(shap=shap, base_value=pd.Series([0.25], index=["s1"]),
                      output=pd.Series([0.85], index=["s1"]), prob=pd.Series([0.85], index=["s1"]),
                      y=pd.Series([1], index=["s1"]), fold=pd.Series(["A"], index=["s1"]),
                      cohort=pd.Series(["A"], index=["s1"]), X=X, output_space="probability",
                      model_name="rf", scheme="lodo")
    wf = waterfall_frame(res, "s1", top_n=2)
    assert list(wf["taxon"]) == ["a", "b", "other 1 taxa"]     # c and d (SHAP = 0) never counted
    assert wf["shap"].tolist() == pytest.approx([0.5, 0.3, -0.2])
    assert wf["cumulative"].iloc[-1] == pytest.approx(0.6)
    assert wf.attrs["base_value"] + wf["cumulative"].iloc[-1] == pytest.approx(wf.attrs["output"])
    all_shown = waterfall_frame(res, "s1", top_n=10)
    assert list(all_shown["taxon"]) == ["a", "b", "e"] and "other" not in all_shown["taxon"].iloc[-1]
