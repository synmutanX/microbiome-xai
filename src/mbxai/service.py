"""
Service layer: options in, plain results out.

The single place where statistics/ML logic is wired together, so every interface
(CLI today, the Streamlit app in the next milestone, a future REST API) calls
these functions instead of duplicating analysis code. Everything returned is a
dataclass, DataFrame, Series or dict -- no plotting, no matplotlib, no Streamlit
imports here, because interface layers own presentation.
"""

from __future__ import annotations

import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .explain import compare_importance, importance_table, oof_shap
from .io import Cohort, load_cohort, load_table
from .local import (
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
)
from .validate import leave_one_study_out, transfer_matrix, within_cohort_cv


# ------------------------------------------------------------------ inputs
def load_cohorts_from_config(config: dict, data_root: str | Path = ".") -> list[Cohort]:
    """One Cohort per entry of config["cohorts"] (same convention as analysis.run)."""
    return [load_cohort(spec, data_root) for spec in config["cohorts"]]


def _separator(path: str | Path) -> str:
    """Column separator guessed from the file suffix: .csv / .csv.gz -> comma, anything else -> tab."""
    return "," if str(path).endswith((".csv", ".csv.gz")) else "\t"


def _as_tsv(path: str | Path, sep: str, tmp_dir: Path, role: str) -> Path:
    """Convert a non-TSV table to TSV once, textually lossless (dtype=str, no NA rewriting)."""
    dest = tmp_dir / f"{role}_{Path(path).name}.tsv"
    pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False).to_csv(dest, sep="\t", index=False)
    return dest


def load_cohorts_from_upload(abundance_path: str | Path, metadata_path: str | Path, sample_col: str | None,
                             label_col: str, case_values, control_values, cohort_col: str | None = None,
                             samples_as_rows: bool = False, name: str = "upload") -> list[Cohort]:
    """Cohorts from uploaded tables; load_table only reads TSV, so other formats are converted once to temp TSVs.

    With cohort_col given, one Cohort per sorted unique value (name = the value); otherwise a single Cohort
    named `name`. NaN/empty cohort values are dropped from the split.
    """
    abun_sep, meta_sep = _separator(abundance_path), _separator(metadata_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        abun = abundance_path if abun_sep == "\t" else _as_tsv(abundance_path, abun_sep, tmp, "abundance")
        meta = metadata_path if meta_sep == "\t" else _as_tsv(metadata_path, meta_sep, tmp, "metadata")
        base = {"sample_column": sample_col, "samples_as_rows": samples_as_rows}
        if cohort_col is None:
            return [load_table(name, abun, meta, label_col, case_values, control_values, **base)]
        meta_df = pd.read_csv(meta, sep="\t", dtype=str)
        if cohort_col not in meta_df.columns:
            raise ValueError(f"cohort column '{cohort_col}' not found in metadata (columns: {list(meta_df.columns)})")
        values = meta_df[cohort_col].dropna()
        values = sorted(v for v in values.unique() if str(v).strip())
        if not values:
            raise ValueError(f"cohort column '{cohort_col}' has no non-empty values")
        return [load_table(str(v), abun, meta, label_col, case_values, control_values,
                           subset={cohort_col: [v]}, **base) for v in values]


def download_mlrepo(datasets: list[str] | None, out_dir: str | Path = ".") -> Path:
    """Download the pinned MLRepo files (skip existing non-empty ones); unknown dataset -> ValueError."""
    from .cli import MLREPO_FILES, MLREPO_RAW  # deferred: cli imports this module

    if datasets is None:
        datasets = list(MLREPO_FILES)
    out = Path(out_dir)
    for ds in datasets:
        if ds not in MLREPO_FILES:
            raise ValueError(f"unknown dataset {ds}; choose from {sorted(MLREPO_FILES)}")
        (out / ds).mkdir(parents=True, exist_ok=True)
        for f in MLREPO_FILES[ds]:
            dest = out / ds / f
            if dest.exists() and dest.stat().st_size > 0:
                continue
            url = f"{MLREPO_RAW}/{ds}/{f}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)
    return out


# --------------------------------------------------------------- pipelines
def run_validation(cohorts: list[Cohort], model_name: str, n_splits: int = 5, n_repeats: int = 3,
                   seed: int = 42, **model_kw) -> dict:
    """Within-cohort CV for one model, plus transfer matrix (>= 2 cohorts) and LOSO (> 2).

    model_kw must only contain make_model kwargs (min_prevalence, transform, n_jobs).
    """
    within = {c.name: within_cohort_cv(c, model_name, n_splits, n_repeats, seed, **model_kw) for c in cohorts}
    transfer = details = loso = None
    if len(cohorts) >= 2:
        transfer, details = transfer_matrix(cohorts, model_name, within, seed, **model_kw)
    if len(cohorts) > 2:
        loso = leave_one_study_out(cohorts, model_name, seed, **model_kw)
    return {"within": within, "transfer": transfer, "transfer_details": details, "loso": loso}


def run_global_explanation(cohorts: list[Cohort], model_name: str, n_splits: int = 5, seed: int = 42,
                           top_k: int = 20, **model_kw) -> dict:
    """Per-cohort out-of-fold SHAP importance, plus a cross-cohort comparison when there are >= 2 cohorts.

    model_kw must only contain make_model kwargs (min_prevalence, transform, n_jobs).
    """
    importance: dict[str, pd.DataFrame] = {}
    shap: dict[str, pd.DataFrame] = {}
    for c in cohorts:
        r = oof_shap(c, model_name, n_splits, seed, top_k, **model_kw)
        shap[c.name] = r["shap"]
        importance[c.name] = importance_table(r["shap"], c.X, r["stability"])
    comparison = compare_importance(importance, top_k) if len(cohorts) >= 2 else None
    return {"importance": importance, "comparison": comparison, "shap": shap}


def _per_cohort_run(result: LocalResult, rows: pd.Series, k: int, top_n: int, n_boot: int, seed: int) -> dict:
    """PCA + clustering on one cohort's correctly predicted samples only; see run_local for the why."""
    spca: PCAResult = shap_pca(result.shap.loc[rows])
    apca: PCAResult = abundance_pca(result.X.loc[rows])
    case_mask = (result.y == 1).loc[rows].reindex(spca.scores.index)
    clusters = cluster_cases(spca.scores, case_mask, k=k, seed=seed)
    return {"shap_pca": spca, "abundance_pca": apca, "case_mask": case_mask, "clusters": clusters,
            "cluster_summary": describe_clusters(result, clusters, top_n=top_n),
            "cluster_stability": cluster_stability(spca.scores, case_mask, k=k, n_boot=n_boot, seed=seed),
            "elbow": elbow_silhouette(spca.scores.loc[case_mask], seed=seed)}


def run_local(cohorts: list[Cohort], model_name: str = "rf", scheme: str = "auto", n_splits: int = 5,
              seed: int = 42, k: int = 4, top_n: int = 10, n_boot: int = 50, correct_only: bool = True,
              explainer: str = "path_dependent", per_cohort: bool = False, **model_kw) -> dict:
    """One local-explanation run: held-out SHAP, PCA (abundance vs SHAP), case clustering, stability.

    scheme "auto" resolves to lodo with >= 2 cohorts, oof with a single one. model_kw is forwarded to
    held_out_shap, where make_model kwargs go to make_model and anything else to the classifier step,
    so e.g. n_estimators=300 works. PCA and clustering use the paper's setting: correctly predicted
    subjects only (all subjects when correct_only=False).

    Every run also reports whether the held-out model transfers well enough for its local
    explanations to mean anything at all (fold_metrics, cohort_metrics, transfer). With
    per_cohort=True the PCA/clustering runs once per cohort instead of on the pooled matrices:
    pooled PCA of a non-transferring model can be dominated by the cohort baseline differences, so
    k-means then finds clusters that separate cohorts rather than disease subgroups (the T2D run
    where every cluster was one cohort). Clusters are within-cohort by construction in that mode, so
    "cluster_confounding" is None there.
    """
    resolved = ("lodo" if len(cohorts) >= 2 else "oof") if scheme == "auto" else scheme
    result: LocalResult = held_out_shap(cohorts, model_name, scheme=resolved, n_splits=n_splits, seed=seed,
                                        explainer=explainer, **model_kw)
    correct = correctly_predicted(result) if correct_only else pd.Series(True, index=result.shap.index)
    res: dict = {"scheme": resolved, "result": result, "correct": correct,
                 "fold_metrics": fold_metrics(result), "cohort_metrics": cohort_metrics(result),
                 "transfer": transferability(result), "explainer": explainer, "per_cohort": bool(per_cohort),
                 "additivity_max_abs_error": float(np.abs(result.base_value + result.shap.sum(axis=1)
                                                          - result.output).max())}
    if per_cohort:
        # correct & (cohort == name) stays on the full sample index: pandas .loc rejects subset masks
        res["per_cohort_runs"] = {c.name: _per_cohort_run(result, correct & (result.cohort == c.name),
                                                          k=k, top_n=top_n, n_boot=n_boot, seed=seed)
                                  for c in cohorts}
        res["cluster_confounding"] = None
        return res
    spca: PCAResult = shap_pca(result.shap.loc[correct])
    apca: PCAResult = abundance_pca(result.X.loc[correct])
    case_mask = (result.y == 1).loc[correct].reindex(spca.scores.index)
    clusters = cluster_cases(spca.scores, case_mask, k=k, seed=seed)
    res.update({"shap_pca": spca, "abundance_pca": apca, "case_mask": case_mask, "clusters": clusters,
                "cluster_summary": describe_clusters(result, clusters, top_n=top_n),
                "cluster_stability": cluster_stability(spca.scores, case_mask, k=k, n_boot=n_boot, seed=seed),
                "elbow": elbow_silhouette(spca.scores.loc[case_mask], seed=seed),
                "cluster_confounding": cluster_cohort_association(result, clusters)})
    return res
