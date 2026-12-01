"""Validate the mbxai local port against the paper reproduction, study by study.

Milestone M8 check: one `mbxai.service.run_local(...)` call (lodo, interventional SHAP,
SHAP-PCA, k-means case clustering, M7 transfer diagnostics) must agree with the paper
pipeline of scripts/reproduce_rynazal2023.py on the same curated CRC table. The CSV itself
stays OUTSIDE the repo (default: ../shapmat_tutorial/data/curatedCRC.csv, the paper's
location); only derived tables and summaries are written under --out (results/ is
git-ignored). The port differs from the paper on purpose in two places -- log10(x + 1e-5)
abundances behind a prevalence filter refitted inside every fold, and 500 balanced trees
instead of 100 unweighted ones -- so per-study AUROC and PC scores are expected to drift;
the rank-based per-taxon SHAP importance agreement is the primary comparison. The
interventional TreeSHAP mode itself matches by construction: both sides explain each
held-out study against the held-out set as background.

Run from the repo root:
    python scripts/compare_with_rynazal2023.py [--data PATH] [--out DIR] [--seed N]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from mbxai.io import Cohort
from mbxai.local import cluster_cases, correctly_predicted, shap_pca
from mbxai.service import run_local

DATA = Path("../shapmat_tutorial/data/curatedCRC.csv")   # paper location, outside the repo
OUT = Path("results/compare_rynazal2023")
REFERENCE_FILE = Path(__file__).with_name("reproduce_rynazal2023.py")
N_CLUSTERS = 4                                           # paper k for the CRC-subject clusters

# ------------------------------------------------------------- inputs + reference module


def load_reference() -> ModuleType:
    """Import scripts/reproduce_rynazal2023.py as a module (its main() stays guarded and never runs)."""
    spec = importlib.util.spec_from_file_location("reproduce_rynazal2023", REFERENCE_FILE)
    assert spec is not None and spec.loader is not None  # noqa: S101 -- a missing sibling file is a repo bug
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_cohorts(X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame) -> list[Cohort]:
    """One Cohort per sorted unique study_name: the species columns as-is (the CSV taxa are the
    feature space, no collapsing), labels as int, the study/ajcc metadata rows for that study."""
    cohorts = []
    for study in sorted(meta["study_name"].unique()):
        rows = meta["study_name"] == study
        cohorts.append(Cohort(name=str(study), X=X.loc[rows], y=y.loc[rows].astype(int),
                              meta=meta.loc[rows, ["study_name", "ajcc_stage"]]))
    return cohorts


# ------------------------------------------------------------------ one side per study


def reference_study(ref: ModuleType, X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame,
                    study: str) -> dict:
    """One paper-pipeline LODO fold: fit, AUROC, interventional SHAP, correct-only PCA and k-means."""
    model, X_test, y_test, _species = ref.fit_fold(X, y, meta, study)
    auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    shap_df, _base = ref.shap_for_crc(model, X_test)
    shap_correct, y_correct = ref.keep_correct(model, shap_df, X_test, y_test)
    scores = clusters = None
    if pca_ready(shap_correct) and int((y_correct == 1).sum()) >= ref.SETTINGS["n_clusters"]:
        scores, _var_ratio = ref.pca_2d(shap_correct)
        clusters = ref.cluster_crc(scores, y_correct, ref.SETTINGS["n_clusters"])
    return {"n_test": int(len(y_test)), "n_correct": int(len(shap_correct)), "auc": auc,
            "shap_correct": shap_correct, "scores": scores, "clusters": clusters}


def mbxai_study(run: dict, correct: pd.Series, study: str, seed: int) -> dict:
    """The port's numbers for one study: fold AUROC (a lodo fold IS the cohort), SHAP rows,
    per-study SHAP-PCA scores and the k-means labels of its correctly predicted CRC subjects."""
    result = run["result"]
    mask = correct & (result.cohort == study)
    auc = float(run["fold_metrics"].loc[run["fold_metrics"]["cohort"] == study, "auc"].iloc[0])
    shap_rows = result.shap.loc[mask]
    scores = clusters = None
    if pca_ready(shap_rows):
        scores = shap_pca(shap_rows).scores
        case_mask = (result.y == 1).loc[mask].reindex(scores.index)
        if int(case_mask.sum()) >= N_CLUSTERS:
            clusters = cluster_cases(scores, case_mask, k=N_CLUSTERS, seed=seed)
    return {"n": int(mask.sum()), "auc": auc, "shap": shap_rows, "scores": scores, "clusters": clusters}


# --------------------------------------------------------- metric blocks (NaN, never crash)


def pca_ready(matrix: pd.DataFrame | None) -> bool:
    """PCA needs two samples and two taxa with some SHAP signal; anything less gets NaNs, not a crash."""
    return matrix is not None and len(matrix) >= 2 and int((matrix != 0).any().sum()) >= 2


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho; NaN when undefined (fewer than two pairs or a constant side) instead of a warning."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _rho_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Sign-flip invariant rho: a PCA axis is defined only up to sign, so a mirrored PC is the same PC."""
    rho = _rho(a, b)
    return max(rho, -rho)


def shap_importance_agreement(ref_shap: pd.DataFrame, mbx_shap: pd.DataFrame) -> tuple[int, float]:
    """Spearman of per-taxon mean |SHAP| over the taxa BOTH sides actually ranked (nonzero SHAP for at
    least one compared sample). Taxa the port's in-fold prevalence filter drops are exactly the ones
    missing from its side -- the n_shared_taxa gap documents that filter difference."""
    ref_imp, mbx_imp = ref_shap.abs().mean(), mbx_shap.abs().mean()
    shared = ref_imp.index[ref_imp > 0].intersection(mbx_imp.index[mbx_imp > 0])
    if len(shared) < 2:
        return len(shared), float("nan")
    return len(shared), _rho(ref_imp.loc[shared].to_numpy(), mbx_imp.loc[shared].to_numpy())


def pca_agreement(ref_scores: pd.DataFrame | None, mbx_scores: pd.DataFrame | None) -> tuple[int, float, float, float]:
    """PC1/PC2 agreement on the shared correctly predicted samples: sign-invariant Spearman per
    component plus the Procrustes disparity of the shared 2-D score matrices (0 = congruent up
    to scale/rotation/reflection)."""
    if ref_scores is None or mbx_scores is None:
        return 0, float("nan"), float("nan"), float("nan")
    shared = ref_scores.index.intersection(mbx_scores.index)
    if len(shared) < 2:
        return len(shared), float("nan"), float("nan"), float("nan")
    ref_m = ref_scores.loc[shared, ["PC1", "PC2"]].to_numpy()
    mbx_m = mbx_scores.loc[shared, ["PC1", "PC2"]].to_numpy()
    try:
        disparity = float(procrustes(ref_m, mbx_m)[2])
    except ValueError:                        # degenerate shapes cannot be aligned; report, don't crash
        disparity = float("nan")
    return len(shared), _rho_abs(ref_m[:, 0], mbx_m[:, 0]), _rho_abs(ref_m[:, 1], mbx_m[:, 1]), disparity


def cluster_agreement(ref_clusters: pd.Series | None, mbx_clusters: pd.Series | None) -> tuple[int, float, str, str]:
    """ARI between the two k=4 CRC-subject clusterings on the shared CRC subjects, plus each side's
    cluster sizes there as 'label:count' pairs."""
    if ref_clusters is None or mbx_clusters is None:
        return 0, float("nan"), "", ""
    shared = ref_clusters.index.intersection(mbx_clusters.index)
    if len(shared) < 2:
        return len(shared), float("nan"), _size_str(ref_clusters.loc[shared]), _size_str(mbx_clusters.loc[shared])
    ari = float(adjusted_rand_score(ref_clusters.loc[shared], mbx_clusters.loc[shared]))
    return len(shared), ari, _size_str(ref_clusters.loc[shared]), _size_str(mbx_clusters.loc[shared])


def _size_str(series: pd.Series) -> str:
    """Cluster sizes on the shared subjects as 'label:count' pairs, ordered by label."""
    counts = series.value_counts().sort_index()
    return ",".join(f"{label}:{int(count)}" for label, count in counts.items())


# ------------------------------------------------------------------ output helpers


def _md_table(df: pd.DataFrame) -> str:
    """A minimal GitHub pipe table (no tabulate dependency): header, separator, one row per study."""
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = []
    for row in df.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) and not math.isnan(v)
                 else ("n/a" if isinstance(v, float) else str(v)) for v in row]
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])


def expected_differences_md() -> str:
    """The four bullets the comparison must carry: what differs on purpose, what matches, how to read."""
    return "\n".join([
        "## Expected differences",
        "- Preprocessing: the port models log10(x + 1e-5) abundances behind a prevalence filter "
        "(abundance > 1e-5 in >= 10% of training samples) refitted inside every fold; the paper keeps "
        "raw abundances and drops taxa with > 90% zeros, computed on the training studies.",
        "- Model: the port uses 500 trees with class_weight='balanced_subsample'; the paper uses the "
        "scikit-learn default of 100 unweighted trees.",
        "- SHAP mode: identical interventional TreeSHAP, and both sides use the held-out set itself as "
        "the background -- that part matches by construction.",
        "- Reading the numbers: AUROC differences reflect the preprocessing and model choices above; "
        "the SHAP-importance agreement is the primary comparison.",
    ])


def diagnostics_md(transfer: dict, confounding: dict | None) -> str:
    """Whether the M7 warnings fired on the pooled mbxai run, and what that means for this dataset."""
    if transfer["warn"]:
        transfer_line = f"**FIRED** -- {transfer['message']}"
    else:
        transfer_line = (f"not fired -- pooled AUROC {transfer['pooled_auc']:.3f}, "
                         f"min fold {transfer['min_fold_auc']:.3f} >= threshold "
                         f"{transfer['threshold']:.2f}: the held-out models transfer, so the local "
                         "explanations mean something on this dataset")
    if confounding is None:
        confounding_line = "not evaluated (pooled clustering unavailable)"
    elif confounding["confounded"]:
        confounding_line = f"**FIRED** -- {confounding['reason']}: the clusters track cohorts, not disease subgroups"
    else:
        confounding_line = f"not fired -- {confounding['reason']}"
    return "\n".join([
        "## M7 diagnostics (pooled mbxai run)",
        f"- transferability: {transfer_line}",
        f"- cluster-cohort confounding: {confounding_line}",
        "  (cluster x cohort crosstab: tables/cluster_cohort.tsv)",
    ])


def write_summary_md(path: Path, data: Path, seed: int, tables: dict[str, pd.DataFrame],
                     transfer: dict, confounding: dict | None) -> None:
    """The short human-readable summary: one table per metric, the expected differences, the M7 verdict."""
    lines = [
        "# mbxai vs Rynazal et al. 2023 (paper pipeline)",
        "",
        f"Agreement of the library port (`mbxai.service.run_local`, lodo, interventional TreeSHAP) with "
        f"`scripts/reproduce_rynazal2023.py`, study by study, on the same curated CRC table "
        f"(`{data}`, kept outside the repo). Seed: {seed}.",
        "",
        "## AUROC per held-out study",
        _md_table(tables["auc"]),
        "",
        "auc_diff = rynazal - mbxai.",
        "",
        "## SHAP importance agreement (primary comparison)",
        _md_table(tables["shap"]),
        "",
        "Per-taxon mean |SHAP| over correctly predicted samples, Spearman on the taxa both sides "
        "actually ranked (`n_shared_taxa`); the rank-based statistic is unaffected by the log-vs-raw "
        "SHAP scale difference.",
        "",
        "## SHAP-PCA agreement",
        _md_table(tables["pca"]),
        "",
        "Correctly predicted samples shared by both sides. PC axes have arbitrary sign, so the "
        "per-component Spearman is |rho| (`pc1_spearman_abs`, `pc2_spearman_abs`); "
        "`procrustes_disparity` compares the 2-D score shapes after optimal rotation/scale/reflection "
        "(0 = congruent).",
        "",
        "## Case-cluster agreement (k = 4, CRC subjects only)",
        _md_table(tables["cluster"]),
        "",
        "`ari_k4` is the adjusted Rand index on the CRC subjects shared by both clusterings; "
        "`ref_sizes` / `mbxai_sizes` are 'label:count' pairs on the shared subjects.",
        "",
        expected_differences_md(),
        "",
        diagnostics_md(transfer, confounding),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _jsonable(value):
    """Recursively prepare values for strict JSON: NaN floats become null, numpy scalars become plain."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if math.isnan(number) else float(f"{number:.6g}")
    return str(value)


# ------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI: the paper-located CSV, the output directory, the port's seed."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA,
                        help=f"curated CRC CSV, index = sample IDs (default: {DATA})")
    parser.add_argument("--out", type=Path, default=OUT, help=f"output directory (default: {OUT})")
    parser.add_argument("--seed", type=int, default=0, help="seed for the port's forest, PCA and k-means")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data.exists():
        print(f"ERROR: data file not found: {args.data}\n"
              f"       place the curated CRC table at {DATA} (relative to the repo root, i.e. "
              f"{(Path.cwd() / DATA).resolve()}),\n"
              f"       or point --data at an existing CSV with columns study_name, CRC, ajcc_stage.",
              file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    ref = load_reference()
    X, y, meta = ref.load_data(args.data)     # the paper loader, exactly; shared by both sides
    t_load = time.perf_counter() - t0

    studies = sorted(meta["study_name"].unique())
    cohorts = build_cohorts(X, y, meta)
    if len(cohorts) < 2:
        print(f"ERROR: lodo needs >= 2 studies, found {len(cohorts)} in {args.data}", file=sys.stderr)
        return 2

    t1 = time.perf_counter()
    refs = {study: reference_study(ref, X, y, meta, study) for study in studies}
    t_ref = time.perf_counter() - t1

    t2 = time.perf_counter()
    run = run_local(cohorts, "rf", scheme="lodo", seed=args.seed, k=N_CLUSTERS,
                    explainer="interventional", n_jobs=-1)
    t_mbxai = time.perf_counter() - t2

    result = run["result"]
    correct = correctly_predicted(result)
    mbxs = {study: mbxai_study(run, correct, study, args.seed) for study in studies}

    auc_df = pd.DataFrame([{"study": s, "n_test": refs[s]["n_test"], "n_correct_ref": refs[s]["n_correct"],
                            "auc_rynazal": refs[s]["auc"], "auc_mbxai": mbxs[s]["auc"],
                            "auc_diff": refs[s]["auc"] - mbxs[s]["auc"]} for s in studies])
    shap_df = pd.DataFrame([dict(zip(("study", "n_shared_taxa", "spearman_mean_abs_shap"),
                                     (s, *shap_importance_agreement(refs[s]["shap_correct"], mbxs[s]["shap"]))))
                            for s in studies])
    pca_df = pd.DataFrame([dict(zip(("study", "n_shared_correct", "pc1_spearman_abs", "pc2_spearman_abs",
                                     "procrustes_disparity"),
                                    (s, *pca_agreement(refs[s]["scores"], mbxs[s]["scores"]))))
                           for s in studies])
    cluster_df = pd.DataFrame([dict(zip(("study", "n_shared_crc", "ari_k4", "ref_sizes", "mbxai_sizes"),
                                        (s, *cluster_agreement(refs[s]["clusters"], mbxs[s]["clusters"]))))
                               for s in studies])
    tables = {"auc": auc_df, "shap": shap_df, "pca": pca_df, "cluster": cluster_df}
    merged = auc_df.merge(shap_df, on="study").merge(pca_df, on="study").merge(cluster_df, on="study")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    table_files = {"auc": "auc_per_study.tsv", "shap": "shap_importance_agreement.tsv",
                   "pca": "pca_agreement.tsv", "cluster": "cluster_agreement.tsv"}
    for name, df in tables.items():
        df.round(6).to_csv(args.out / "tables" / table_files[name], sep="\t", index=False)
    transfer = run["transfer"]
    confounding = run["cluster_confounding"]
    if confounding is not None:
        confounding["crosstab"].to_csv(args.out / "tables" / "cluster_cohort.tsv", sep="\t")

    payload = {
        "data": str(args.data),
        "seed": int(args.seed),
        "studies": {row["study"]: {k: v for k, v in row.items() if k != "study"}
                    for row in merged.to_dict(orient="records")},
        "mbxai": {
            "transfer": transfer,
            "cluster_confounding": None if confounding is None else
            {**{k: v for k, v in confounding.items() if k != "crosstab"},
             "crosstab_records": confounding["crosstab"].reset_index().to_dict(orient="records")},
            "additivity_max_abs_error": run["additivity_max_abs_error"],
        },
        "pooled_mbxai_auc": transfer["pooled_auc"],
        "timings": {"load_s": t_load, "reference_s": t_ref, "mbxai_s": t_mbxai,
                    "total_s": time.perf_counter() - t0},
    }
    (args.out / "summary.json").write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    write_summary_md(args.out / "comparison_summary.md", args.data, args.seed, tables, transfer, confounding)

    print(f"data: {args.data}  seed: {args.seed}  studies: {len(studies)}")
    print(merged.round(3).to_string(index=False))
    print(f"\npooled mbxai AUROC {transfer['pooled_auc']:.3f}; "
          f"additivity max abs error {run['additivity_max_abs_error']:.2e}")
    if transfer["warn"]:
        print(f"WARNING (M7 transferability): {transfer['message']}")
    else:
        print(f"M7 transferability: ok (pooled {transfer['pooled_auc']:.3f}, "
              f"min fold {transfer['min_fold_auc']:.3f})")
    if confounding is None:
        print("M7 cluster-cohort confounding: not evaluated")
    elif confounding["confounded"]:
        print(f"WARNING (M7 cluster-cohort confounding): {confounding['reason']}")
        print(confounding["crosstab"])
    else:
        print(f"M7 cluster-cohort confounding: ok ({confounding['reason']})")
    print("saved", *(p for p in [args.out / "tables" / "auc_per_study.tsv",
                                 args.out / "summary.json", args.out / "comparison_summary.md"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
