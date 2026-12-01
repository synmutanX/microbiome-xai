"""Command-line interface: `mbxai run`, `mbxai local`, `mbxai fetch-mlrepo`, `mbxai simulate`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd
import yaml

from . import __version__

# Microbiome Learning Repo (Vangay et al. 2019, GigaScience; MIT licence), pinned commit
MLREPO_COMMIT = "4bbfee98c911d861c40664e93fa1dee28bb415da"
MLREPO_RAW = f"https://raw.githubusercontent.com/knights-lab/MLRepo/{MLREPO_COMMIT}/datasets"
MLREPO_FILES = {
    "karlsson": ["taxatable.txt", "mapping-orig.txt", "task-normal-diabetes.txt"],
    "qin2012": ["taxatable.txt", "mapping-orig.txt", "task-healthy-diabetes.txt"],
    "qin2014": ["taxatable.txt", "mapping-orig.txt", "task-healthy-cirrhosis.txt"],
}


def cmd_run(a):
    from .analysis import run

    config = yaml.safe_load(Path(a.config).read_text())
    summary = run(config, a.out, a.data_root)
    print(json.dumps({"report": str(Path(a.out) / "report.html"),
                      "within_cohort_auc": {m: {k: round(v["auc_oof"], 3) for k, v in r["within_cohort"].items()}
                                            for m, r in summary["models"].items()}}, indent=2))


def cmd_fetch(a):
    from .service import download_mlrepo

    try:
        out = download_mlrepo(a.datasets, a.out)
    except ValueError as err:      # keep the CLI's clean one-line error, as before the refactor
        sys.exit(str(err))
    print(f"MLRepo data (commit {MLREPO_COMMIT[:7]}) in {out}")


def cmd_local(a):
    from . import report as rp
    from . import service
    from .analysis import _slug
    from .local import waterfall_frame

    config = yaml.safe_load(Path(a.config).read_text())
    model_kw = {"min_prevalence": config.get("min_prevalence", 0.1), "transform": config.get("transform", "log"),
                "n_jobs": config.get("n_jobs", -1)}
    cohorts = service.load_cohorts_from_config(config, a.data_root)
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    res = service.run_local(cohorts, model_name=a.model, scheme=a.scheme, k=a.k, top_n=a.top_n,
                            seed=config.get("seed", 42), explainer=a.explainer, per_cohort=a.per_cohort,
                            **model_kw)
    result = res["result"]

    def write_pca(run: dict, slug: str = "") -> None:
        """Score tables (with y/prob/cohort columns) and the side-by-side PCA figure for one PCA run."""
        suffix = f"_{slug}" if slug else ""
        for key, stem in (("abundance_pca", "abundance_pca"), ("shap_pca", "shap_pca")):
            z = run[key].scores.copy()
            z["y"] = result.y.reindex(z.index)
            z["prob"] = result.prob.reindex(z.index)
            z["cohort"] = result.cohort.reindex(z.index)
            z.to_csv(out / "tables" / f"{stem}{suffix}.tsv", sep="\t")
        labels = result.y.reindex(run["abundance_pca"].scores.index)
        rp.plot_pca_pair(run["abundance_pca"].scores, run["shap_pca"].scores, labels,
                         out / "figures" / f"pca_shap_vs_abundance{suffix}.png",
                         title=f"{a.model} local explanation" + (f": {slug}" if slug else ""),
                         var_abun=tuple(run["abundance_pca"].explained_variance_ratio),
                         var_shap=tuple(run["shap_pca"].explained_variance_ratio),
                         case_label=cohorts[0].case_label, control_label=cohorts[0].control_label)

    result.shap.to_csv(out / "tables" / "local_shap.tsv", sep="\t")
    pd.DataFrame({"sample": result.shap.index, "cohort": result.cohort.to_numpy(), "fold": result.fold.to_numpy(),
                  "y": result.y.to_numpy(), "prob": result.prob.to_numpy(),
                  "base_value": result.base_value.to_numpy(), "output": result.output.to_numpy()}
                 ).to_csv(out / "tables" / "predictions.tsv", sep="\t", index=False)
    res["fold_metrics"].to_csv(out / "tables" / "fold_metrics.tsv", sep="\t")
    res["cohort_metrics"].to_csv(out / "tables" / "cohort_metrics.tsv", sep="\t")

    if a.per_cohort:
        for c in cohorts:
            run = res["per_cohort_runs"][c.name]
            slug = _slug(c.name)
            write_pca(run, slug)
            pd.DataFrame({"sample": run["clusters"].index, "cluster": run["clusters"].to_numpy()}) \
                .to_csv(out / "tables" / f"clusters_{slug}.tsv", sep="\t", index=False)
            run["cluster_summary"].to_csv(out / "tables" / f"cluster_summary_{slug}.tsv", sep="\t")
    else:
        write_pca(res)
        pd.DataFrame({"sample": res["clusters"].index, "cluster": res["clusters"].to_numpy()}) \
            .to_csv(out / "tables" / "clusters.tsv", sep="\t", index=False)
        res["cluster_summary"].to_csv(out / "tables" / "cluster_summary.tsv", sep="\t")
        res["cluster_confounding"]["crosstab"].to_csv(out / "tables" / "cluster_cohort.tsv", sep="\t")

    # deterministic example: best correctly predicted case, else the overall best case
    mask = (res["correct"] & (result.y == 1)).to_numpy()
    candidates = result.prob.index[mask]
    if not len(candidates):
        candidates = result.prob.index[(result.y == 1).to_numpy()]
    sid = result.prob.loc[candidates].idxmax()
    wf = waterfall_frame(result, sid, top_n=a.top_n)
    rp.plot_waterfall(wf, out / "figures" / "waterfall_example.png", title=f"SHAP waterfall: {sid}")

    summary = {"title": config.get("title", "Local explanations"), "model": a.model, "scheme": res["scheme"],
               "output_space": result.output_space, "n_samples": int(len(result.shap)),
               "cohorts": [c.summary() for c in cohorts], "n_correct": int(res["correct"].sum()), "k": a.k,
               "explainer": res["explainer"], "per_cohort": res["per_cohort"],
               "fold_metrics": res["fold_metrics"].to_dict("records"),
               "cohort_metrics": res["cohort_metrics"].reset_index().to_dict("records"),
               "transfer": res["transfer"],
               "additivity_max_abs_error": res["additivity_max_abs_error"], "waterfall_sample": sid}
    if a.per_cohort:
        summary["per_cohort_runs"] = {name: {"cluster_stability": run["cluster_stability"],
                                             "shap_pca_explained_variance_ratio":
                                                 run["shap_pca"].explained_variance_ratio.tolist(),
                                             "abundance_pca_explained_variance_ratio":
                                                 run["abundance_pca"].explained_variance_ratio.tolist(),
                                             "n_clusters": int(run["clusters"].nunique())}
                                      for name, run in res["per_cohort_runs"].items()}
        summary["cluster_confounding"] = None
    else:
        summary["cluster_stability"] = res["cluster_stability"]
        summary["shap_pca_explained_variance_ratio"] = res["shap_pca"].explained_variance_ratio.tolist()
        summary["abundance_pca_explained_variance_ratio"] = res["abundance_pca"].explained_variance_ratio.tolist()
        cc = res["cluster_confounding"]
        summary["cluster_confounding"] = {"cramers_v": cc["cramers_v"], "confounded": cc["confounded"],
                                          "reason": cc["reason"], "dominant_share": cc["dominant_share"],
                                          "crosstab": cc["crosstab"].to_dict()}
    warning_lines = []
    if res["transfer"]["warn"]:
        warning_lines.append(f"WARNING: {res['transfer']['message']}")
    if not a.per_cohort and res["cluster_confounding"]["confounded"]:
        warning_lines.append(f"WARNING: cluster membership is strongly associated with cohort — "
                             f"{res['cluster_confounding']['reason']}")
    summary["warnings"] = warning_lines
    (out / "local_summary.json").write_text(json.dumps(summary, indent=2))
    for line in warning_lines:
        print(line)
    if not a.per_cohort and res["cluster_confounding"]["confounded"]:
        print(res["cluster_confounding"]["crosstab"].to_string())
    print(json.dumps({"out": str(out), "scheme": res["scheme"], "output_space": result.output_space,
                      "additivity_max_abs_error": round(res["additivity_max_abs_error"], 6),
                      "n_samples": int(len(result.shap)), "warnings": warning_lines}, indent=2))


def cmd_simulate(a):
    from .simulate import simulate

    truth = simulate(a.out, seed=a.seed)
    print(json.dumps(truth, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="mbxai", description="Explainable, cross-cohort microbiome biomarkers")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(required=True)

    r = sub.add_parser("run", help="run an analysis from a YAML config")
    r.add_argument("config")
    r.add_argument("--out", default="results")
    r.add_argument("--data-root", default=".", help="paths in the config are relative to this directory")
    r.set_defaults(func=cmd_run)

    l = sub.add_parser("local", help="held-out SHAP, PCA, case clustering and waterfalls from a YAML config")
    l.add_argument("config")
    l.add_argument("--out", default="results/local")
    l.add_argument("--scheme", choices=["auto", "lodo", "oof"], default="auto",
                   help="auto = lodo with >= 2 cohorts, oof with a single one")
    l.add_argument("--model", choices=["rf", "lasso"], default="rf", help="model used for held-out SHAP")
    l.add_argument("--k", type=int, default=4, help="number of case clusters")
    l.add_argument("--top-n", type=int, default=10, help="taxa per waterfall")
    l.add_argument("--data-root", default=".", help="paths in the config are relative to this directory")
    l.add_argument("--explainer", choices=["path_dependent", "interventional"], default="path_dependent",
                   help="TreeSHAP mode: path_dependent (default) or interventional with the held-out set "
                        "as background (the paper's setting)")
    l.add_argument("--per-cohort", action="store_true",
                   help="run SHAP-PCA and clustering per cohort instead of pooled")
    l.set_defaults(func=cmd_local)

    f = sub.add_parser("fetch-mlrepo", help="download public datasets from the Microbiome Learning Repo")
    f.add_argument("--out", default="data/mlrepo")
    f.add_argument("datasets", nargs="*", default=list(MLREPO_FILES))
    f.set_defaults(func=cmd_fetch)

    s = sub.add_parser("simulate", help="write a small simulated multi-cohort dataset")
    s.add_argument("--out", default="data/simulated")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(func=cmd_simulate)

    a = p.parse_args(argv)
    # scikit-learn deprecation notices and saga convergence chatter are not actionable for users
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*converge.*")
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(message)s")
    a.func(a)


if __name__ == "__main__":
    main()
