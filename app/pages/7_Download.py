"""Download page: package the latest local-explanation run into a reproducible zip."""

from __future__ import annotations

import io
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
import nav  # noqa: E402
from i18n import t  # noqa: E402

from mbxai import report  # noqa: E402
from mbxai.io import Cohort  # noqa: E402
from mbxai.local import LocalResult, waterfall_frame  # noqa: E402

_SANITIZE = r"[^\w.-]+"
DISCLAIMER = "Research use only — not a diagnostic. SHAP explains the model, not the biology."


def _safe(name: str) -> str:
    """Cohort/sample name made safe for a zip filename."""
    return re.sub(_SANITIZE, "_", str(name))


def _cli_command(scheme: str, model: str, k: int, explainer: str = "path_dependent",
                 per_cohort: bool = False) -> str:
    """The exact `mbxai local` command that reproduces this run inside the unzipped folder."""
    cmd = f"mbxai local config.yaml --out results/local --scheme {scheme} --model {model} --k {k}"
    if explainer == "interventional":
        cmd += " --explainer interventional"
    if per_cohort:
        cmd += " --per-cohort"
    return cmd


def _header_lines(source: dict, scheme: str, model: str, k: int, explainer: str, per_cohort: bool) -> list[str]:
    """Comment block prefixed to config.yaml: the reproduce command plus a per-kind data hint."""
    lines = ["# Reproduce this run with the CLI:", f"#   {_cli_command(scheme, model, k, explainer, per_cohort)}"]
    kind = source.get("kind")
    if kind == "demo":
        lines.append("#   (first: mbxai simulate --out data/simulated)")
    elif kind == "mlrepo":
        lines.append("#   (config paths are relative to the download cache: "
                     "--data-root <cache dir, default ~/.cache/mbxai>)")
    elif kind == "config":
        lines.append(f"#   (--data-root {source.get('data_root')})")
    elif kind == "upload":
        lines.append("#   (run from the unzipped folder: the data/ files this run used are included)")
    return lines


def _upload_config(source: dict, cohorts: list[Cohort], p: dict) -> dict:
    """A YAML config that reloads the uploaded tables and reproduces the exact cohort split."""
    cohort_col = source.get("cohort_column")
    entries = []
    for c in cohorts:
        entry = {"name": c.name, "type": "table", "abundance": "data/abundance.tsv",
                 "metadata": "data/metadata.tsv", "sample_column": source.get("sample_column"),
                 "label_column": source.get("label_column"),
                 "case_values": list(source.get("case_values") or []),
                 "control_values": list(source.get("control_values") or []),
                 "samples_as_rows": bool(source.get("samples_as_rows"))}
        if cohort_col:
            entry["subset"] = {cohort_col: [c.name]}
        entries.append(entry)
    return {"title": f"mbxai app upload: {source.get('abundance')}", "min_prevalence": 0.1,
            "seed": p["seed"], "cohorts": entries}


def _config_text(source: dict, cohorts: list[Cohort], p: dict, scheme: str, k: int, explainer: str,
                 per_cohort: bool) -> str:
    """config.yaml: the CLI comment header plus the original (or rebuilt) config text."""
    kind = source.get("kind")
    if kind == "demo":
        text = (common.ROOT / "configs" / "simulated.yaml").read_text()
    elif kind in ("mlrepo", "config"):
        text = Path(source["config_path"]).read_text()
    else:
        text = yaml.safe_dump(_upload_config(source, cohorts, p), sort_keys=False)
    return "".join(line + "\n" for line in _header_lines(source, scheme, p["model"], k, explainer,
                                                         per_cohort)) + text


def _copy_upload_tables(source: dict, root: Path) -> None:
    """Normalize the uploaded tables to TSV under data/ (same text handling as the service loaders)."""
    work = st.session_state.get("work_dir")
    if work is None:
        return
    for name, dest in ((source.get("abundance"), "data/abundance.tsv"),
                       (source.get("metadata"), "data/metadata.tsv")):
        if not name:
            continue
        root.joinpath(dest).parent.mkdir(parents=True, exist_ok=True)
        src = Path(work) / name
        if not src.is_file():
            continue
        sep = "," if str(name).endswith((".csv", ".csv.gz")) else "\t"
        pd.read_csv(src, sep=sep, dtype=str, keep_default_na=False).to_csv(root / dest, sep="\t", index=False)


def _write_validation_tables(val: dict, tables: Path) -> None:
    """validation_within.tsv plus the transfer / LOSO matrices when the run produced them."""
    vres = val["result"]
    rows = [{"cohort": name, "auc": d["auc_oof"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
             "auc_sd": d["auc_sd_fold"]} for name, d in vres["within"].items()]
    pd.DataFrame(rows).to_csv(tables / "validation_within.tsv", sep="\t", index=False)
    if vres.get("transfer") is not None:
        vres["transfer"].to_csv(tables / "validation_transfer.tsv", sep="\t")
    if vres.get("loso") is not None:
        vres["loso"].to_csv(tables / "validation_loso.tsv", sep="\t")


def _data_hint(source: dict) -> str:
    """README line 3: where the data for config.yaml comes from, per source kind."""
    kind = source.get("kind")
    hints = {"demo": "Data: regenerate the demo first with `mbxai simulate --out data/simulated`.",
             "mlrepo": "Data: config paths resolve against the MLRepo download cache "
                       "(`mbxai fetch`; default ~/.cache/mbxai).",
             "config": f"Data: config paths resolve against {source.get('data_root')} (--data-root).",
             "upload": "Data: the data/ folder included in this zip holds the uploaded tables."}
    return hints.get(kind, "Data: paths are given in config.yaml.")


def _readme_text(source: dict, result: LocalResult, scheme: str, model: str, k: int, explainer: str,
                 per_cohort: bool, transfer: dict, confounded: bool) -> str:
    """Plain lines: what this is, how to reproduce it, the data, the transfer verdict, SHAP space, disclaimer."""
    verdict = (f"Transfer: pooled held-out AUROC {transfer['pooled_auc']:.2f}, min fold AUROC "
               f"{transfer['min_fold_auc']:.2f}"
               + (" / cluster-cohort confounding detected" if confounded else ""))
    lines = ["mbxai local-explanation results exported from the mbxai web app.",
             f"Reproduce with: {_cli_command(scheme, model, k, explainer, per_cohort)}",
             _data_hint(source),
             verdict,
             f"SHAP values are in {result.output_space} space (probability for RF, log-odds for the L1-logistic).",
             DISCLAIMER]
    return "\n".join(lines) + "\n"


def _build_zip(source: dict, cohorts: list[Cohort], p: dict) -> bytes:
    """Write tables/, figures/, config.yaml and README.txt for this run into a zip and return its bytes.

    The run is re-derived here so the zip matches the mode the user last looked at: the explainer comes
    from the run params, per_cohort from the PCA page's toggle.
    """
    key = st.session_state["last_local"]["key"]
    per_cohort = bool(st.session_state.get("pca_per_cohort", False))
    explainer = p.get("explainer", "path_dependent")
    local = common.run_local_cached(key=key, **dict(p, explainer=explainer, per_cohort=per_cohort))
    result: LocalResult = local["result"]
    conf = local.get("cluster_confounding")
    confounded = bool(conf is not None and conf["confounded"])
    recl = st.session_state.get("reclustered") or {}
    use_recl = (not per_cohort) and recl.get("key") == key and recl.get("clusters") is not None
    eff_k = recl["k"] if use_recl else p["k"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tables = root / "tables"
        figures = root / "figures"
        tables.mkdir()
        figures.mkdir()

        result.shap.to_csv(tables / "local_shap.tsv", sep="\t")
        pd.DataFrame({"sample": result.shap.index, "cohort": result.cohort.to_numpy(),
                      "fold": result.fold.to_numpy(), "y": result.y.to_numpy(), "prob": result.prob.to_numpy(),
                      "base_value": result.base_value.to_numpy(), "output": result.output.to_numpy()}
                     ).to_csv(tables / "predictions.tsv", sep="\t", index=False)
        local["fold_metrics"].to_csv(tables / "fold_metrics.tsv", sep="\t")
        local["cohort_metrics"].to_csv(tables / "cohort_metrics.tsv", sep="\t")

        def write_pca(run: dict, slug: str = "") -> None:
            """PCA score tables (with y/prob/cohort) and the side-by-side figure for one PCA run."""
            suffix = f"_{slug}" if slug else ""
            for pca_key, stem in (("abundance_pca", "abundance_pca"), ("shap_pca", "shap_pca")):
                z = run[pca_key].scores.copy()
                z["y"] = result.y.reindex(z.index)
                z["prob"] = result.prob.reindex(z.index)
                z["cohort"] = result.cohort.reindex(z.index)
                z.to_csv(tables / f"{stem}{suffix}.tsv", sep="\t")
            labels = result.y.reindex(run["abundance_pca"].scores.index)
            report.plot_pca_pair(run["abundance_pca"].scores, run["shap_pca"].scores, labels,
                                 figures / f"pca_shap_vs_abundance{suffix}.png",
                                 title=f"{p['model']} local explanation" + (f": {slug}" if slug else ""),
                                 var_abun=tuple(run["abundance_pca"].explained_variance_ratio),
                                 var_shap=tuple(run["shap_pca"].explained_variance_ratio),
                                 case_label=cohorts[0].case_label, control_label=cohorts[0].control_label)

        if per_cohort:
            for name, crun in local["per_cohort_runs"].items():
                slug = _safe(name)
                write_pca(crun, slug)
                pd.DataFrame({"sample": crun["clusters"].index, "cluster": crun["clusters"].to_numpy()}) \
                    .to_csv(tables / f"clusters_{slug}.tsv", sep="\t", index=False)
                crun["cluster_summary"].to_csv(tables / f"cluster_summary_{slug}.tsv", sep="\t")
                crun["elbow"].to_csv(tables / f"elbow_{slug}.tsv", sep="\t", index_label="k")
        else:
            write_pca(local)
            clusters = recl["clusters"] if use_recl else local["clusters"]
            summary = recl["cluster_summary"] if use_recl else local["cluster_summary"]
            pd.DataFrame({"sample": clusters.index, "cluster": clusters.to_numpy()}) \
                .to_csv(tables / "clusters.tsv", sep="\t", index=False)
            summary.to_csv(tables / "cluster_summary.tsv", sep="\t")
            local["elbow"].to_csv(tables / "elbow.tsv", sep="\t", index_label="k")
            if conf is not None:
                conf["crosstab"].to_csv(tables / "cluster_cohort.tsv", sep="\t")

        glob = st.session_state.get("global") or {}
        if glob.get("key") == key:
            for name, tab in glob["result"]["importance"].items():
                tab.to_csv(tables / f"importance_{_safe(name)}.tsv", sep="\t")
        val = st.session_state.get("validation") or {}
        if val.get("key") == key:
            _write_validation_tables(val, tables)

        sid = st.session_state.get("loc_subject")
        if sid not in result.shap.index:
            mask = (local["correct"] & (result.y == 1)).to_numpy()
            candidates = result.prob.index[mask]
            if not len(candidates):
                candidates = result.prob.index[(result.y == 1).to_numpy()]
            sid = result.prob.loc[candidates].idxmax()
        wf = waterfall_frame(result, sid, top_n=p["top_n"])
        report.plot_waterfall(wf, figures / f"waterfall_{_safe(sid)}.png", title=f"SHAP waterfall: {sid}")

        (root / "config.yaml").write_text(_config_text(source, cohorts, p, local["scheme"], eff_k,
                                                       explainer, per_cohort))
        if source.get("kind") == "upload":
            _copy_upload_tables(source, root)
        (root / "README.txt").write_text(_readme_text(source, result, local["scheme"], p["model"], eff_k,
                                                      explainer, per_cohort, local["transfer"], confounded))

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(root))
        return buf.getvalue()


run = st.session_state.get("last_local")
key = common.fingerprint()
if not run or run.get("key") != key:
    st.info(t("dl.no_run"))
    st.stop()

source = st.session_state.get("data_source") or {}
cohorts = common.get_cohorts()
p = run["params"]

st.title(t("dl.title"))
st.markdown(t("dl.intro"))
st.caption(t("dl.space_caption", space=common.output_space(p["model"])))

if st.button(t("dl.prepare"), key="prep_download"):
    with st.spinner(t("dl.spinner")):
        st.session_state["zip_bytes"] = _build_zip(source, cohorts, p)

zip_bytes = st.session_state.get("zip_bytes")
if zip_bytes is not None:
    st.download_button(t("dl.download"), data=zip_bytes, file_name="mbxai_local_results.zip",
                       mime="application/zip")
else:
    st.info(t("dl.hint"))

nav.next_step_button(Path(__file__).name)
