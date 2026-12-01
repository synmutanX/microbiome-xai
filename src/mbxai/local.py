"""
Local (per-subject) explanations: held-out SHAP, PCA of SHAP or abundance, k-means subtyping, waterfalls.

Port of the analysis half of scripts/reproduce_rynazal2023.py (and notebooks/06-09) into pure, tested
functions so the web app can call them without Streamlit or matplotlib. The guiding rule is the same
as in explain.py: a sample is only ever explained by a model that did not see it (leave-one-cohort-out
or stratified out-of-fold). The PCA and k-means settings reproduce the paper exactly (unscaled PCA,
k-means++ with n_init=10, max_iter=1000, cluster labels numbered 1..k); the one deliberate improvement
over the paper is bootstrap cluster stability in cluster_stability (mean adjusted Rand index).
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .io import Cohort, align_features, shared_feature_space
from .models import make_model

# ------------------------------------------------------------------- shap


_EXPLAINERS = ("path_dependent", "interventional")


def _check_explainer(explainer: str) -> None:
    """Reject unknown SHAP modes up front, naming both valid options in the error."""
    if explainer not in _EXPLAINERS:
        raise ValueError(f"unknown explainer '{explainer}', use 'path_dependent' or 'interventional'")


def shap_with_base(model: Pipeline, X_explain: pd.DataFrame, X_background: pd.DataFrame,
                   explainer: str = "path_dependent") -> tuple[pd.DataFrame, float, str]:
    """SHAP values (case class, samples x model features) for a fitted Pipeline, plus base value and output space.

    RF path-dependent TreeSHAP is exactly additive against predict_proba ("probability"); the
    LinearExplainer of the L1-logistic model is exactly additive against decision_function
    ("log-odds"), so base + sum(SHAP) reconstructs the per-sample model output in that space.
    explainer="interventional" switches the forest to the paper's setting: the explained set itself
    is the background, in the transformed space. That ties attributions to how the model scores
    perturbed feature combinations instead of to training-set co-occurrence, at the price of a
    small sampling error in the additivity. The option only changes TreeSHAP: the L1-logistic keeps
    its background-based LinearExplainer in both modes, by construction.
    """
    _check_explainer(explainer)
    Xt = model[:-1].transform(X_explain)
    clf = model[-1]
    if isinstance(clf, RandomForestClassifier):
        if explainer == "interventional":
            masker = shap.maskers.Independent(Xt, max_samples=len(Xt))  # explained set as background, as in the paper
            tree = shap.TreeExplainer(clf, data=masker)
        else:
            tree = shap.TreeExplainer(clf)
        values = np.asarray(tree.shap_values(Xt.to_numpy()))
        if values.ndim == 3:      # (n, features, classes) in recent SHAP, (classes, n, features) in older ones
            values = values[..., 1] if values.shape[-1] == 2 else values[1]
        base = float(np.atleast_1d(tree.expected_value)[-1])
        space = "probability"
    else:
        linear = shap.LinearExplainer(clf, model[:-1].transform(X_background).to_numpy())
        values = np.asarray(linear.shap_values(Xt.to_numpy()))
        base = float(np.atleast_1d(linear.expected_value).ravel()[-1])
        space = "log-odds"
    return pd.DataFrame(values, index=X_explain.index, columns=Xt.columns), base, space


@dataclass
class LocalResult:
    """One held-out explanation run: per-sample SHAP, model output, truth and bookkeeping."""

    shap: pd.DataFrame          # samples x taxa; 0.0 for taxa a fold model did not use
    base_value: pd.Series       # explainer base value, per sample
    output: pd.Series           # model output in output_space (probability or log-odds)
    prob: pd.Series             # predicted case probability
    y: pd.Series                # true label (0 = control, 1 = case)
    fold: pd.Series             # held-out cohort name (lodo) or fold id (oof)
    cohort: pd.Series           # cohort each sample belongs to
    X: pd.DataFrame             # relative abundance in the union feature space
    output_space: str
    model_name: str
    scheme: str
    explainer: str = "path_dependent"  # SHAP mode used for the forest folds; unused by linear models


@dataclass
class PCAResult:
    """PCA of a samples x features matrix, unscaled as in the paper."""

    scores: pd.DataFrame                  # samples x PC1..PCn
    loadings: pd.DataFrame                # features x PC1..PCn
    explained_variance_ratio: np.ndarray  # one value per component


def _fold_model(model_name: str, seed: int, model_kw: dict) -> Pipeline:
    """make_model with the kwargs it accepts; every other kwarg is set on the classifier step.

    Lets callers lower, e.g., n_estimators for an interactive app without changing make_model.
    """
    accepted = inspect.signature(make_model).parameters
    pipe_kw = {k: v for k, v in model_kw.items() if k in accepted}
    clf_kw = {k: v for k, v in model_kw.items() if k not in accepted}
    model = make_model(model_name, seed=seed, **pipe_kw)
    if clf_kw:
        model.set_params(**{f"clf__{k}": v for k, v in clf_kw.items()})
    return model


def held_out_shap(cohorts: list[Cohort], model_name: str, scheme: str = "lodo", n_splits: int = 5,
                  seed: int = 42, explainer: str = "path_dependent", **model_kw) -> LocalResult:
    """Explain and predict every sample with a model that did not see it.

    lodo trains on all other cohorts (needs >= 2); oof runs stratified K-fold inside each cohort
    and also works with a single one. All cohorts are aligned to the union feature space before any
    split, so a taxon a fold model did not use contributes exactly 0 and the tables line up across
    cohorts. Invariant: base_value + shap.sum(axis=1) == output.
    explainer selects the forest SHAP mode ("path_dependent" or "interventional", see
    shap_with_base; ignored for linear models) and is recorded on the returned result.
    """
    if scheme not in {"lodo", "oof"}:
        raise ValueError(f"unknown scheme '{scheme}', use 'lodo' or 'oof'")
    if scheme == "lodo" and len(cohorts) < 2:
        raise ValueError("lodo needs at least 2 cohorts; for a single cohort use scheme='oof'")
    _check_explainer(explainer)

    cols = shared_feature_space(cohorts)
    aligned = {c.name: align_features(c.X, cols) for c in cohorts}
    X_all = pd.concat([aligned[c.name] for c in cohorts])

    fold_specs: list[tuple[Cohort, pd.DataFrame, pd.Series, pd.DataFrame, str | int]] = []
    if scheme == "lodo":
        for t in cohorts:
            rest = [c for c in cohorts if c.name != t.name]
            X_train = pd.concat([aligned[c.name] for c in rest])
            y_train = pd.concat([c.y for c in rest])
            fold_specs.append((t, X_train, y_train, aligned[t.name], t.name))
    else:
        for c in cohorts:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for fold_id, (tr, te) in enumerate(cv.split(aligned[c.name], c.y)):
                fold_specs.append((c, aligned[c.name].iloc[tr], c.y.iloc[tr], aligned[c.name].iloc[te], fold_id))

    shap_parts: list[pd.DataFrame] = []
    base_parts: list[pd.Series] = []
    output_parts: list[pd.Series] = []
    prob_parts: list[pd.Series] = []
    fold_parts: list[pd.Series] = []
    cohort_parts: list[pd.Series] = []
    for t, X_train, y_train, X_test, fold_label in fold_specs:
        model = _fold_model(model_name, seed, model_kw).fit(X_train, y_train)
        sv, base, space = shap_with_base(model, X_test, X_train, explainer=explainer)
        prob = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
        output = prob if space == "probability" else pd.Series(model.decision_function(X_test), index=X_test.index)
        shap_parts.append(sv)
        base_parts.append(pd.Series(base, index=X_test.index))
        output_parts.append(output)
        prob_parts.append(prob)
        fold_parts.append(pd.Series(fold_label, index=X_test.index))
        cohort_parts.append(pd.Series(t.name, index=X_test.index))

    idx = X_all.index
    return LocalResult(
        shap=pd.concat(shap_parts).reindex(index=idx, columns=cols).fillna(0.0),
        base_value=pd.concat(base_parts).reindex(idx),
        output=pd.concat(output_parts).reindex(idx),
        prob=pd.concat(prob_parts).reindex(idx),
        y=pd.concat([c.y for c in cohorts]).reindex(idx),
        fold=pd.concat(fold_parts).reindex(idx),
        cohort=pd.concat(cohort_parts).reindex(idx),
        X=X_all,
        output_space=space,
        model_name=model_name,
        scheme=scheme,
        explainer=explainer,
    )


def correctly_predicted(result: LocalResult, threshold: float = 0.5) -> pd.Series:
    """Bool Series, True where the model's call matches the truth.

    The call is prob > threshold (strict, matching sklearn's predict on ties); as in the paper, PCA
    and clustering run on these subjects only.
    """
    predicted = (result.prob > threshold).astype(int)
    return pd.Series(predicted.to_numpy() == result.y.to_numpy(), index=result.prob.index)


# ------------------------------------------------- held-out transfer diagnostics


def fold_metrics(result: LocalResult, threshold: float = 0.5) -> pd.DataFrame:
    """Per-held-out-fold quality table: cohort, fold, n, n_cases, auc, frac_pred_case, in fold order.

    For lodo a fold IS a held-out cohort, so these rows double as the per-cohort numbers; for oof
    a fold is one stratified split inside a cohort and callers pool with cohort_metrics. auc is
    nan (not an exception) when a fold holds a single class: uploads can be degenerate and nan
    keeps the row complete. frac_pred_case uses the strict prob > threshold rule of
    correctly_predicted, so the two summaries always agree.
    """
    rows = []
    # (cohort, fold) pairs, not fold ids alone: oof fold numbers restart at 0 in every cohort
    for cohort, fold in dict.fromkeys(zip(result.cohort, result.fold)):
        mask = (result.cohort == cohort) & (result.fold == fold)
        prob, y = result.prob[mask], result.y[mask]
        auc = float(roc_auc_score(y, prob)) if y.nunique() == 2 else float("nan")
        rows.append({"cohort": str(cohort), "fold": fold,
                     "n": int(mask.sum()), "n_cases": int(y.sum()),
                     "auc": auc, "frac_pred_case": float((prob > threshold).mean())})
    return pd.DataFrame(rows, columns=["cohort", "fold", "n", "n_cases", "auc", "frac_pred_case"])


def cohort_metrics(result: LocalResult, threshold: float = 0.5) -> pd.DataFrame:
    """Per-cohort quality table pooling ALL held-out samples of a cohort (across its oof folds).

    Index is the cohort name; same columns as fold_metrics minus fold. For lodo this equals
    fold_metrics row by row (a fold is the whole cohort); for oof it is the pooled view, because
    transferability asks how a cohort fares overall, not per split.
    """
    rows = []
    for cohort in pd.unique(result.cohort):    # unique keeps the cohort order of the run
        mask = result.cohort == cohort
        prob, y = result.prob[mask], result.y[mask]
        auc = float(roc_auc_score(y, prob)) if y.nunique() == 2 else float("nan")
        rows.append({"cohort": cohort, "n": int(mask.sum()), "n_cases": int(y.sum()),
                     "auc": auc, "frac_pred_case": float((prob > threshold).mean())})
    return pd.DataFrame(rows, columns=["cohort", "n", "n_cases", "auc", "frac_pred_case"]).set_index("cohort")


def transferability(result: LocalResult, threshold_auc: float = 0.65) -> dict:
    """Does the held-out model transfer well enough for its local explanations to mean anything?

    warn fires when the pooled AUROC is below threshold_auc OR any single finite fold AUROC is:
    one fold at chance is already the "the model did not learn this cohort" case (e.g. the T2D
    run where one fold was all China cases near chance), so a good pooled score must not be
    allowed to hide it. Single-class folds contribute nan and are ignored by the nan-aware minimum.
    """
    pooled_auc = float(roc_auc_score(result.y, result.prob))
    aucs = fold_metrics(result)["auc"].to_numpy()
    finite = aucs[np.isfinite(aucs)]
    min_fold_auc = float(finite.min()) if finite.size else float("nan")
    warn = bool(pooled_auc < threshold_auc or (finite < threshold_auc).any())
    message = None
    if warn:
        message = (f"held-out AUROC {pooled_auc:.2f} (min fold {min_fold_auc:.2f}) is below "
                   f"{threshold_auc:.2f}: local explanations of a model that does not transfer "
                   "are not interpretable")
    return {"pooled_auc": pooled_auc, "min_fold_auc": min_fold_auc, "threshold": threshold_auc,
            "warn": warn, "message": message}


def cluster_cohort_association(result: LocalResult, clusters: pd.Series, v_threshold: float = 0.5,
                               purity_threshold: float = 0.9) -> dict:
    """Are the k-means clusters of the case subjects really cohort artefacts in disguise?

    clusters is a cluster_cases output (Series over CASE sample ids, labels 1..k); the cluster x
    cohort crosstab is judged two ways: Cramér's V for overall association and the dominant-cohort
    share of each cluster for one perfectly pure cluster. Either trigger sets confounded=True --
    the motivation is the run where one cluster was exactly the China cases. With a single cohort
    there is nothing to contrast, so confounding is reported as undefined (not confounded).
    """
    crosstab = pd.crosstab(clusters, result.cohort.reindex(clusters.index))
    share = {}
    for label in crosstab.index:
        row = crosstab.loc[label]
        share[int(label)] = float(row.max() / row.sum())
    if crosstab.shape[1] == 1:
        return {"crosstab": crosstab, "cramers_v": float("nan"), "dominant_share": share,
                "confounded": False, "reason": "single cohort: cluster-cohort confounding is not defined",
                "v_threshold": v_threshold, "purity_threshold": purity_threshold}
    n = int(crosstab.to_numpy().sum())
    chi2 = float(chi2_contingency(crosstab)[0])
    v = float(np.sqrt(chi2 / (n * (min(crosstab.shape) - 1))))
    reasons = []
    if v > v_threshold:
        reasons.append(f"Cramér's V {v:.2f} > {v_threshold}")
    reasons += [f"cluster {label} is {s:.0%} cohort {crosstab.loc[label].idxmax()}"
                for label, s in share.items() if s > purity_threshold]
    confounded = bool(reasons)
    if confounded:
        reason = "; ".join(reasons)
    else:
        reason = f"Cramér's V {v:.2f}; largest cluster-cohort share {max(share.values()):.0%}"
    return {"crosstab": crosstab, "cramers_v": v, "dominant_share": share, "confounded": confounded,
            "reason": reason, "v_threshold": v_threshold, "purity_threshold": purity_threshold}


# -------------------------------------------------------------------- pca


def _fit_pca(matrix: pd.DataFrame, n_components: int, seed: int) -> PCAResult:
    """PCA without scaling (paper setting); columns zero for every sample carry no signal and are dropped."""
    kept = matrix.loc[:, (matrix != 0).any()]
    pca = PCA(n_components=n_components, random_state=seed)
    scores = pca.fit_transform(kept)
    pcs = [f"PC{i + 1}" for i in range(pca.n_components_)]
    return PCAResult(scores=pd.DataFrame(scores, index=kept.index, columns=pcs),
                     loadings=pd.DataFrame(pca.components_.T, index=kept.columns, columns=pcs),
                     explained_variance_ratio=pca.explained_variance_ratio_)


def shap_pca(shap_df: pd.DataFrame, n_components: int = 2, seed: int = 0) -> PCAResult:
    """PCA on SHAP values, unscaled, as in the paper (all-zero SHAP columns dropped)."""
    return _fit_pca(shap_df, n_components, seed)


def abundance_pca(X: pd.DataFrame, transform: str = "log", seed: int = 0) -> PCAResult:
    """PCA on abundances for the side-by-side comparison the paper makes (Fig. 3).

    transform="log" is log10(X + 1e-5); "none" keeps the raw relative abundances (Fig. 3 used raw).
    """
    if transform == "log":
        matrix = np.log10(X + 1e-5)
    elif transform == "none":
        matrix = X
    else:
        raise ValueError(f"unknown transform '{transform}', use 'log' or 'none'")
    return _fit_pca(matrix, n_components=2, seed=seed)


# ---------------------------------------------------------------- clustering


def _make_kmeans(k: int, seed: int) -> KMeans:
    """k-means with the paper's settings (SHAPMAT); shared by elbow, clustering and stability checks."""
    return KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=1000, random_state=seed)


def _case_rows(scores: pd.DataFrame, case_mask: pd.Series | np.ndarray | Sequence) -> pd.DataFrame:
    """Rows of `scores` where case_mask is truthy; a Series is aligned by ID, anything else positional."""
    if isinstance(case_mask, pd.Series):
        mask = case_mask.reindex(scores.index).fillna(False).astype(bool).to_numpy()
    else:
        mask = np.asarray(case_mask, dtype=bool)
    return scores.loc[mask]


def elbow_silhouette(scores: pd.DataFrame, ks=range(1, 9), seed: int = 0) -> pd.DataFrame:
    """Inertia and silhouette for each k, to pick the number of clusters (silhouette undefined for k = 1)."""
    rows = []
    for k in ks:
        km = _make_kmeans(k, seed).fit(scores)
        sil = silhouette_score(scores, km.labels_) if k > 1 else np.nan
        rows.append({"inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows, index=pd.Index(list(ks), name="k"))


def cluster_cases(scores: pd.DataFrame, case_mask: pd.Series | np.ndarray | Sequence, k: int = 4,
                  seed: int = 0) -> pd.Series:
    """k-means labels 1..k for the case subjects only, indexed by the case sample IDs."""
    cases = _case_rows(scores, case_mask)
    km = _make_kmeans(k, seed).fit(cases)
    return pd.Series(km.labels_ + 1, index=cases.index, name="cluster")


def cluster_stability(scores: pd.DataFrame, case_mask: pd.Series | np.ndarray | Sequence, k: int,
                      n_boot: int = 50, seed: int = 0) -> dict:
    """How reproducible is the full-data clustering of the case subjects?

    Re-clusters n_boot random 80% subsets and reports the mean/min/max adjusted Rand index against
    the full-data labels (an improvement over the paper, which relied on the elbow heuristic alone).
    """
    cases = _case_rows(scores, case_mask)
    n_case = len(cases)
    if n_case < k or int(0.8 * n_case) < k:
        raise ValueError(f"k={k} needs at least {k} case samples in every 80% subsample; got {n_case} case "
                         f"samples (80% = {int(0.8 * n_case)}). Lower k or add case samples.")
    full_labels = pd.Series(_make_kmeans(k, seed).fit(cases).labels_, index=cases.index)
    rng = np.random.default_rng(seed)
    aris = []
    for rep in range(n_boot):
        idx = rng.choice(cases.index, size=int(0.8 * n_case), replace=False)
        km_sub = _make_kmeans(k, rep).fit(cases.loc[idx])
        aris.append(adjusted_rand_score(full_labels.loc[idx], km_sub.labels_))
    return {"n_boot": n_boot, "subsample_frac": 0.8, "mean_ari": float(np.mean(aris)),
            "min_ari": float(np.min(aris)), "max_ari": float(np.max(aris))}


# ----------------------------------------------------------------- summaries


def describe_clusters(result: LocalResult, clusters: pd.Series, top_n: int = 10,
                      meta: pd.DataFrame | None = None, meta_col: str | None = None) -> pd.DataFrame:
    """One row per cluster: size, probability stats and the top taxa by |mean SHAP| within it.

    Top taxa are ranked by absolute mean SHAP (signed means would mix case- and control-pushing
    taxa inside one cell; the paper's notebook sorted signed, this is the documented improvement).
    With meta/meta_col given, one f"{meta_col}_{value}" count column per cluster is added for the
    top 8 values across all clustered samples (TSV-friendly, no dict cells).
    """
    use_meta = meta is not None and meta_col is not None and meta_col in meta.columns
    labels = sorted(clusters.unique())
    if use_meta:
        vals = meta.reindex(clusters.index)[meta_col].astype(str)
        top_values = list(vals.value_counts().index[:8])
    rows = []
    for label in labels:
        members = clusters.index[clusters == label]
        mean_shap = result.shap.loc[members].mean()
        top = mean_shap.loc[mean_shap.abs().sort_values(ascending=False).index[:top_n]]
        probs = result.prob.loc[members]
        row = {"n": len(members), "mean_prob": float(probs.mean()), "median_prob": float(probs.median()),
               "top_taxa": ", ".join(top.index)}
        if use_meta:
            row.update({f"{meta_col}_{v}": int((vals.loc[members] == v).sum()) for v in top_values})
        rows.append(row)
    return pd.DataFrame(rows, index=pd.Index(labels, name="cluster"))


def waterfall_frame(result: LocalResult, sample_id: str, top_n: int = 10) -> pd.DataFrame:
    """Per-taxa breakdown for one subject: the top taxa by |SHAP| plus one pooled "other N taxa" row.

    Top taxa are picked by absolute SHAP so the pooled row does not mix directions; taxa a fold's
    prevalence filter dropped carry SHAP exactly 0 and are NEVER counted or pooled ("other N taxa"
    counts only this subject's non-zero contributors) — they add 0 to the sum, so base_value +
    cumulative still equals the subject's model output. df.attrs carries sample_id, base_value,
    output and output_space for the plot layer.
    """
    if sample_id not in result.shap.index:
        raise KeyError(f"sample '{sample_id}' is not part of this LocalResult")
    shap_row = result.shap.loc[sample_id]
    order = shap_row[shap_row != 0].abs().sort_values(ascending=False).index
    abundance = result.X.loc[sample_id]
    if len(order) > top_n:
        head, tail = order[:top_n], order[top_n:]
        rows = [[taxon, float(abundance[taxon]), float(shap_row[taxon])] for taxon in head]
        rows.append([f"other {len(tail)} taxa", float(abundance[tail].sum()), float(shap_row[tail].sum())])
    else:
        rows = [[taxon, float(abundance[taxon]), float(shap_row[taxon])] for taxon in order]
    df = pd.DataFrame(rows, columns=["taxon", "abundance", "shap"])
    df["cumulative"] = df["shap"].cumsum()
    df.attrs = {"sample_id": sample_id, "base_value": float(result.base_value.loc[sample_id]),
                "output": float(result.output.loc[sample_id]), "output_space": result.output_space}
    return df
