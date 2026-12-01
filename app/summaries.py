"""Plain-language summaries of the app's results (SPEC_UI M10.5 / M11.4).

Pure functions: numbers in, text out — no Streamlit rendering, so they are unit-testable without
an app. Every sentence comes from the locale files via t(key, lang=lang): `lang=None` (the default)
follows the session's language selector, and an explicit `lang` makes the output deterministic for
tests. Wording always describes the MODEL ("the model relied on", "pushed this prediction up"),
never causation or a clinical claim. The AUROC wording bands are defined here, in one place, and
reused by every page that shows an AUROC.
"""

from __future__ import annotations

import style
from i18n import t

# (threshold, wording band): the first band whose threshold the AUROC meets. One place only.
AUROC_BANDS: tuple[tuple[float, str], ...] = ((0.80, "strong"), (0.65, "moderate"), (0.0, "weak"))


def auroc_band(auc: float) -> str:
    """The wording band of an AUROC: strong (>= 0.80), moderate (0.65-0.80), weak (< 0.65)."""
    for threshold, band in AUROC_BANDS:
        if auc >= threshold:
            return band
    return "weak"


def _join_names(names: list[str], lang: str | None = None) -> str:
    """A short taxon list joined per the locale's list style; a fallback phrase when empty."""
    if not names:
        return t("list.none", lang=lang)
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return t("list.two", lang=lang, a=names[0], b=names[1])
    return t("list.many", lang=lang, all=t("list.sep", lang=lang).join(names[:-1]), last=names[-1])


def validation_summary(cohort: str, auc: float, ci_low: float, ci_high: float,
                       lang: str | None = None) -> str:
    """Plain-language sentence for one cohort's held-out AUROC, with its 95% CI."""
    return t("summary.validation", lang=lang, cohort=cohort, auc=style.fmt_dec2(auc),
             low=style.fmt_dec2(ci_low), high=style.fmt_dec2(ci_high),
             phrase=t(f"summary.band_{auroc_band(auc)}", lang=lang))


def transfer_summary(pooled_auc: float, min_fold_auc: float, warns: bool,
                     lang: str | None = None) -> str:
    """Plain-language verdict for the M7 transfer check (pooled + weakest held-out fold AUROC)."""
    key = "summary.transfer_warn" if warns else "summary.transfer_ok"
    return t(key, lang=lang, pooled=style.fmt_dec2(pooled_auc), min_fold=style.fmt_dec2(min_fold_auc))


def confounding_summary(cramers_v: float, lang: str | None = None) -> str:
    """Plain-language rephrase of the M7 cluster-vs-cohort confounding warning."""
    return t("summary.confounding", lang=lang, v=style.fmt_dec2(cramers_v))


def global_summary(cohort: str, top_taxa: list[str], lang: str | None = None) -> str:
    """Plain-language sentence for one cohort's global (mean |SHAP|) importance table."""
    return t("summary.global", lang=lang, cohort=cohort, taxa=_join_names(top_taxa, lang=lang))


def local_summary(subject: str, prob: float, case_label: str, up_taxa: list[str], down_taxa: list[str],
                  lang: str | None = None) -> str:
    """Plain-language sentence for one subject's held-out prediction and its biggest SHAP pushes."""
    return t("summary.local", lang=lang, subject=subject, prob=style.fmt_pct(prob), case_label=case_label,
             up=_join_names(up_taxa, lang=lang), down=_join_names(down_taxa, lang=lang))
