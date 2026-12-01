"""One place for the app's visual constants (SPEC_UI M10.6).

Case vs control uses one colourblind-safe pair — Okabe & Ito (2008) vermilion / blue — identically
on every chart, together with different marker symbols so colour is never the only cue. Number
formatting lives here too so probabilities, AUROCs and p-values are formatted the same way on every
page (probabilities as %, everything score-like with two decimals).
"""

from __future__ import annotations

# Okabe-Ito: readable on light and dark themes, distinguishable under deuteranopia/protanopia.
CASE_COLOR = "#D55E00"      # vermilion — cases, "higher in case", upward SHAP pushes
CONTROL_COLOR = "#0072B2"   # blue — controls, "higher in control", downward SHAP pushes
INK_COLOR = "#52514e"       # neutral ink — arrows, totals
UNCLEAR_COLOR = "#9a9a9a"   # grey — "unclear" direction in importance charts
NEUTRAL_COLOR = "#c8c7c3"   # light grey — background points (controls in cluster view)

# Subgroup (cluster) colours: the remaining Okabe-Ito hues, cycled when k > 5.
CLUSTER_PALETTE = ["#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#F0E442"]

# Marker shapes: cases and controls differ in shape as well as colour (colour is never the only cue).
CASE_MARKER = "circle"
CONTROL_MARKER = "x"
NEUTRAL_MARKER = "circle"


def marker_for_color(color: str) -> str:
    """The marker symbol that belongs to a chart colour (case/control/other)."""
    if color == CASE_COLOR:
        return CASE_MARKER
    if color == CONTROL_COLOR:
        return CONTROL_MARKER
    return NEUTRAL_MARKER


def fmt_pct(x: float, digits: int = 1) -> str:
    """Probabilities as percentages, e.g. 0.953 -> '95.3%'."""
    return f"{100 * float(x):.{digits}f}%"


def fmt_dec2(x: float) -> str:
    """Two-decimal format for AUROC, p-values, ARI, Cramér's V, silhouette."""
    return f"{float(x):.2f}"
