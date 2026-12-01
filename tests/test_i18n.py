"""Tests for the trilingual internationalisation layer (SPEC_UI M11.5).

Five groups: locale-file consistency (identical key sets and {placeholders}, no empty values), a
static check that no hard-coded user-facing string literals are passed to common Streamlit calls
outside the documented allow-list, summary functions producing text in each language, t()/key
existence, and an AppTest demo flow per language with a known translated title.
"""

from __future__ import annotations

import ast
import string
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
MAIN = APP_DIR / "streamlit_app.py"
LOCALES = APP_DIR / "locales"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import i18n  # noqa: E402
import summaries  # noqa: E402
from i18n import t  # noqa: E402


def _locale(lang: str) -> dict[str, str]:
    import yaml

    data = yaml.safe_load((LOCALES / f"{lang}.yaml").read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}


def _placeholders(text: str) -> set[str]:
    return {fname for _, fname, _, _ in string.Formatter().parse(text) if fname is not None}


# ----------------------------------------------------------------- locale file consistency
def test_locales_have_identical_keys() -> None:
    """en/ja/id must have exactly the same key sets (SPEC: identical key sets, English is source)."""
    locales = {lang: _locale(lang) for lang in i18n.LANGUAGES}
    keys = {lang: set(data) for lang, data in locales.items()}
    assert keys["en"] == keys["ja"] == keys["id"]
    assert keys["en"], "the en locale must not be empty"


def test_locales_have_identical_placeholders() -> None:
    """Every key has the same {placeholders} in all three locales (str.format would break otherwise)."""
    locales = {lang: _locale(lang) for lang in i18n.LANGUAGES}
    for key in sorted(locales["en"]):
        expected = _placeholders(locales["en"][key])
        for lang in ("ja", "id"):
            assert _placeholders(locales[lang][key]) == expected, (lang, key)


def test_locales_have_no_empty_values() -> None:
    """No key may hold an empty or whitespace-only value."""
    for lang in i18n.LANGUAGES:
        empty = [k for k, v in _locale(lang).items() if not v.strip()]
        assert not empty, (lang, empty)


def test_every_t_call_key_exists_in_en() -> None:
    """Every t("...") key used anywhere in app/ exists in the English locale (typos crash t())."""
    for py in sorted(APP_DIR.rglob("*.py")):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "t" and node.args and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                assert node.args[0].value in _locale("en"), (str(py), node.args[0].value)


# ----------------------------------------------------------------- static no-literals check
# Streamlit element calls whose positional string arguments (and label/help/title/placeholder
# kwargs) are user-facing prose. st.code/st.markdown-with-code are NOT scanned: code blocks and
# CLI commands stay in English on purpose.
UI_CALLS = {
    "title", "header", "subheader", "markdown", "caption", "button", "selectbox", "multiselect",
    "text_input", "number_input", "slider", "toggle", "checkbox", "radio", "tabs", "expander",
    "metric", "info", "warning", "error", "success", "page_link", "download_button", "popover",
    "spinner", "select_slider",
}
PROSE_KWARGS = {"label", "help", "title", "placeholder", "text", "caption"}
# Calls whose FIRST positional argument is a path/data, not prose.
SKIP_FIRST_POSITIONAL = {"page_link"}
# st.tabs positional lists are always labels; option lists of other calls are data values.
LIST_LABEL_CALLS = {"tabs"}

# Documented allow-list (relative path, call name, literal prefix). Entries:
# - About page: the two scientific citations stay verbatim in every language (references, DOI).
ALLOWLIST = {
    ("app/pages/1_About.py", "markdown", "- Rynazal et al. 2023"),
}


def _iter_literals(node: ast.AST, is_tabs: bool, skip: int = 0) -> list[str]:
    """The plain string literals among one call's arguments (tabs: also list elements)."""
    out: list[str] = []
    for arg in node.args[skip:]:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
            out.append(arg.value)
        elif is_tabs and isinstance(arg, (ast.List, ast.Tuple)):
            out.extend(el.value for el in arg.elts
                       if isinstance(el, ast.Constant) and isinstance(el.value, str) and el.value.strip())
    for kw in node.keywords:
        if kw.arg in PROSE_KWARGS and isinstance(kw.value, ast.Constant) \
                and isinstance(kw.value.value, str) and kw.value.value.strip():
            out.append(kw.value.value)
    return out


def test_no_hardcoded_ui_literals_in_app() -> None:
    """No user-facing string literals passed to common Streamlit calls outside the allow-list.

    Dynamic strings (t() calls, f-strings with data, data-value option lists) are not literals
    and pass by construction; this check catches new hard-coded English prose.
    """
    violations: list[str] = []
    for py in sorted(APP_DIR.rglob("*.py")):
        rel = str(py.relative_to(ROOT))
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "st"):
                continue
            call = node.func.attr
            if call not in UI_CALLS:
                continue
            skip = 1 if call in SKIP_FIRST_POSITIONAL else 0   # page_link's path positional
            for literal in _iter_literals(node, call in LIST_LABEL_CALLS, skip):
                if not any(rel == a and call == c and literal.startswith(p) for a, c, p in ALLOWLIST):
                    violations.append(f"{rel}:{call}:{literal[:60]!r}")
    assert not violations, "hard-coded UI literals (use i18n.t): " + "; ".join(violations)


# ----------------------------------------------------------------- summaries per language
@pytest.mark.parametrize("lang", ["en", "ja", "id"])
def test_summaries_each_language(lang: str) -> None:
    """Summary functions return non-trivial text in each language for typical inputs."""
    val = summaries.validation_summary("CohortA", 0.92, 0.86, 0.97, lang=lang)
    assert "0.92" in val and "CohortA" in val and "0.86" in val
    weak = summaries.validation_summary("CohortA", 0.55, 0.4, 0.7, lang=lang)
    assert "0.55" in weak and weak != val
    loc = summaries.local_summary("S1", 0.95, "Case", ["a", "b", "c"], ["d", "e"], lang=lang)
    assert "95.0%" in loc and "S1" in loc
    glob = summaries.global_summary("CohortA", ["x", "y", "z"], lang=lang)
    assert "CohortA" in glob and "x" in glob and "z" in glob
    tr = summaries.transfer_summary(0.5, 0.48, True, lang=lang)
    assert "0.50" in tr and "0.48" in tr
    tr_ok = summaries.transfer_summary(0.9, 0.85, False, lang=lang)
    assert "0.90" in tr_ok
    conf = summaries.confounding_summary(1.0, lang=lang)
    assert "1.00" in conf


def test_summaries_edge_inputs() -> None:
    """Edge inputs: empty taxon lists, boundary AUROC bands, two-item lists."""
    empty = summaries.local_summary("S", 0.0, "Case", [], [], lang="en")
    assert "none of the shown taxa" in empty and "0.0%" in empty
    assert "well" in summaries.validation_summary("C", 0.80, 0.7, 0.9)      # >= 0.80 -> strong
    assert "moderately" in summaries.validation_summary("C", 0.65, 0.5, 0.8)  # 0.65 -> moderate
    assert "struggles" in summaries.validation_summary("C", 0.649, 0.5, 0.8)  # < 0.65 -> weak
    two = summaries.global_summary("C", ["a", "b"], lang="en")
    assert "a" in two and "b" in two
    assert summaries.auroc_band(0.8) == "strong"
    assert summaries.auroc_band(0.7999) == "moderate"


# ----------------------------------------------------------------- AppTest per language
@pytest.mark.parametrize("lang", ["en", "ja", "id"])
def test_demo_flow_each_language(lang: str) -> None:
    """The demo flow (load demo -> small local run) is exception-free in each language, and the
    entry page renders the translated Home title."""
    at = AppTest.from_file(str(MAIN), default_timeout=600)
    at.session_state["lang"] = lang
    at.run()
    assert not at.exception, at.exception
    assert [el.value for el in at.title] == [t("home.title", lang=lang)]   # known translated title

    at.switch_page("pages/2_Data.py").run()
    assert not at.exception, at.exception
    at.button(key="load_demo").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["cohorts"]) == 3

    at.switch_page("pages/5_Local_explanation.py").run()
    assert not at.exception, at.exception
    at.number_input(key="loc_n_estimators").set_value(50)
    at.button(key="loc_run").click().run()
    assert not at.exception, at.exception
    assert at.session_state["last_local"]["key"] == at.session_state["data_key"]
    assert [el.value for el in at.title] == [t("loc.title", lang=lang)]     # page title follows the language
