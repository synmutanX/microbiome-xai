"""Data page: load demo, public MLRepo, curatedMetagenomicData, or uploaded cohorts."""

from __future__ import annotations

import re
import sys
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

from mbxai import service  # noqa: E402

ROOT = common.ROOT
# MLRepo downloads live outside the repo so no session ever writes into the checkout.
CACHE = Path.home() / ".cache" / "mbxai"

_CMD_CONFIGS = {"CRC": "crc_curatedMetagenomicData.yaml", "IBD": "ibd_curatedMetagenomicData.yaml"}
_CMD_LABELS = {"CRC": "CRC (curatedMetagenomicData)", "IBD": "IBD (curatedMetagenomicData)"}


def _values(raw: str) -> list[str]:
    """Comma-separated input -> stripped, non-empty list of values."""
    return [v.strip() for v in raw.split(",") if v.strip()]


def _sanitize(name: str) -> str:
    """A filename that is safe to write into the per-session work dir."""
    return re.sub(r"[^\w.\-]+", "_", name)


def _load_cmd(short: str, export_dir: str) -> None:
    """Load cohorts from a local curatedMetagenomicData export directory (short: "CRC" or "IBD")."""
    cfg_path = ROOT / "configs" / _CMD_CONFIGS[short]
    try:
        config = yaml.safe_load(cfg_path.read_text())
        with st.spinner(t("common.spinner_loading")):
            cohorts = service.load_cohorts_from_config(config, data_root=export_dir)
    except (OSError, ValueError, KeyError) as e:
        st.error(t("data.err_cmd", e=e))
        return
    common.set_cohorts(cohorts, {"kind": "config", "label": _CMD_LABELS[short], "config_path": str(cfg_path),
                                 "data_root": export_dir})
    st.success(t("common.loaded", n=len(cohorts), m=sum(c.n for c in cohorts)))


st.title(t("data.title"))
st.caption(t("data.caption"))

demo_tab, public_tab, upload_tab = st.tabs([t("data.tab_demo"), t("data.tab_public"), t("data.tab_upload")])

with demo_tab:
    st.markdown(t("data.demo_desc"))
    if st.button(t("data.load_demo"), key="load_demo"):
        common.load_demo()

with public_tab:
    st.markdown(t("data.public_desc", cache=CACHE))
    left, right = st.columns(2)
    if left.button(t("data.load_t2d"), key="load_t2d"):
        common.load_public_example(["karlsson", "qin2012"], ROOT / "configs" / "t2d_sweden_china.yaml")
    if right.button(t("data.load_cirrhosis"), key="load_cirrhosis"):
        common.load_public_example(["qin2014"], ROOT / "configs" / "cirrhosis_china.yaml")

    with st.expander(t("data.cmd_expander"), expanded=False):
        st.markdown(t("data.cmd_desc"))
        st.code(
            "Rscript scripts/export_curatedMetagenomicData.R data/cmd_crc\n"
            "Rscript scripts/export_curatedMetagenomicData.R data/cmd_ibd IBD",
            language="bash",
        )
        # translated options ARE the values (no format_func: it runs outside the script context in
        # AppTest state replay, where t() would fall back to English and break the widget)
        choice = st.selectbox(t("data.cmd_dataset"), [t("data.cmd_crc"), t("data.cmd_ibd")], key="cmd_choice")
        short = "CRC" if choice == t("data.cmd_crc") else "IBD"
        export_dir = st.text_input(t("data.cmd_dir"), value="data/cmd_crc", key="cmd_dir")
        if st.button(t("data.cmd_load"), key="load_cmd"):
            _load_cmd(short, export_dir.strip())

with upload_tab:
    st.markdown(t("data.upload_desc"))
    up_ab = st.file_uploader(t("data.up_abundance"), key="up_abundance")
    up_meta = st.file_uploader(t("data.up_metadata"), key="up_metadata")
    taxa_rows = st.toggle(t("data.up_taxa_rows"), value=True, key="up_taxa_rows")
    sample_col = st.text_input(t("data.up_sample_col"), value="sample_id", key="up_sample_col")
    label_col = st.text_input(t("data.up_label_col"), value="study_condition", key="up_label_col")
    case_values = st.text_input(t("data.up_case_values"), value="case", key="up_case_values")
    control_values = st.text_input(t("data.up_control_values"), value="control", key="up_control_values")
    cohort_col = st.text_input(t("data.up_cohort_col"), value="", key="up_cohort_col")
    if st.button(t("data.load_upload"), key="load_upload"):
        if up_ab is None or up_meta is None:
            st.error(t("data.err_both"))
        else:
            try:
                # SPEC: a new upload deletes the previous per-session temp dir first (fresh_work_dir does
                # that) — nothing from an earlier upload is reused.
                work = common.fresh_work_dir()
                ab_path = work / _sanitize(up_ab.name)
                meta_path = work / _sanitize(up_meta.name)
                ab_path.write_bytes(up_ab.getvalue())
                meta_path.write_bytes(up_meta.getvalue())
                cohorts = service.load_cohorts_from_upload(
                    str(ab_path), str(meta_path), sample_col.strip() or None, label_col.strip(),
                    _values(case_values), _values(control_values), cohort_col=cohort_col.strip() or None,
                    samples_as_rows=not taxa_rows)
            except ValueError as e:
                st.error(t("data.err_upload", e=e))
            else:
                common.set_cohorts(cohorts, {"kind": "upload", "label": f"Upload: {up_ab.name}",
                                             "abundance": ab_path.name, "metadata": meta_path.name,
                                             "sample_column": sample_col.strip() or None,
                                             "label_column": label_col.strip(),
                                             "case_values": _values(case_values),
                                             "control_values": _values(control_values),
                                             "cohort_column": cohort_col.strip() or None,
                                             "samples_as_rows": not taxa_rows})
                st.success(t("common.loaded", n=len(cohorts), m=sum(c.n for c in cohorts)))

cohorts = common.get_cohorts()
if cohorts is not None:
    st.divider()
    st.subheader(t("data.summary_title"))
    summaries = [c.summary() for c in cohorts]
    m_cohorts, m_samples, m_cases, m_controls = st.columns(4)
    m_cohorts.metric(t("data.metric_cohorts"), len(cohorts))
    m_samples.metric(t("data.metric_samples"), sum(s["n"] for s in summaries))
    m_cases.metric(t("data.metric_cases"), sum(s["cases"] for s in summaries))
    m_controls.metric(t("data.metric_controls"), sum(s["controls"] for s in summaries))
    offenders = [c for c in cohorts if c.y.sum() < 10 or (1 - c.y).sum() < 10]
    for c in offenders:
        st.error(t("data.err_min", name=c.name, cases=int(c.y.sum()), controls=int((1 - c.y).sum())))
    if not offenders:
        st.success(t("data.ok_min"))
    common.warn_if_big(cohorts)
    with st.expander(t("data.show_summary")):
        st.dataframe(pd.DataFrame(summaries).set_index("cohort"))

nav.next_step_button(Path(__file__).name)
