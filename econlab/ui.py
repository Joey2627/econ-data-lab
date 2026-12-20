"""Streamlit helpers shared by every page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from econlab.data import Dataset, to_csv_bytes

DATA_PAGE = "views/data.py"

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1200px;}
  h1 {font-weight: 700; letter-spacing: -0.02em;}
  .el-sub {color: #5b6470; font-size: 1.05rem; margin-top: -0.6rem; margin-bottom: 1.2rem;}
  .el-card {border: 1px solid #e3e7ee; border-radius: 10px; padding: 1rem 1.1rem;
            background: #ffffff; height: 100%;}
  .el-card h4 {margin: 0 0 0.3rem 0; font-size: 1.02rem;}
  .el-card p {margin: 0; color: #5b6470; font-size: 0.92rem;}
  .el-verdict {border-left: 4px solid #1f4e8c; background: #f3f6fb; padding: 0.7rem 1rem;
               border-radius: 4px; margin: 0.4rem 0 1rem 0;}
  .el-foot {color: #8a929c; font-size: 0.8rem; margin-top: 2rem;}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str = ""):
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="el-sub">{subtitle}</div>', unsafe_allow_html=True)


def verdict(text: str):
    st.markdown(f'<div class="el-verdict">{text}</div>', unsafe_allow_html=True)


def card(title: str, body: str):
    st.markdown(f'<div class="el-card"><h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True)


def get_dataset() -> Dataset | None:
    return st.session_state.get("dataset")


def set_dataset(ds: Dataset):
    st.session_state["dataset"] = ds


def require_dataset() -> Dataset:
    ds = get_dataset()
    if ds is None:
        st.info("No data loaded yet. Get World Bank data or upload a file first.")
        st.page_link(DATA_PAGE, label="Go to Data", icon=":material/database:")
        st.stop()
    return ds


def dataset_badge(ds: Dataset):
    kind = "Panel" if ds.is_panel else "Time series" if ds.time else "Cross-section"
    n_ent = f" · {ds.df[ds.entity].nunique()} units" if ds.entity else ""
    st.caption(f"**Data:** {ds.source} · {kind}{n_ent} · {len(ds.df):,} rows · "
               f"{len(ds.variables())} variables")


def pick_var(label: str, ds: Dataset, key: str, exclude=(), index: int = 0, **kw):
    opts = [v for v in ds.variables() if v not in exclude]
    if not opts:
        st.warning("No numeric variables left to choose from.")
        st.stop()
    return st.selectbox(label, opts, index=min(index, len(opts) - 1),
                        format_func=ds.label, key=key, **kw)


def pick_vars(label: str, ds: Dataset, key: str, exclude=(), default=None, **kw):
    opts = [v for v in ds.variables() if v not in exclude]
    default = [d for d in (default or []) if d in opts]
    return st.multiselect(label, opts, default=default, format_func=ds.label, key=key, **kw)


def pick_entity(ds: Dataset, key: str, label: str | None = None):
    """For time-series tools on panel data: choose which unit to analyze."""
    if not ds.entity:
        return None
    ents = ds.entities()
    return st.selectbox(label or f"Which {ds.entity}?", ents, key=key)


def fmt_table(t: pd.DataFrame, digits: int = 4):
    """Round numeric columns for display, keep text as is."""
    t = t.copy()
    for c in t.columns:
        if pd.api.types.is_float_dtype(t[c]):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:,.{digits}f}")
    return t


def show_coefs(t: pd.DataFrame, labels: dict | None = None, key: str = "coefs"):
    labels = labels or {}
    shown = t.rename(index=lambda i: labels.get(i, i))
    st.dataframe(fmt_table(shown), width="stretch")
    st.caption("Significance: \\*\\*\\* p<0.01, \\*\\* p<0.05, \\* p<0.1")


def show_stats(s: pd.DataFrame):
    v = s["Value"].map(lambda x: f"{x:,.4f}" if isinstance(x, (float, np.floating)) and not
                       float(x).is_integer() else (f"{int(x):,}" if isinstance(x, (int, float, np.number))
                                                   and not pd.isna(x) else str(x)))
    st.dataframe(v.rename("Value").to_frame(), width="stretch")


def downloads(name: str, tables: dict[str, pd.DataFrame], text: str | None = None):
    """Download buttons for result tables (CSV) and an optional plain-text summary."""
    cols = st.columns(len(tables) + (1 if text else 0))
    for col, (label, t) in zip(cols, tables.items()):
        col.download_button(f"⬇ {label} (CSV)", to_csv_bytes(t.reset_index()),
                            f"{name}_{label.lower().replace(' ', '_')}.csv", "text/csv",
                            key=f"dl_{name}_{label}", width="stretch")
    if text:
        cols[-1].download_button("⬇ Full output (TXT)", text.encode("utf-8"),
                                 f"{name}_summary.txt", "text/plain",
                                 key=f"dl_{name}_txt", width="stretch")


def footer():
    st.markdown('<div class="el-foot">EconLab · Data: World Bank World Development '
                'Indicators (CC BY 4.0) and user uploads · Models: statsmodels, linearmodels</div>',
                unsafe_allow_html=True)
