"""Streamlit helpers shared by every page."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from econlab.data import Dataset, to_csv_bytes

DATA_PAGE = "views/data.py"
STATIC = "app/static"  # Streamlit serves ./static here (server.enableStaticServing)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

NAVY, NAVY2, TEAL, TEAL_DARK, GOLD, CORAL, SKY, VIOLET, LIME = (
    "#0B1F3A", "#13325B", "#14B8A6", "#0F766E", "#F5A524", "#F0616D", "#5DA9E9", "#A78BFA", "#84CC16")
INK, MUTED, LINE, SOFT = "#0F172A", "#64748B", "#E2E8F0", "#F6F8FB"

pio.templates["econlab"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=13),
    colorway=[TEAL, CORAL, SKY, GOLD, VIOLET, LIME, NAVY2, "#F472B6"],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#EEF2F7", linecolor=LINE, zerolinecolor=LINE, ticks=""),
    yaxis=dict(gridcolor="#EEF2F7", linecolor=LINE, zerolinecolor=LINE, ticks=""),
    hoverlabel=dict(bgcolor=NAVY, font=dict(color="white", family="Inter")),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    title=dict(font=dict(size=15, color=INK)),
))
pio.templates.default = "econlab"
TEMPLATE = "econlab"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, select,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], h1, h2, h3, h4, h5, h6 {{
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}}
.stApp {{ background: {SOFT}; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px; }}
h1, h2, h3 {{ letter-spacing: -0.025em; color: {INK}; }}
h1 {{ font-weight: 800 !important; }}
h2, h3 {{ font-weight: 750 !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Sidebar */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, {NAVY} 0%, #0E2747 100%);
  border-right: none;
}}
section[data-testid="stSidebar"] * {{ color: #CBD5E1; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{ border-color: #1E3A5F; }}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] *,
section[data-testid="stSidebar"] header * {{
  color: #7DD3C8 !important; font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
  font-weight: 700;
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{ border-radius: 10px; margin: 1px 0; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background: #16365F; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{
  background: rgba(20,184,166,0.16);
  box-shadow: inset 3px 0 0 {TEAL};
}}
section[data-testid="stSidebar"] a[aria-current="page"] * {{ color: #FFFFFF !important; font-weight: 600; }}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
  border-radius: 10px; font-weight: 600; border: 1px solid {LINE};
  transition: all .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: {TEAL}; color: {TEAL_DARK}; transform: translateY(-1px);
}}
.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, {TEAL_DARK}, {TEAL}); border: none; color: white;
  box-shadow: 0 6px 16px -6px rgba(15,118,110,.55);
}}
.stButton > button[kind="primary"]:hover {{ color: white; filter: brightness(1.05); }}

/* Bordered containers, tabs, tables, metrics */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  border-radius: 14px;
}}
div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {{
  background: white;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; padding: 10px 14px; }}
.stTabs [aria-selected="true"] {{ color: {TEAL_DARK}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; background: white; }}
[data-testid="stMetric"] {{
  background: white; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 18px;
}}
[data-testid="stMetricValue"] {{ font-weight: 800; color: {NAVY}; }}
[data-testid="stExpander"] details {{ border-radius: 12px; background: white; }}
[data-testid="stPlotlyChart"] {{ background: white; border: 1px solid {LINE}; border-radius: 14px; padding: 6px; }}

/* Page banner */
.el-banner {{
  position: relative; overflow: hidden; display: flex; align-items: center; gap: 28px;
  background: radial-gradient(1200px 300px at 100% 0%, rgba(20,184,166,.18), transparent 60%),
              linear-gradient(120deg, {NAVY} 0%, {NAVY2} 100%);
  color: white; border-radius: 20px; padding: 28px 34px; margin-bottom: 22px;
  box-shadow: 0 20px 40px -24px rgba(11,31,58,.6);
}}
.el-banner .txt {{ flex: 1; min-width: 0; }}
.el-banner .eyebrow {{
  display: inline-block; font-size: .72rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: #7DD3C8; margin-bottom: 6px;
}}
.el-banner h1 {{ color: white !important; font-size: 2.05rem; margin: 0 0 6px 0; padding: 0; line-height: 1.15; }}
.el-banner p {{ color: #C3D0E0; font-size: 1.02rem; margin: 0; max-width: 680px; }}
.el-banner img {{
  width: 230px; border-radius: 12px; box-shadow: 0 12px 30px -10px rgba(0,0,0,.5);
  border: 3px solid rgba(255,255,255,.08); background: white;
}}
@media (max-width: 860px) {{ .el-banner img {{ display: none; }} }}

/* Verdict / callout */
.el-verdict {{
  border-left: 4px solid {TEAL}; background: linear-gradient(90deg, #ECFDF9, #FFFFFF);
  padding: .8rem 1.1rem; border-radius: 10px; margin: .5rem 0 1rem 0; color: {INK};
  border-top: 1px solid #D5F5EF; border-right: 1px solid #D5F5EF; border-bottom: 1px solid #D5F5EF;
}}

/* Interpretation card */
[class*="st-key-interp"] {{
  background: linear-gradient(180deg, #F0F9FF, #FFFFFF); border: 1px solid #CFE3F5;
  border-left: 4px solid {NAVY2}; border-radius: 12px; padding: 1rem 1.2rem .4rem 1.2rem;
  margin: .4rem 0 1.2rem 0;
}}
[class*="st-key-interp"] .el-interp-title {{
  font-weight: 700; color: {NAVY}; font-size: 1.02rem; margin-bottom: .2rem;
}}
[class*="st-key-interp"] li {{ margin-bottom: .35rem; line-height: 1.5; }}

/* Footer */
.el-footer {{
  margin-top: 56px; padding: 28px 30px; border-radius: 18px; background: {NAVY}; color: #94A3B8;
  display: grid; grid-template-columns: 1.4fr 1fr 1fr; gap: 24px; font-size: .88rem;
}}
.el-footer b {{ color: white; display: block; margin-bottom: 6px; }}
.el-footer a {{ color: #7DD3C8; text-decoration: none; }}
@media (max-width: 760px) {{ .el-footer {{ grid-template-columns: 1fr; }} }}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def static_url(name: str) -> str:
    return f"{STATIC}/{name}"


def header(title: str, subtitle: str = "", image: str | None = None, eyebrow: str = ""):
    img = f'<img src="{static_url(image)}" alt="">' if image else ""
    eb = f'<span class="eyebrow">{eyebrow}</span>' if eyebrow else ""
    st.markdown(f'<div class="el-banner"><div class="txt">{eb}<h1>{title}</h1>'
                f'<p>{subtitle}</p></div>{img}</div>', unsafe_allow_html=True)


def verdict(text: str):
    st.markdown(f'<div class="el-verdict">{text}</div>', unsafe_allow_html=True)


def interpretation(points: list[str], key: str = "main", title: str = "What the results mean"):
    """Plain-language reading of the results, plus a paragraph to copy into a report."""
    from econlab.interpret import as_paragraph
    if not points:
        return
    with st.container(key=f"interp_{key}"):
        st.markdown(f'<div class="el-interp-title">💡 {title}</div>', unsafe_allow_html=True)
        st.markdown("\n".join(f"- {p}" for p in points))
        with st.expander("Copy a write-up for your report"):
            st.code(as_paragraph(points), language=None, wrap_lines=True)


def card(title: str, body: str):
    st.markdown(f'<div class="el-card"><h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True)


def photo(stem: str) -> str | None:
    """URL of a photo you add to static/ (e.g. static/photo_hero.jpg), if there is one."""
    for ext in ("jpg", "jpeg", "png", "webp"):
        if (STATIC_DIR / f"{stem}.{ext}").exists():
            return static_url(f"{stem}.{ext}")
    return None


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


def stat_tiles(s: pd.DataFrame, keys: list[str]):
    """Headline model statistics as a row of metric tiles."""
    keys = [k for k in keys if k in s.index]
    for col, k in zip(st.columns(len(keys)), keys):
        v = s.loc[k, "Value"]
        if k.startswith("Prob") and isinstance(v, (float, np.floating)):
            txt = "< 0.0001" if v < 1e-4 else f"{v:.4f}"
        elif isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
            txt = f"{int(v):,}"
        else:
            txt = f"{float(v):.3f}"
        col.metric(k.replace("Prob (F statistic)", "p-value (F test)"), txt)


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
    st.markdown("""
<div class="el-footer">
  <div><b>EconLab</b>Economic data and econometrics in the browser: World Bank indicators,
  your own files, and the models economists use every day.</div>
  <div><b>Data</b>World Bank, World Development Indicators (CC BY 4.0).<br>
  Uploaded files stay in your session and are never stored.</div>
  <div><b>Built with</b><a href="https://www.statsmodels.org" target="_blank">statsmodels</a> ·
  <a href="https://bashtage.github.io/linearmodels/" target="_blank">linearmodels</a> ·
  <a href="https://streamlit.io" target="_blank">Streamlit</a><br>
  <a href="https://github.com/Joey2627/econ-data-lab" target="_blank">Source code on GitHub</a></div>
</div>""", unsafe_allow_html=True)
