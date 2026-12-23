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
/* Inter is served from ./static/fonts (SIL OFL 1.1, see static/fonts/OFL.txt), not Google
   Fonts, so visitors' browsers make no third-party requests (see the privacy policy). */
@font-face {{ font-family: 'Inter'; font-style: normal; font-weight: 400 800; font-display: swap;
  src: url('{STATIC}/fonts/inter-latin.woff2') format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304,
    U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD; }}
@font-face {{ font-family: 'Inter'; font-style: normal; font-weight: 400 800; font-display: swap;
  src: url('{STATIC}/fonts/inter-latin-ext.woff2') format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308,
    U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113,
    U+2C60-2C7F, U+A720-A7FF; }}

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
/* Hide the hosting toolbar (Fork, GitHub, menu); keep the sidebar button for phones */
[data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], .stAppDeployButton, #MainMenu {{ display: none !important; }}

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

/* Research question banner and answer */
.el-rq {{
  background: {NAVY}; color: #E2E8F0; border-radius: 12px; padding: .7rem 1.1rem;
  margin: .2rem 0 1rem 0; font-size: .92rem;
}}
.el-rq b {{ color: white; }}
.el-rq .el-rq-tag {{
  color: #7DD3C8; font-weight: 700; font-size: .72rem; letter-spacing: .08em;
  text-transform: uppercase; display: block; margin-bottom: .15rem;
}}
.el-answer {{
  border-radius: 12px; padding: .85rem 1.15rem; margin: .4rem 0 1.1rem 0; border: 1px solid;
}}
.el-answer .el-answer-h {{ font-weight: 700; font-size: 1.02rem; margin-bottom: .25rem; }}
.el-answer .el-answer-q {{ color: {MUTED}; font-size: .85rem; margin-bottom: .35rem; }}
.el-answer.supported, .el-answer.found {{ background: #ECFDF5; border-color: #A7F3D0; }}
.el-answer.partial {{ background: #FFFBEB; border-color: #FDE68A; }}
.el-answer.contradicted {{ background: #FEF2F2; border-color: #FECACA; }}
.el-answer.not_supported, .el-answer.none, .el-answer.na {{ background: #F8FAFC; border-color: #E2E8F0; }}
[class*="st-key-cred"] {{
  border: 1px solid #E2E8F0; border-radius: 12px; padding: 1rem 1.2rem .6rem 1.2rem;
  background: white; margin: .6rem 0 1.2rem 0;
}}
.el-grade {{
  display: inline-block; padding: .15rem .65rem; border-radius: 999px; font-weight: 700;
  font-size: .85rem; margin-left: .5rem;
}}
.el-grade.Strong {{ background: #D1FAE5; color: #065F46; }}
.el-grade.Moderate {{ background: #FEF3C7; color: #92400E; }}
.el-grade.Weak {{ background: #FEE2E2; color: #991B1B; }}

/* Advisor */
.el-fit {{
  display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-weight: 700;
  font-size: .8rem; margin-right: .35rem;
}}
.el-fit.good {{ background: #D1FAE5; color: #065F46; }}
.el-fit.mid {{ background: #FEF3C7; color: #92400E; }}
.el-fit.bad {{ background: #FEE2E2; color: #991B1B; }}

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


# --- research question and credibility --------------------------------------------------

RQ_PAGE = "views/research.py"
CRED_PAGE = "views/credibility.py"
ADVISOR_PAGE = "views/advisor.py"
METHODS_PAGE = "views/methodology.py"


def get_rq() -> dict | None:
    rq = st.session_state.get("rq")
    return rq if rq and rq.get("y") else None


def _bold_html(text: str) -> str:
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def research_banner(ds: Dataset | None = None):
    """The research question at the top of an estimation page."""
    from econlab.research import hypotheses
    rq = get_rq()
    labels = ds.labels if ds else {}
    if not rq:
        st.page_link(RQ_PAGE, label="State a research question first: results will then be "
                     "checked against it", icon=":material/help:")
        return
    _, h1 = hypotheses(rq, labels)
    st.markdown(f'<div class="el-rq"><span class="el-rq-tag">Your research question</span>'
                f'<b>{rq["question"]}</b><br>Hypothesis: {h1}</div>', unsafe_allow_html=True)


def record_run(kind: str):
    """Count estimations per page (specification search) and when the first one ran."""
    import time
    runs = st.session_state.setdefault("runs", {})
    first = st.session_state.setdefault("first_run", {})
    runs[kind] = runs.get(kind, 0) + 1
    first.setdefault(kind, time.time())
    st.session_state.pop(f"robust_{kind}", None)


def rq_answer(kind: str, out, y_used: str | None, ds: Dataset):
    from econlab.research import answer
    a = answer(get_rq(), kind, out, y_used, ds.labels)
    st.session_state.setdefault("answers", {})[kind] = a
    if a is None:
        return None
    st.markdown(f'<div class="el-answer {a["status"]}"><div class="el-answer-q">Answer to: '
                f'{get_rq()["question"]}</div><div class="el-answer-h">{a["headline"]}</div>'
                f'{_bold_html(a["detail"])}</div>', unsafe_allow_html=True)
    return a


def credibility(kind: str, title: str, checks: list, robustness=None):
    """Score card. `robustness` is an optional callable returning (table, Check)."""
    from econlab import credibility as cred
    rq = get_rq()
    runs = st.session_state.get("runs", {}).get(kind, 1)
    first = st.session_state.get("first_run", {}).get(kind)
    rob_key = f"robust_{kind}"
    rob = st.session_state.get(rob_key)
    if rob is not None and rob[0] != title:
        rob = None
    allc = cred.transparency(rq, runs, first) + list(checks) + ([rob[2]] if rob else [])
    sc, grade = cred.score(allc)
    st.session_state.setdefault("cred", {})[kind] = {
        "title": title, "score": sc, "grade": grade, "checks": allc,
        "answer": st.session_state.get("answers", {}).get(kind),
        "robustness": rob[1] if rob else None}
    with st.container(key=f"cred_{kind}"):
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"#### 🛡️ Research credibility <span class='el-grade {grade}'>{grade}</span>",
                    unsafe_allow_html=True)
        c2.metric("Score", f"{sc} / 100")
        st.progress(sc / 100)
        n = {s: sum(c.status == s for c in allc) for s in ("pass", "warn", "fail")}
        st.caption(f"✅ {n['pass']} passed · ⚠️ {n['warn']} warnings · ❌ {n['fail']} problems. "
                   "The score is a guide to how much weight the result can bear, not a verdict "
                   "on the research.")
        order = {"fail": 0, "warn": 1, "pass": 2, "info": 3}
        frame = cred.to_frame(sorted(allc, key=lambda c: order[c.status]))
        st.dataframe(frame, hide_index=True, width="stretch",
                     column_config={"": st.column_config.TextColumn(width="small"),
                                    "Finding": st.column_config.TextColumn(width="large"),
                                    "What to do": st.column_config.TextColumn(width="large")})
        if robustness is not None:
            if st.button("Run robustness checks", key=f"rob_btn_{kind}",
                         icon=":material/verified:",
                         help="Re-estimates the model in several reasonable ways and checks "
                              "whether the key result survives."):
                with st.spinner("Re-estimating..."):
                    try:
                        table, chk = robustness()
                        st.session_state[rob_key] = (title, table, chk)
                    except Exception as err:
                        st.error(f"Robustness checks failed: {err}")
                        return
                st.rerun()
            if rob:
                st.markdown("**Robustness checks**")
                st.dataframe(fmt_table(rob[1]), hide_index=True, width="stretch")
        robustness_suggestions(kind, allc)
        st.page_link(CRED_PAGE, label="See the full credibility report for all your models",
                     icon=":material/fact_check:")


# --- the advisor ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Profiling the data...", max_entries=8)
def _profile(df: pd.DataFrame, time, entity, labels: tuple):
    from econlab import advisor
    return advisor.profile(df, time, entity, dict(labels))


def get_profile(ds: Dataset | None = None):
    """The advisor's profile of the current data (cached while the data stay the same)."""
    ds = ds or get_dataset()
    if ds is None:
        return None
    return _profile(ds.df, ds.time, ds.entity, tuple(sorted(ds.labels.items())))


FIT_COLOR = {"Best fit": "good", "Good choice": "good", "Possible": "mid", "Do first": "mid", "Weak fit": "bad",
             "Not suitable": "bad"}


def advisor_note(kind: str, ds: Dataset):
    """A one-line verdict on whether this page's model suits the data and the question."""
    from econlab import advisor
    try:
        prof = get_profile(ds)
        rec = advisor.fit_for(kind, prof, get_rq())
    except Exception:
        return
    if rec is None:
        return
    best = advisor.recommend(prof, get_rq())[0]
    color = FIT_COLOR.get(rec.fit, "mid")
    with st.expander(f"🧭 Advisor: **{rec.fit}** for your data"
                     + (" and research question" if get_rq() else "") + f" ({rec.score}/100)"
                     + ("" if best.kind == kind or best.score <= rec.score
                        else f" · best fit: {best.title}"), expanded=False):
        st.markdown(f'<span class="el-fit {color}">{rec.fit}</span> '
                    f"{_bold_html(rec.what[0].upper() + rec.what[1:])}.",
                    unsafe_allow_html=True)
        if rec.why:
            st.markdown("**Why it fits**\n" + "\n".join(f"- {w}" for w in rec.why))
        if rec.cautions:
            st.markdown("**Watch out**\n" + "\n".join(f"- {w}" for w in rec.cautions))
        if rec.settings:
            st.markdown("**Suggested settings**\n" + "\n".join(f"- {w}" for w in rec.settings))
        st.page_link(ADVISOR_PAGE, label="Compare all methods for your data",
                     icon=":material/explore:")


def explain_tests(table: pd.DataFrame, key: str = "tests",
                  title: str = "What these tests mean", general: bool = False):
    """Each test in `table`: what it checks, its null hypothesis, and what your result says.

    general: explain each kind of test once, without reading individual results."""
    from econlab import explain
    if general and table is not None and "Test" in table.columns:
        table = table.drop_duplicates("Test")[["Test"]].assign(**{"p-value": np.nan,
                                                                   "Statistic": np.nan})
    e = explain.explain(table)
    if e.empty:
        return
    with st.expander(f"💡 {title}"):
        for _, r in e.iterrows():
            st.markdown(f"**{r['Test']}** · {r['What it checks']}  \n"
                        f"*H0: {r['Null hypothesis (H0)']}*  \n{r['Your result']}")


def robustness_suggestions(kind: str, checks: list | None = None):
    """Robustness checks worth running for this model, given the data and the checks."""
    from econlab import advisor
    try:
        prof = get_profile()
        spec = (st.session_state.get("recipe_models", {}).get(kind) or {}).get("spec")
        plan = advisor.robustness_plan(kind, prof, get_rq(), checks, spec)
    except Exception:
        return
    if not plan:
        return
    with st.expander(f"🧪 Suggested robustness checks ({len(plan)})"):
        t = pd.DataFrame(plan)
        t["Automatic"] = t["Automatic"].map({True: "✓ automatic", False: "by hand"})
        t = t[["Automatic", "Check", "Why", "How"]]
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={"Why": st.column_config.TextColumn(width="large"),
                                    "How": st.column_config.TextColumn(width="large")})
        st.caption("✓ automatic: the Run robustness checks button above does it for you. The "
                   "others are worth doing by hand and reporting in a robustness section.")


def ai_key() -> str | None:
    """The Anthropic API key, if the app has one (Streamlit secrets or environment)."""
    from econlab import ai
    try:
        return ai.api_key(st.secrets)
    except Exception:
        return ai.api_key(None)


# --- reproducibility and publication ----------------------------------------------------

PUBLISH_PAGE = "views/publish.py"


def record_model(kind: str, title: str, code: str, spec: dict | None = None,
                 data=None, out=None):
    """Remember how the latest result of this kind was produced, and on which data.

    code: Python block for the replication script. spec + data: what the Stata and R
    versions need (settings and the exact estimation sample). out: the result, whose
    estimates are printed next to the Stata/R code for checking.
    """
    from econlab.statar import reference
    ds = get_dataset()
    if spec is not None and out is not None:
        spec = {**spec, "ref": reference(kind, out), "nobs": getattr(out, "nobs", None)}
    st.session_state.setdefault("recipe_models", {})[kind] = {
        "kind": kind, "title": title, "code": code, "spec": spec, "data": data,
        "origin": (ds.origin or {}).get("id"), "steps": tuple(ds.steps)}


def pin_button(kind: str, out, col_kwargs: list[dict]):
    """'Add to publication table' for the result on screen."""
    from econlab.publish import column_from
    m = st.session_state.get("recipe_models", {}).get(kind)
    if m is None:
        return
    ds = get_dataset()
    pins = st.session_state.setdefault("pins", [])
    c1, c2 = st.columns([1, 2], vertical_alignment="center")
    if c1.button("Add to publication table", key=f"pin_{kind}", icon=":material/push_pin:",
                 help="Collect models side by side in one journal-style table (LaTeX, Word, "
                      "HTML) on the Publish page."):
        cols = [column_from(kind, out, ds.labels, **kw) for kw in col_kwargs]
        pins.append({**m, "cols": col_kwargs, "columns": cols})
        st.toast(f"Added {len(cols)} column(s) to the publication table.", icon="📌")
    n = sum(len(p["cols"]) for p in pins)
    if n:
        c2.page_link(PUBLISH_PAGE, label=f"Publication table: {n} column(s). Open Publish",
                     icon=":material/article:")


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


def describe_step(step: str | None) -> str:
    """A step's code in words, when the caller gave no note."""
    import re
    s = step or ""
    m = re.search(r"cleaning\.(\w+)\(", s)
    words = {
        "fill_missing": "Filled in missing values", "treat_outliers": "Treated outliers",
        "filter_rows": "Restricted the sample", "drop_columns": "Removed variables",
        "rename_column": "Renamed a variable", "to_numeric": "Converted columns to numbers",
        "balance_panel": "Kept a balanced panel", "drop_duplicates": "Removed duplicate rows",
        "dummies_from_column": "Created dummy variables", "period_dummy": "Created a period dummy",
        "condition_dummy": "Created a dummy variable", "interaction": "Created an interaction term",
        "add_index": "Built a composite index",
        "complete_cases": "Kept complete cases",
    }
    if m:
        return words.get(m.group(1), m.group(1).replace("_", " ").capitalize()) + "."
    if "merge_data(" in s:
        return "Added variables from another source, matched by unit and period."
    if "transform(" in s:
        return "Created transformed variables."
    if "labels.update" in s or "dictionary" in s:
        return "Edited the data dictionary."
    if "wide_to_long" in s or "long_to_wide" in s:
        return "Reshaped the data."
    return "Changed the data (step not described)."


def set_dataset(ds: Dataset, step: str | None = None, origin: dict | None = None,
                keep: bool = False, note: str | None = None):
    """Make `ds` the current data and keep track of how it was made.

    origin: a fresh load (raw data, source, code to download it again); resets the steps.
    step:   code for what turned the previous data into `ds`.
    keep:   `ds` already carries its history (undo).
    """
    import dataclasses
    import uuid
    prev = get_dataset()
    if prev is not None and origin is None and not keep:
        # Keep data-dictionary entries for columns that survive (and a renamed time/unit column).
        carried = {c: m for c, m in prev.meta.items() if c in ds.df.columns}
        ds = dataclasses.replace(ds, meta={**carried, **ds.meta}) if ds is not prev else ds
    if origin is not None:
        ds.origin = {**origin, "raw": ds.df.copy(), "id": uuid.uuid4().hex}
        ds.steps = []
        ds.notes = []
    elif not keep:
        if ds is prev:
            ds = dataclasses.replace(ds)
        ds.origin = prev.origin if prev is not None else None
        ds.steps = [*(prev.steps if prev is not None else []),
                    step or "# (a step EconLab could not record as code)"]
        ds.notes = [*(prev.notes if prev is not None else []), note or describe_step(step)]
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


# Widgets that take their starting value from the research question.
RQ_Y_KEYS = {"ols_y", "pn_y", "qr_y", "iv_y", "did_y", "ardl_y", "ar_y"}
RQ_X_KEYS = {"ols_x", "pn_x", "qr_x", "ardl_x", "iv_endog"}


def pick_var(label: str, ds: Dataset, key: str, exclude=(), index: int = 0, **kw):
    opts = [v for v in ds.variables() if v not in exclude]
    if not opts:
        st.warning("No numeric variables left to choose from.")
        st.stop()
    rq = get_rq()
    if rq and key in RQ_Y_KEYS and key not in st.session_state and rq.get("y") in opts:
        index = opts.index(rq["y"])
    return st.selectbox(label, opts, index=min(index, len(opts) - 1),
                        format_func=ds.label, key=key, **kw)


def pick_vars(label: str, ds: Dataset, key: str, exclude=(), default=None, **kw):
    opts = [v for v in ds.variables() if v not in exclude]
    rq = get_rq()
    if rq and key not in st.session_state:
        if key in RQ_X_KEYS and rq.get("x"):
            default = [*(default or []), rq["x"]]
        elif key == "var_cols":
            default = [*(default or []), rq.get("y"), rq.get("x")]
    default = list(dict.fromkeys(d for d in (default or []) if d in opts))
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


def standard_coefs(t: pd.DataFrame) -> pd.DataFrame:
    """Every coefficient table in the same layout: Coefficient, Std. error, t or z,
    p-value, 95% confidence interval, stars (CIs filled in from the s.e. if missing)."""
    from econlab.models import stars
    t = t.copy()
    stat = next((c for c in ("t", "z") if c in t.columns), None)
    if stat is None:
        stat = "t"
        t[stat] = t["Coefficient"] / t["Std. error"]
    if "CI low (95%)" not in t.columns:
        t["CI low (95%)"] = t["Coefficient"] - 1.96 * t["Std. error"]
        t["CI high (95%)"] = t["Coefficient"] + 1.96 * t["Std. error"]
    t[""] = [stars(p) for p in t["p-value"]]
    return t[["Coefficient", "Std. error", stat, "p-value", "CI low (95%)", "CI high (95%)", ""]]


def standard_table(columns: list, key: str, title: str = "", labels: dict | None = None):
    """The result as a journal-style table (coefficients with stars, standard errors in
    parentheses, N and fit below), the same on every model page, with exports."""
    from econlab import publish as pb
    if not columns:
        return
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    second = c1.radio("Below each coefficient", list(pb.SECOND)[:3], horizontal=True,
                      format_func={"se": "Standard error", "t": "t-statistic",
                                   "ci": "95% confidence interval"}.get, key=f"std_second_{key}")
    digits = c2.number_input("Decimals", 1, 6, 3, key=f"std_dig_{key}")
    table = pb.regression_table(columns, labels or {}, second=second, digits=int(digits), title=title)
    with st.container(border=True):
        st.html(pb.to_html(table, font="Inter, 'Segoe UI', sans-serif"))
    d = st.columns(6)
    d[0].download_button("⬇ LaTeX", pb.to_latex(table).encode("utf-8"), f"{key}_table.tex",
                         "text/plain", key=f"std_tex_{key}", width="stretch")
    d[1].download_button("⬇ Word", pb.to_docx(table), f"{key}_table.docx",
                         "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                         key=f"std_docx_{key}", width="stretch")
    d[2].download_button("⬇ PDF", lambda: pb.to_pdf(table), f"{key}_table.pdf", "application/pdf",
                         key=f"std_pdf_{key}", width="stretch")
    d[3].download_button("⬇ Excel", lambda: pb.to_xlsx(table), f"{key}_table.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                         key=f"std_xlsx_{key}", width="stretch")
    d[4].download_button("⬇ HTML", pb.to_html(table).encode("utf-8"), f"{key}_table.html",
                         "text/html", key=f"std_html_{key}", width="stretch")
    d[5].download_button("⬇ CSV", pb.to_csv(table), f"{key}_table.csv", "text/csv",
                         key=f"std_csv_{key}", width="stretch")


def results(kind: str, out, col_kwargs: list[dict], labels: dict, detailed: pd.DataFrame | None = None,
            key: str | None = None, title: str = ""):
    """Standard table and detailed coefficients, as two tabs."""
    from econlab.publish import column_from
    key = key or kind
    t1, t2 = st.tabs([":material/table: Standard table", ":material/list: Detailed coefficients"])
    with t1:
        try:
            cols = [column_from(kind, out, labels, **kw) for kw in col_kwargs]
        except Exception as err:
            st.caption(f"The standard table is not available for this result ({err}).")
        else:
            standard_table(cols, key, title, labels)
    with t2:
        show_coefs(detailed if detailed is not None else out.table, labels)


def show_coefs(t: pd.DataFrame, labels: dict | None = None, key: str = "coefs"):
    labels = labels or {}
    if {"Coefficient", "Std. error", "p-value"} <= set(t.columns):
        t = standard_coefs(t)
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
    """Download buttons for result tables (CSV each, and all of them as one Excel workbook)
    and an optional plain-text summary."""
    from econlab.data import to_excel_bytes
    cols = st.columns(len(tables) + 1 + (1 if text else 0))
    for col, (label, t) in zip(cols, tables.items()):
        col.download_button(f"⬇ {label} (CSV)", to_csv_bytes(t.reset_index()),
                            f"{name}_{label.lower().replace(' ', '_')}.csv", "text/csv",
                            key=f"dl_{name}_{label}", width="stretch")
    cols[len(tables)].download_button(
        "⬇ All tables (Excel)", lambda: to_excel_bytes({k: v.reset_index() for k, v in tables.items()}),
        f"{name}_results.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"dl_{name}_xlsx", width="stretch")
    if text:
        cols[-1].download_button("⬇ Full output (TXT)", text.encode("utf-8"),
                                 f"{name}_summary.txt", "text/plain",
                                 key=f"dl_{name}_txt", width="stretch")


def footer():
    st.markdown("""
<div class="el-footer">
  <div><b>EconLab</b>Economic data and econometrics in the browser: World Bank, IMF, OECD,
  FRED and US agency data, your own files, and the models economists use every day.</div>
  <div><b>Data</b>World Bank (World Development Indicators, CC BY 4.0), IMF DataMapper, OECD,
  FRED (St. Louis Fed), BLS, BEA and the US Census Bureau.<br>Uploaded files stay in your
  session and are not saved.</div>
  <div><b>Built with</b><a href="https://www.statsmodels.org" target="_blank">statsmodels</a> ·
  <a href="https://bashtage.github.io/linearmodels/" target="_blank">linearmodels</a> ·
  <a href="https://streamlit.io" target="_blank">Streamlit</a><br>
  <a href="https://github.com/Joey2627/econ-data-lab" target="_blank">Source code on GitHub</a></div>
</div>""", unsafe_allow_html=True)
    from econlab import legal
    legal.links()
    st.caption("EconLab is a free research and teaching tool, not financial or professional advice; "
               "check results before relying on them. Contact: " + legal.contact() + ". "
               + " ".join(legal.REQUIRED_NOTICES))


# --- bootstrap and few-cluster inference ---------------------------------------------------

def bootstrap_panel(kind: str, data: pd.DataFrame, y: str, xs: list[str], cluster: str | None,
                    fe: str | None = None, labels: dict | None = None, ri: dict | None = None,
                    coefs: list[str] | None = None):
    """An expander with the wild cluster bootstrap (few clusters), the pairs bootstrap and,
    for treatment effects, randomization inference. Results stay in session_state."""
    from econlab import inference as inf
    labels = labels or {}
    G = 0
    if cluster and cluster in data:
        # Count clusters on the rows the bootstrap actually uses (complete y, x, cluster, fe),
        # so the header matches the model when some units have missing data.
        cols = list(dict.fromkeys(c for c in [y, *xs, cluster, fe] if c and c in data))
        G = int(inf.complete_rows(data, cols)[cluster].nunique())
    title = "🎲 Bootstrap and few-cluster inference" + (f" ({G} clusters)" if G else "")
    with st.expander(title, expanded=bool(G and G < 30)):
        st.caption("Clustered standard errors are too small with few clusters (under about 30). "
                   "The wild cluster bootstrap (Cameron, Gelbach and Miller 2008) gives p-values "
                   "and confidence intervals that stay accurate with as few as 5-10 clusters; with "
                   "12 or fewer, every possible draw is used." if G else
                   "Bootstrap standard errors and percentile confidence intervals.")
        c1, c2, c3 = st.columns(3)
        B = c1.selectbox("Draws", [999, 1999, 4999, 9999], key=f"bs_B_{kind}")
        w = c2.selectbox("Weights", ["rademacher", "webb", "mammen"], key=f"bs_w_{kind}",
                         format_func=str.title, disabled=not G,
                         help="Webb's 6-point weights give more distinct draws with under 12 clusters.")
        seed = c3.number_input("Seed", 0, 10**6, 12345, key=f"bs_seed_{kind}")
        b1, b2, b3 = st.columns(3)
        res = st.session_state.setdefault("bootstrap", {})
        if G and b1.button("Wild cluster bootstrap", key=f"bs_wild_{kind}", icon=":material/casino:"):
            with st.spinner("Bootstrapping..."):
                try:
                    res[kind] = ("wild", inf.wild_bootstrap_table(data, y, xs, cluster, coefs=coefs, B=int(B),
                                                                  weights=w, fe=fe, seed=int(seed)))
                except Exception as err:
                    st.error(str(err))
        if b2.button("Pairs" + (" (cluster)" if G else "") + " bootstrap", key=f"bs_pairs_{kind}",
                     icon=":material/shuffle:", disabled=fe is not None,
                     help="Resamples whole clusters (or rows) with replacement." +
                          (" Not with fixed effects." if fe else "")):
            with st.spinner("Bootstrapping..."):
                try:
                    res[kind] = ("pairs", inf.bootstrap_table(data, y, xs, cluster if G else None,
                                                              B=int(B), seed=int(seed)))
                except Exception as err:
                    st.error(str(err))
        if ri and b3.button("Randomization inference", key=f"bs_ri_{kind}", icon=":material/autorenew:"):
            with st.spinner("Re-assigning treatment and re-estimating..."):
                try:
                    r = inf.randomization_inference(data, B=int(B), seed=int(seed), **ri)
                    res[kind] = ("ri", r)
                except Exception as err:
                    st.error(str(err))
        got = res.get(kind)
        if got:
            how, t = got
            if how == "ri":
                verdict(f"Randomization inference: re-assigning treatment {t['B']:,} times gives an "
                        f"effect at least as large as {t['coefficient']:.4g} in "
                        f"{t['p_value']:.1%} of draws (p = {t['p_value']:.3f}; scheme: {t['scheme']}).")
            else:
                shown = t.rename(index=lambda i: labels.get(i, i))
                st.dataframe(fmt_table(shown), width="stretch")
                if how == "wild":
                    st.caption(f"Restricted wild cluster bootstrap (WCR), {t.attrs.get('weights', w)} "
                               "weights; p-values symmetric; confidence intervals by test inversion. "
                               "Compare the bootstrap p-value with the analytic one.")
