import pandas as pd
import streamlit as st

from econlab import advisor
from econlab import ui

ui.header("Model advisor", "What kind of data do you have, and which econometric model fits it "
          "and your question? The advisor reads the data's structure and every variable, then "
          "ranks EconLab's methods and explains why.", image="card_explore.png",
          eyebrow="Research design")

ds = ui.get_dataset()
if ds is None:
    st.info("Load data first: the advisor works from the structure of your data.")
    st.page_link(ui.DATA_PAGE, label="Go to Data", icon=":material/database:")
    st.stop()

rq = ui.get_rq()
ui.research_banner(ds)
prof = ui.get_profile(ds)

# --- 1. data structure ------------------------------------------------------------------
st.markdown("### 1. Your data")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Structure", advisor.STRUCTURES[prof.structure])
if prof.structure == "panel":
    c2.metric(advisor.plural(prof.unit_word).capitalize(), prof.n_units)
    c3.metric("Periods", prof.n_periods, help=f"Median per {prof.unit_word}: {prof.t_median:.0f}")
    c4.metric("Balance", "Balanced" if prof.balanced else f"{prof.coverage:.0%} of cells")
elif prof.structure == "time_series":
    c2.metric("Periods", prof.n_periods)
    c3.metric("Frequency", (prof.frequency or "unknown").capitalize())
    c4.metric("Span", f"{advisor._fmt_t(prof.start)}–{advisor._fmt_t(prof.end)}")
else:
    c2.metric("Observations", f"{prof.n_obs:,}")
    c3.metric("Variables", len(prof.variables))
ui.interpretation(prof.findings, key="adv_findings", title="What the advisor sees")

with st.expander("Variable by variable"):
    vt = advisor.variables_frame(prof)
    cfg = {"% missing": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)}
    if "Within-unit variance share" in vt.columns:
        cfg["Within-unit variance share"] = st.column_config.ProgressColumn(
            format="%.2f", min_value=0, max_value=1,
            help="Share of the variable's variance that comes from changes within units. Fixed "
                 "effects only use this part.")
    st.dataframe(vt, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Order of integration is a quick screen (ADF with one lag; for panels combined "
               "across units, Maddala-Wu). Confirm it on the Unit-root tests page before relying "
               "on it.")

# --- 2. recommendations -----------------------------------------------------------------
st.markdown("### 2. Which model?")
if rq:
    st.caption("Ranked for your data **and** your research question.")
else:
    st.caption("Ranked for your data. State a research question to rank them for what you want "
               "to find out.")
    st.page_link(ui.RQ_PAGE, label="State a research question", icon=":material/help:")

recs = advisor.recommend(prof, rq)
top = [r for r in recs if r.score >= 35]
rest = [r for r in recs if r.score < 35]
for i, r in enumerate(top):
    with st.container(border=True):
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown(f'<span class="el-fit {ui.FIT_COLOR[r.fit]}">{r.fit}</span> '
                    f"<b>{r.title}</b>: {r.what}.", unsafe_allow_html=True)
        c2.page_link(r.page, label="Open", icon=":material/arrow_forward:")
        st.progress(r.score / 100, text=f"Fit {r.score}/100")
        parts = [(h, items) for h, items in (("Why it fits", r.why), ("Watch out", r.cautions),
                                              ("Suggested settings", r.settings)) if items]
        for col, (head, items) in zip(st.columns(len(parts) or 1), parts):
            col.markdown(f"**{head}**\n" + "\n".join(f"- {w}" for w in items))
if rest:
    with st.expander(f"Less suitable methods ({len(rest)})"):
        for r in rest:
            st.markdown(f'<span class="el-fit {ui.FIT_COLOR[r.fit]}">{r.fit}</span> '
                        f"<b>{r.title}</b> ({r.score}/100)", unsafe_allow_html=True)
            if r.cautions:
                st.markdown("\n".join(f"- {w}" for w in r.cautions))

with st.expander("How the advisor decides"):
    st.markdown("""
Each method starts from how well it answers your **type of question** (association, causal
effect, long run, dynamics, forecast). Points are then added or taken away for what the data show:

| Looks at | Example |
|---|---|
| **Structure** | Panel data favour fixed effects; a single time series rules out panel methods |
| **Length** | Lag-based models (ARDL, VAR, ARIMA) need about 30+ periods per unit |
| **Stationarity** | A mix of I(0) and I(1) favours ARDL; all I(1) favours Johansen/VAR; I(2) rules out the bounds test |
| **The outcome** | A 0/1 outcome means a linear probability model; a skewed one favours quantile regression or logs |
| **The key variable** | Little within-unit variation weakens fixed effects; a 0→1 switch favours DiD |
| **Sample size** | Few observations or few clusters lower the score and add warnings |

The scores are a guide, not a rule: economic reasoning about your question comes first.
""")

ui.footer()
