import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from econlab import causal
from econlab import codegen as cg
from econlab import credibility as cred
from econlab import ui
from econlab.interpret import pval

ui.header("Staggered DiD and event studies", "Treatment effects when units adopt a policy at "
          "different dates: Callaway & Sant'Anna (2021), Sun & Abraham (2021), and the "
          "Goodman-Bacon (2021) decomposition of two-way fixed effects.",
          image="card_did.png", eyebrow="Causal inference")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("staggered", ds)

if not (ds.is_panel and ds.time and pd.api.types.is_numeric_dtype(ds.df[ds.time])):
    st.info("Staggered DiD needs panel data: several units with a numeric time column (such as "
            "year).")
    st.stop()


NAMES = {"cs": "Callaway-Sant'Anna", "sa": "Sun-Abraham", "bacon": "Goodman-Bacon"}


def _event_plot(ev: pd.DataFrame, est: str, lo: str, hi: str, title: str):
    k = ev.index.astype(float)
    fig = go.Figure()
    fig.add_scatter(x=k, y=ev[hi], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=k, y=ev[lo], mode="lines", fill="tonexty", fillcolor="rgba(20,184,166,.18)",
                    line=dict(width=0), name="95% interval", hoverinfo="skip")
    fig.add_scatter(x=k, y=ev[est], mode="lines+markers", name="Effect",
                    line=dict(color=ui.TEAL_DARK, width=3), marker=dict(size=8))
    fig.add_hline(y=0, line_color="#CBD5E1")
    fig.add_vline(x=-0.5, line_dash="dash", line_color=ui.CORAL)
    fig.update_layout(height=380, title=title, xaxis_title="Periods since treatment",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")


with st.container(border=True):
    y = ui.pick_var("Outcome (y)", ds, "stg_y")
    how = st.radio("Treatment is given by", ["A 0/1 treatment variable (1 from adoption on)",
                                             "The period each unit was first treated"],
                   horizontal=True, key="stg_how")
    tcol = st.selectbox("Treatment variable" if how.startswith("A 0/1") else
                        "First-treatment period (0 or empty = never treated)",
                        [c for c in ds.variables() if c != y], format_func=ds.label, key="stg_tcol")
    c1, c2, c3 = st.columns(3)
    control = c1.selectbox("Comparison group", ["never", "notyet"], key="stg_control",
                           format_func={"never": "Never treated", "notyet": "Not yet treated"}.get)
    covs = c2.multiselect("Covariates (Callaway-Sant'Anna, doubly robust)",
                          [c for c in ds.variables() if c not in (y, tcol)], format_func=ds.label,
                          key="stg_covs")
    boot = c3.toggle("Bootstrap uniform bands (999 draws)", False, key="stg_boot")
    go_btn = st.button("Estimate", type="primary")

if go_btn:
    ui.record_run("staggered")
    tk = {"treat_col": tcol} if how.startswith("A 0/1") else {"first_treat": tcol}
    res, errs = {}, {}
    with st.spinner("Estimating..."):
        try:
            res["cs"] = causal.callaway_santanna(ds.df, ds.entity, ds.time, y, control=control,
                                                 covariates=covs or None, bootstrap=999 if boot else 0,
                                                 **tk)
        except Exception as err:
            errs["cs"] = str(err)
        try:
            res["sa"] = causal.sun_abraham(ds.df, ds.entity, ds.time, y,
                                           control="never" if control == "never" else "last", **tk)
        except Exception as err:
            errs["sa"] = str(err)
        try:
            res["bacon"] = causal.bacon(ds.df, ds.entity, ds.time, y, **tk)
        except Exception as err:
            errs["bacon"] = str(err)
    st.session_state["stg_out"] = (res, errs, y, tcol, tk, control, covs)
    if "cs" in res:
        ui.record_model("staggered", f"Staggered DiD (Callaway-Sant'Anna): {ds.label(y)}",
                        cg.staggered_code(ds, y, tk, control, covs, 999 if boot else 0),
                        spec={"y": y, "method": "cs", "control": control, "covariates": list(covs),
                              "tcol": tcol, "treat_kind": next(iter(tk)),
                              "entity": ds.entity, "time": ds.time},
                        data=res["cs"].data, out=res["cs"])

saved = st.session_state.get("stg_out")
if saved:
    res, errs, y, tcol, tk, control, covs = saved
    lab = ds.labels.get(y, y)
    for k, e in errs.items():
        st.warning(f"{NAMES[k]}: {e}")
    if not res:
        st.stop()
    tabs = st.tabs([t for k, t in (("cs", "Callaway & Sant'Anna"), ("sa", "Sun & Abraham"),
                                   ("bacon", "Goodman-Bacon decomposition")) if k in res])
    i = 0
    if "cs" in res:
        cs = res["cs"]
        with tabs[i]:
            o = cs.overall.iloc[0]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Overall ATT", f"{o['Coefficient']:.4f}")
            c2.metric("Std. error", f"{o['Std. error']:.4f}")
            c3.metric("p-value", "< 0.0001" if o["p-value"] < 1e-4 else f"{o['p-value']:.4f}")
            c4.metric("Cohorts / never treated", f"{int(cs.stats.loc['Treatment cohorts', 'Value'])} / "
                      f"{cs.stats['Value'].get('Never-treated units', '–')}")
            pts = [f"**Average effect on the treated:** {o['Coefficient']:+.4g} in {lab} "
                   f"({pval(o['p-value'])}), averaging every cohort and post-treatment period, "
                   f"compared with {'never' if control == 'never' else 'not-yet'}-treated units."]
            ev = cs.event
            post = ev[ev.index.astype(float) >= 0]
            if len(post) > 1:
                pts.append(f"The effect starts at {post['ATT'].iloc[0]:+.4g} on impact and is "
                           f"{post['ATT'].iloc[-1]:+.4g} after {int(float(post.index[-1]))} periods.")
            pre = cs.tests[cs.tests["Test"].str.contains("Pre-trends", case=False)]
            if len(pre):
                pp = float(pre["p-value"].iloc[0])
                pts.append(f"**Pre-trends:** p = {pp:.3f}. " + (
                    "Before treatment, treated and comparison units moved together, as parallel "
                    "trends requires." if pp >= 0.05 else "**Warning:** they were already diverging "
                    "before treatment."))
            ui.interpretation(pts)
            ui.rq_answer("staggered", cs, y, ds)
            lo, hi = ("Uniform low", "Uniform high") if "Uniform low" in ev.columns else ("CI low", "CI high")
            _event_plot(ev, "ATT", lo, hi, "Event study: average effect by periods since adoption")
            st.markdown("**Aggregations**")
            ui.results("staggered", cs, [{"depvar": y}], ds.labels, detailed=cs.overall,
                       title="Callaway-Sant'Anna ATT")
            with st.expander("Group-time effects ATT(g, t)"):
                st.dataframe(ui.fmt_table(cs.att_gt), hide_index=True, width="stretch")
            with st.expander("By cohort and by calendar period"):
                st.dataframe(ui.fmt_table(cs.by_group), width="stretch")
                st.dataframe(ui.fmt_table(cs.by_time), width="stretch")
            st.dataframe(ui.fmt_table(cs.tests), hide_index=True, width="stretch")
            ui.explain_tests(cs.tests, "staggered")
            ui.show_stats(cs.stats)
        i += 1
    if "sa" in res:
        sa = res["sa"]
        with tabs[i]:
            st.caption("Cohort × relative-period interactions, averaged with cohort shares as "
                       "weights: free of the contamination that biases the two-way FE event study.")
            _event_plot(sa.event, "Estimate", "CI low", "CI high",
                        "Sun-Abraham event study (period −1 = reference)")
            st.dataframe(ui.fmt_table(sa.event), width="stretch")
            st.dataframe(ui.fmt_table(sa.tests), hide_index=True, width="stretch")
            ui.explain_tests(sa.tests, "staggered_sa")
            with st.expander("Cohort-specific coefficients"):
                st.dataframe(ui.fmt_table(sa.cohort), width="stretch")
        i += 1
    if "bacon" in res:
        b = res["bacon"]
        with tabs[i]:
            st.markdown(f"The two-way fixed-effects estimate (**{b.twfe:.4f}**) is a weighted average "
                        "of all 2×2 comparisons below. Comparisons that use already-treated units "
                        "as controls (*later vs earlier treated*) are the problematic ones: they "
                        "are biased when effects change over time.")
            bad = b.summary.loc[[i_ for i_ in b.summary.index if "earlier as control" in i_], "Weight"].sum()
            ui.verdict(f"<b>{bad:.0%}</b> of the TWFE weight is on comparisons with already-treated "
                       "controls." + (" That is small, so TWFE and the robust estimators should "
                                      "agree." if bad < 0.1 else " Prefer Callaway-Sant'Anna or "
                                      "Sun-Abraham to the plain TWFE estimate."))
            st.dataframe(ui.fmt_table(b.summary), width="stretch")
            fig = go.Figure()
            for t_, g in b.comparisons.groupby("Type"):
                fig.add_scatter(x=g["Weight"], y=g["Estimate"], mode="markers", name=t_,
                                marker=dict(size=10))
            fig.add_hline(y=b.twfe, line_dash="dash", line_color=ui.CORAL,
                          annotation_text="TWFE estimate")
            fig.update_layout(height=380, title="Goodman-Bacon: each 2×2 estimate and its weight",
                              xaxis_title="Weight", yaxis_title="2×2 DiD estimate",
                              legend=dict(orientation="h", y=-0.25), margin=dict(t=50))
            st.plotly_chart(fig, width="stretch")
            with st.expander("All 2×2 comparisons"):
                st.dataframe(ui.fmt_table(b.comparisons.astype({"Treated group": str, "Control group": str})),
                             hide_index=True, width="stretch")

    if "cs" in res:
        ui.credibility("staggered", f"Staggered DiD: {lab}", cred.staggered(res["cs"], res.get("bacon")))
        ui.pin_button("staggered", res["cs"], [{"depvar": y}])
        tables = {"ATT": res["cs"].overall, "Event study": res["cs"].event, "ATT(g,t)": res["cs"].att_gt}
        if "sa" in res:
            tables["Sun-Abraham"] = res["sa"].event
        if "bacon" in res:
            tables["Bacon"] = res["bacon"].comparisons
        ui.downloads("staggered", tables)

ui.footer()
