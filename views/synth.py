import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from econlab import causal
from econlab import codegen as cg
from econlab import credibility as cred
from econlab import ui

ui.header("Synthetic control", "The effect of a policy or shock on one unit, measured against a "
          "weighted mix of untreated units that tracked it before (Abadie, Diamond and "
          "Hainmueller 2010).", image="card_did.png", eyebrow="Causal inference")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("synth", ds)

if not (ds.is_panel and ds.time and pd.api.types.is_numeric_dtype(ds.df[ds.time])):
    st.info("Synthetic control needs panel data: several units (such as countries) with a numeric "
            "time column (such as year).")
    st.stop()

units = ds.entities()
lo, hi = int(ds.df[ds.time].min()), int(ds.df[ds.time].max())
with st.container(border=True):
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        y = ui.pick_var("Outcome (y)", ds, "sc_y")
    treated = c2.selectbox(f"Treated {ds.entity}", units, key="sc_treated")
    start = c3.number_input("Treatment starts in", lo + 2, hi, min(hi, max(lo + 2, (lo + hi) // 2)),
                            key="sc_start")
    donors = st.multiselect(f"Donor pool (untreated {ds.entity}s; empty = all others)",
                            [u for u in units if u != treated], key="sc_donors",
                            help="Leave out units hit by the same or a similar shock.")
    preds = st.multiselect("Predictors, averaged over the pre-treatment period (optional)",
                           [c for c in ds.variables() if c != y], format_func=ds.label, key="sc_preds",
                           help="Without predictors, the synthetic unit matches the outcome in "
                                "every pre-treatment period. With predictors, their importance (V) is "
                                "chosen to fit the pre-treatment outcome best (nested optimisation).")
    c1, c2 = st.columns(2)
    lags = c1.multiselect("Also match the outcome in these years", list(range(lo, int(start))),
                          key="sc_lags", disabled=not preds,
                          help="ADH (2010) add a few pre-treatment outcome values as predictors.")
    in_time = c2.number_input("In-time placebo: pretend treatment started in (0 = off)", 0, int(start) - 1,
                              0, key="sc_intime")
    go_btn = st.button("Estimate", type="primary")

if go_btn:
    ui.record_run("synth")
    kw = dict(treated=treated, start=int(start), donors=list(donors) or None,
              predictors=list(preds) or None, outcome_lags=list(lags) or None,
              in_time_start=int(in_time) or None)
    try:
        with st.spinner("Fitting the synthetic unit and running placebos on every donor..."):
            out = causal.synth(ds.df, ds.entity, ds.time, y, **kw)
        st.session_state["sc_out"] = (out, y, kw)
        ui.record_model("synth", f"Synthetic control: {ds.label(y)} in {treated}",
                        cg.synth_code(ds, y, kw),
                        spec={"y": y, **kw, "entity": ds.entity, "time": ds.time},
                        data=out.data, out=out)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("sc_out", None)

saved = st.session_state.get("sc_out")
if saved:
    out, y, kw = saved
    lab = ds.labels.get(y, y)
    path = out.path
    post = path[path[ds.time] >= out.start]
    eff = float(post["Gap"].mean())
    perm = out.tests.iloc[0]
    st.subheader(f"{lab} in {out.treated}: actual vs synthetic")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average post-treatment gap", f"{eff:+.4g}")
    c2.metric("Pre-treatment fit (RMSPE)", f"{out.pre_rmspe:.4g}")
    c3.metric("Permutation p-value", f"{float(perm['p-value']):.3f}")
    c4.metric("Rank among placebos", str(perm["df"]).replace("rank ", ""))

    sd = float(path.loc[path[ds.time] < out.start, "Treated"].std() or np.nan)
    pts = [f"**Effect:** after {out.start}, {lab} in {out.treated} was on average {eff:+.4g} "
           f"{'above' if eff > 0 else 'below'} its synthetic counterpart.",
           f"**Pre-treatment fit:** RMSPE {out.pre_rmspe:.4g}"
           + (f", {out.pre_rmspe / sd:.0%} of the outcome's pre-treatment standard deviation"
              if np.isfinite(sd) and sd > 0 else "")
           + (". A close fit makes the comparison credible." if np.isfinite(sd) and out.pre_rmspe < 0.5 * sd
              else ". **The fit is loose**: the synthetic unit does not track the treated one well, "
                   "so the gap may not be an effect."),
           f"**Inference:** {out.treated}'s post/pre RMSPE ratio ranks {perm['df'].replace('rank ', '')} "
           f"among all units (p = {float(perm['p-value']):.3f}). With "
           f"{int(out.stats.loc['Donor units used', 'Value']) + 1} units, the smallest possible "
           f"p-value is {1 / (int(out.stats.loc['Donor units used', 'Value']) + 1):.3f}."]
    ui.interpretation(pts)
    ui.rq_answer("synth", out, y, ds)

    t1, t2, t3, t4 = st.tabs(["Paths", "Placebos", "Weights and balance", "Leave-one-out"])
    with t1:
        fig = go.Figure()
        fig.add_scatter(x=path[ds.time], y=path["Synthetic"], name=f"Synthetic {out.treated}",
                        line=dict(color="#94A3B8", width=3, dash="dash"))
        fig.add_scatter(x=path[ds.time], y=path["Treated"], name=str(out.treated),
                        line=dict(color=ui.TEAL_DARK, width=3))
        fig.add_vline(x=out.start - 0.5, line_dash="dot", line_color=ui.CORAL,
                      annotation_text="treatment", annotation_font_color=ui.CORAL)
        fig.update_layout(height=400, title=f"{lab}: {out.treated} and its synthetic control",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        if out.in_time is not None and len(out.in_time):
            st.markdown("**In-time placebo**: with a fake earlier start, there should be no gap "
                        "before the real one.")
            st.dataframe(ui.fmt_table(out.in_time), hide_index=True, width="stretch")
    with t2:
        g = out.placebo_gaps
        kept = set(out.placebo_table.loc[out.placebo_table["Kept (pre-RMSPE filter)"], "Unit"])
        fig = go.Figure()
        for u_, gg in g.groupby("unit"):
            if u_ == out.treated or u_ not in kept:
                continue
            fig.add_scatter(x=gg[ds.time], y=gg["gap"], mode="lines",
                            line=dict(color="#CBD5E1", width=1), showlegend=False, hoverinfo="name",
                            name=str(u_))
        tg = g[g["unit"] == out.treated]
        fig.add_scatter(x=tg[ds.time], y=tg["gap"], mode="lines",
                        name=str(out.treated), line=dict(color=ui.TEAL_DARK, width=3))
        fig.add_hline(y=0, line_color="#94A3B8")
        fig.add_vline(x=out.start - 0.5, line_dash="dot", line_color=ui.CORAL)
        fig.update_layout(height=400, title="Gap (actual − synthetic): treated vs placebos",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ui.fmt_table(out.tests), hide_index=True, width="stretch")
        ui.explain_tests(out.tests, "synth")
        with st.expander("Every placebo run"):
            st.dataframe(ui.fmt_table(out.placebo_table), hide_index=True, width="stretch")
    with t3:
        w = out.weights[out.weights["Weight"] > 0.001]
        fig = go.Figure(go.Bar(x=w["Weight"], y=w["Unit"].astype(str), orientation="h",
                               marker_color=ui.TEAL_DARK))
        fig.update_layout(height=max(250, 30 * len(w)), title="Donor weights",
                          yaxis=dict(autorange="reversed"), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Predictor balance**")
        st.dataframe(ui.fmt_table(out.balance), width="stretch")
    with t4:
        loo = out.leave_one_out
        if loo is not None and len(loo):
            fig = go.Figure()
            for u_, gg in loo.groupby("dropped"):
                fig.add_scatter(x=gg[ds.time], y=gg["Synthetic"],
                                mode="lines", line=dict(color="#CBD5E1", width=1),
                                name=f"without {u_}")
            fig.add_scatter(x=path[ds.time], y=path["Treated"], name=str(out.treated),
                            line=dict(color=ui.TEAL_DARK, width=3))
            fig.add_scatter(x=path[ds.time], y=path["Synthetic"], name="Synthetic (all donors)",
                            line=dict(color="#475569", width=2, dash="dash"))
            fig.add_vline(x=out.start - 0.5, line_dash="dot", line_color=ui.CORAL)
            fig.update_layout(height=400, title="Leave-one-out: dropping each donor with positive weight",
                              legend=dict(orientation="h", y=-0.25), margin=dict(t=50))
            st.plotly_chart(fig, width="stretch")
            st.caption("If the result hinges on one donor, these lines spread apart after treatment.")
    ui.show_stats(out.stats)
    ui.credibility("synth", f"Synthetic control: {lab} in {out.treated}", cred.synth(out, ds.time))
    ui.downloads("synth", {"Weights": out.weights.set_index("Unit"), "Path": path.set_index(ds.time),
                           "Balance": out.balance, "Placebos": out.placebo_table.set_index("Unit")})

ui.footer()
