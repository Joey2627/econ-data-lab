import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from econlab import causal
from econlab import codegen as cg
from econlab import credibility as cred
from econlab import ui
from econlab.interpret import pval

ui.header("Regression discontinuity", "The causal effect of a rule that switches treatment on at "
          "a cutoff: local polynomial estimates with robust bias-corrected inference (Calonico, "
          "Cattaneo and Titiunik 2014), as in rdrobust.", image="card_quantile.png",
          eyebrow="Causal inference")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("rdd", ds)

with st.container(border=True):
    c1, c2 = st.columns(2)
    with c1:
        y = ui.pick_var("Outcome (y)", ds, "rd_y")
    with c2:
        run = ui.pick_var("Running variable (the score that decides treatment)", ds, "rd_run",
                          exclude=[y])
    x = pd.to_numeric(ds.df[run], errors="coerce").dropna()
    c1, c2, c3, c4 = st.columns(4)
    cutoff = c1.number_input("Cutoff", value=float(round(x.median(), 4)) if len(x) else 0.0,
                             format="%.4f", key=f"rd_cut_{run}",
                             help="Units at or above the cutoff are treated.")
    p = c2.selectbox("Polynomial order", [1, 2], key="rd_p",
                     format_func={1: "Local linear (recommended)", 2: "Local quadratic"}.get)
    kernel = c3.selectbox("Kernel", ["triangular", "epanechnikov", "uniform"], key="rd_kernel",
                          format_func=str.title)
    bws = c4.selectbox("Bandwidth", ["mserd", "msetwo", "cerrd", "certwo"], key="rd_bw",
                       format_func={"mserd": "MSE-optimal (same both sides)",
                                    "msetwo": "MSE-optimal (each side)",
                                    "cerrd": "CER-optimal (same both sides)",
                                    "certwo": "CER-optimal (each side)"}.get)
    c1, c2 = st.columns(2)
    fuzzy = c1.toggle("Fuzzy design (the cutoff changes the probability of treatment)", False,
                      key="rd_fuzzy")
    treat = None
    if fuzzy:
        treat = c2.selectbox("Actual treatment (0/1)", [c for c in ds.variables() if c not in (y, run)],
                             format_func=ds.label, key="rd_treat")
    covs = st.multiselect("Covariates (optional, improve precision)",
                          [c for c in ds.variables() if c not in (y, run, treat)],
                          format_func=ds.label, key="rd_covs")
    bal = st.multiselect("Balance checks: variables that should not jump at the cutoff",
                         [c for c in ds.variables() if c not in (y, run, treat)],
                         format_func=ds.label, key="rd_bal")
    clus = st.toggle(f"Cluster standard errors by {ds.entity}", False, key="rd_clus",
                     disabled=not ds.entity) if ds.entity else False
    go_btn = st.button("Estimate", type="primary")

if go_btn:
    ui.record_run("rdd")
    kw = dict(cutoff=float(cutoff), p=int(p), kernel=kernel, bwselect=bws, covariates=covs or None,
              cluster=ds.entity if clus else None, fuzzy=treat, balance=bal or None)
    try:
        with st.spinner("Estimating, with density, placebo and bandwidth checks..."):
            out = causal.rd(ds.df, y, run, **kw)
        st.session_state["rd_out"] = (out, y, run, kw)
        ui.record_model("rdd", f"Regression discontinuity: {ds.label(y)} at {ds.label(run)} = {cutoff:g}",
                        cg.rdd_code(ds, y, run, kw),
                        spec={"y": y, "run": run, **kw, "entity": ds.entity, "time": ds.time},
                        data=out.data, out=out)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("rd_out", None)

saved = st.session_state.get("rd_out")
if saved:
    out, y, run, kw = saved
    lab, rl = ds.labels.get(y, y), ds.labels.get(run, run)
    e = out.estimate
    conv, rob = e.loc["Conventional"], e.loc["Robust"]
    st.subheader(f"Jump in {lab} at {rl} = {out.cutoff:g}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RD estimate", f"{conv['Coefficient']:.4f}")
    c2.metric("Robust 95% CI", f"[{rob['CI low (95%)']:.3f}, {rob['CI high (95%)']:.3f}]")
    c3.metric("Robust p-value", "< 0.0001" if rob["p-value"] < 1e-4 else f"{rob['p-value']:.4f}")
    c4.metric("Bandwidth h", f"{float(out.h if np.isscalar(out.h) else np.mean(out.h)):.4g}")

    pts = [f"**Effect at the cutoff:** crossing {rl} = {out.cutoff:g} "
           + ("raises" if conv["Coefficient"] > 0 else "lowers")
           + f" {lab} by {abs(conv['Coefficient']):.4g} (robust {pval(rob['p-value'])}). It is a "
           "local effect: for units near the cutoff."]
    if out.fuzzy and out.first_stage is not None and len(out.first_stage):
        fs = out.first_stage.iloc[0]
        pts.append(f"**Fuzzy design:** the cutoff changes the probability of treatment by "
                   f"{fs['Coefficient']:.3f}; the estimate is the effect for units whose treatment "
                   "the cutoff switched (compliers).")
    if out.density is not None and len(out.density):
        dp = float(out.density["p-value"].iloc[0])
        pts.append(f"**Manipulation test:** p = {dp:.3f}. " + (
            "No bunching at the cutoff." if dp >= 0.05 else
            "**Warning:** the density jumps at the cutoff, so units may sort around it."))
    if out.placebo is not None and len(out.placebo):
        sig = int((out.placebo["Robust p-value"] < 0.05).sum())
        pts.append(f"**Placebo cutoffs:** {sig} of {len(out.placebo)} show a significant jump "
                   + ("(none, as it should be)." if sig == 0 else "(there should be none)."))
    if out.sensitivity is not None and len(out.sensitivity):
        s = out.sensitivity["Estimate"]
        pts.append(f"**Bandwidth sensitivity:** estimates range from {s.min():.4g} to {s.max():.4g} "
                   "between half and twice the chosen bandwidth.")
    ui.interpretation(pts)
    ui.rq_answer("rdd", out, y, ds)

    fig = go.Figure()
    for side, g in out.bins.groupby("side"):
        fig.add_scatter(x=g["x"], y=g["y"], mode="markers", name=f"Bin means ({side})",
                        marker=dict(color="#64748B", size=7), showlegend=side == "left")
    for (side, kind), g in out.fit.groupby(["side", "kind"]):
        local = kind.startswith("Local")
        fig.add_scatter(x=g["x"], y=g["fit"], mode="lines", name=kind,
                        line=dict(color=ui.TEAL_DARK if local else "#CBD5E1", width=4 if local else 2),
                        showlegend=side == "left")
    fig.add_vline(x=out.cutoff, line_dash="dash", line_color=ui.CORAL)
    fig.update_layout(height=430, title="RD plot", xaxis_title=rl, yaxis_title=lab,
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")

    ui.results("rdd", out, [{"depvar": y, "running": rl}], ds.labels, detailed=out.estimate,
               title="Regression discontinuity")
    st.caption("Conventional: the local polynomial estimate. Robust: bias-corrected estimate with "
               "standard errors that account for the bias correction; report its CI.")
    t1, t2, t3, t4 = st.tabs(["Bandwidth sensitivity", "Placebo cutoffs", "Density test",
                              "Balance and statistics"])
    with t1:
        sv = out.sensitivity
        fig = go.Figure(go.Scatter(x=sv["Bandwidth multiple"], y=sv["Estimate"], mode="markers+lines",
                                   error_y=dict(type="data", array=1.96 * sv["Std. error"]),
                                   line=dict(color=ui.TEAL_DARK)))
        fig.add_hline(y=0, line_color="#CBD5E1")
        fig.update_layout(height=320, xaxis_title="Bandwidth (multiple of h)", yaxis_title="Estimate",
                          margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ui.fmt_table(sv), hide_index=True, width="stretch")
    with t2:
        if out.placebo is not None:
            st.dataframe(ui.fmt_table(out.placebo), hide_index=True, width="stretch")
    with t3:
        if out.density is not None:
            st.dataframe(ui.fmt_table(out.density), hide_index=True, width="stretch")
            ui.explain_tests(out.density, "rdd")
    with t4:
        if out.balance is not None and len(out.balance):
            st.dataframe(ui.fmt_table(out.balance), width="stretch")
        st.dataframe(ui.fmt_table(out.bandwidths), width="stretch")
        ui.show_stats(out.stats)

    ui.credibility("rdd", f"Regression discontinuity: {lab}", cred.rdd(out))
    ui.pin_button("rdd", out, [{"depvar": y, "running": rl}])
    ui.downloads("rdd", {"Estimate": out.estimate, "Sensitivity": out.sensitivity.set_index("Bandwidth multiple"),
                         "Bins": out.bins})

ui.footer()
