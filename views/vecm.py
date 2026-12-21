import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from econlab import codegen as cg
from econlab import credibility as cred
from econlab import inference as inf
from econlab import ui
from econlab.data import gaps, longest_run
from econlab.interpret import pval

ui.header("Cointegration and VECM", "Long-run relationships among I(1) series: Johansen, "
          "Engle-Granger and Gregory-Hansen (with a structural break) tests, then a vector "
          "error-correction model with weak-exogeneity tests, as in Stata's vec.",
          image="card_var.png", eyebrow="Time series")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("vecm", ds)

if not ds.time:
    st.info("A VECM needs a time column. Set one when you load the data.")
    st.stop()

with st.container(border=True):
    unit = ui.pick_entity(ds, "vecm_unit")
    cols = ui.pick_vars("Variables (all I(1), in levels; the first is normalised to 1)", ds, "vecm_cols")
    c1, c2, c3, c4 = st.columns(4)
    det = c1.selectbox("Deterministic terms", list(inf.DETERMINISTIC), index=2, key="vecm_det",
                       format_func=lambda k: inf.DETERMINISTIC[k].split(" (")[0])
    lag_auto = c2.toggle("Choose lags by AIC", True, key="vecm_lagauto")
    k = c3.number_input("Lagged differences", 1, 6, 1, key="vecm_k", disabled=lag_auto)
    rank_auto = c4.toggle("Rank from the trace test", True, key="vecm_rankauto")
    r_fixed = st.number_input("Cointegrating rank", 1, max(1, len(cols) - 1), 1, key="vecm_r",
                              disabled=rank_auto)
    c1, c2 = st.columns(2)
    gh_model = c1.selectbox("Gregory-Hansen break type", ["C", "C/T", "C/S"], key="vecm_gh",
                            format_func={"C": "Level shift", "C/T": "Level shift with trend",
                                         "C/S": "Regime shift (intercept and slopes)"}.get)
    steps = c2.slider("Horizon for impulse responses and forecasts", 4, 24, 10, key="vecm_steps")
    go_btn = st.button("Test and estimate", type="primary", disabled=len(cols) < 2)

if go_btn:
    ui.record_run("vecm")
    d = ds.series(unit)[[ds.time, *cols]].dropna()
    note = ""
    if gaps(d[ds.time]):
        full = len(d)
        d = longest_run(d, ds.time)
        note = (f"The series has gaps, so only the longest unbroken stretch is used: "
                f"{d[ds.time].min()}–{d[ds.time].max()} ({len(d)} of {full} rows).")
    try:
        with st.spinner("Testing for cointegration and estimating..."):
            dd = d[cols].reset_index(drop=True)
            lags_t, lag_choice = inf.vecm_lag_order(dd, cols, min(6, max(1, len(dd) // 10)), det)
            kk = max(1, int(lag_choice.get("AIC", 1))) if lag_auto else int(k)
            det_order = {"n": -1, "ci": 0, "co": 0, "coli": 1, "colo": 1}[det]
            rank_t, rank_choice = inf.coint_rank(dd, cols, kk, det_order)
            r = int(rank_choice["Trace"]) if rank_auto else int(r_fixed)
            eg = inf.engle_granger(dd, cols[0], cols[1:])
            try:
                gh = inf.gregory_hansen(dd, cols[0], cols[1:], gh_model, lags="aic", maxlag=4)
            except Exception as err:
                gh = None
                note += f" Gregory-Hansen test not available: {err}"
            out = inf.vecm(dd, cols, max(r, 1), kk, det, steps=int(steps)) if r >= 1 else None
        st.session_state["vecm_out"] = dict(out=out, rank=rank_t, r=r, lags=lags_t, k=kk, eg=eg, gh=gh,
                                            cols=cols, note=note, unit=unit, det=det,
                                            t=d[ds.time].values)
        if out is not None:
            ui.record_model("vecm", f"VECM: {', '.join(ds.label(c) for c in cols)}"
                            + (f" ({unit})" if unit is not None else ""),
                            cg.vecm_code(ds, unit, cols, r, kk, det, int(steps)),
                            spec={"cols": list(cols), "rank": r, "k_ar_diff": kk, "deterministic": det,
                                  "steps": int(steps), "gh_model": gh_model, "time": ds.time},
                            data=d.reset_index(drop=True), out=out)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("vecm_out", None)

S = st.session_state.get("vecm_out")
if S:
    out, cols, r = S["out"], S["cols"], S["r"]
    if S["note"]:
        st.caption(S["note"].strip())
    lab = lambda c: ds.labels.get(c, c)
    trace = S["rank"]
    eg = S["eg"].tests.iloc[0]
    pts = [f"**Johansen trace test:** {r} cointegrating relation{'s' if r != 1 else ''} among "
           f"{len(cols)} variables (with {S['k']} lagged difference{'s' if S['k'] != 1 else ''})."]
    pts.append(f"**Engle-Granger:** ADF on the levels residuals = {eg['Statistic']:.3f} (5% critical "
               f"value {eg['5% cv']:.3f}): " + ("cointegrated." if eg["Statistic"] < eg["5% cv"]
                                                  else "no cointegration."))
    if S["gh"] is not None:
        g = S["gh"].tests.iloc[0]
        bi = int(g.iloc[6])
        when = S["t"][bi] if 0 <= bi < len(S["t"]) else bi
        pts.append(f"**Gregory-Hansen:** ADF* = {g['Statistic']:.3f} (5% cv {g['5% cv']:.2f}), break "
                   f"after {when}: " + ("cointegration with a structural break." if g["Statistic"] < g["5% cv"]
                                          else "no cointegration even allowing for a break."))
    if r == 0:
        pts.append("With no cointegration, model the variables in differences (a VAR in "
                   "differences on the VAR page) instead of a VECM.")
    if out is not None:
        b = out.beta.xs("_ce1", level="Relation") if "_ce1" in out.beta.index.get_level_values(0) else out.beta
        terms = [f"{-float(b.loc[c, 'Coefficient']):+.4g}·{lab(c)}" for c in cols[1:] if c in b.index]
        pts.append(f"**Long run (first relation):** {lab(cols[0])} = " + " ".join(terms)
                   + " + constant, normalising on the first variable.")
        we = out.weak_exog[out.weak_exog["Test"].str.endswith("(LR)")]
        adj = [lab(t.replace("Weak exogeneity of ", "").replace(" (LR)", "")) for t, p_ in
               zip(we["Test"], we["p-value"]) if p_ < 0.05]
        ex = [lab(t.replace("Weak exogeneity of ", "").replace(" (LR)", "")) for t, p_ in
              zip(we["Test"], we["p-value"]) if p_ >= 0.05]
        if adj:
            pts.append(f"**Adjustment:** {', '.join(adj)} move{'s' if len(adj) == 1 else ''} back towards "
                       f"the long run; {', '.join(ex) or 'none'} {'is' if len(ex) == 1 else 'are'} weakly "
                       "exogenous (drive the relationship without adjusting to it).")
        if not out.stable:
            pts.append("**Warning:** some roots beyond the imposed unit roots lie outside the unit "
                       "circle; the model is not stable.")
    ui.interpretation(pts)
    if out is not None:
        ui.rq_answer("vecm", out, None, ds)

    tabs = st.tabs(["Cointegration tests", "Long run (β)", "Adjustment (α)", "Short run",
                    "Impulse responses", "Forecast", "Diagnostics"])
    with tabs[0]:
        st.markdown("**Johansen rank test**")
        st.dataframe(ui.fmt_table(trace), hide_index=True, width="stretch")
        st.markdown("**Lag-order selection** (number of lagged differences)")
        st.dataframe(ui.fmt_table(S["lags"]), width="stretch")
        st.markdown("**Engle-Granger and Gregory-Hansen** (residual-based; single equation)")
        res = pd.concat([S["eg"].tests] + ([S["gh"].tests] if S["gh"] is not None else []),
                        ignore_index=True)
        st.dataframe(ui.fmt_table(res), hide_index=True, width="stretch")
        ui.explain_tests(pd.concat([pd.DataFrame([{"Test": "Johansen trace", "Statistic": np.nan,
                                                   "p-value": np.nan}]), res], ignore_index=True), "vecm_ct")
        if S["gh"] is not None and len(S["gh"].path):
            pth = S["gh"].path
            x = [S["t"][int(i)] if int(i) < len(S["t"]) else i for i in pth["break"]]
            fig = go.Figure(go.Scatter(x=x, y=pth["ADF"], mode="lines", line=dict(color=ui.TEAL_DARK)))
            fig.add_hline(y=float(S["gh"].tests.iloc[0]["5% cv"]), line_dash="dash",
                          line_color=ui.CORAL, annotation_text="5% critical value")
            fig.update_layout(height=300, title="Gregory-Hansen ADF statistic by break date",
                              margin=dict(t=50))
            st.plotly_chart(fig, width="stretch")
    if out is None:
        st.stop()
    with tabs[1]:
        ui.show_coefs(out.beta.reset_index().assign(Variable=lambda t: t["Relation"] + ": " + t["Variable"])
                      .set_index("Variable").drop(columns=["Relation"]), ds.labels)
    with tabs[2]:
        ui.show_coefs(out.alpha.reset_index().assign(Variable=lambda t: t["Equation"] + " ← " + t["Relation"])
                      .set_index("Variable").drop(columns=["Equation", "Relation"]), ds.labels)
        st.dataframe(ui.fmt_table(out.weak_exog), hide_index=True, width="stretch")
        ui.explain_tests(out.weak_exog, "vecm_we")
    with tabs[3]:
        sr = out.short_run.reset_index()
        sr["Variable"] = sr["Equation"] + ": " + sr["Variable"]
        ui.show_coefs(sr.drop(columns=["Equation"]).set_index("Variable"), ds.labels)
    with tabs[4]:
        irf = out.irf
        n = len(cols)
        fig = make_subplots(rows=n, cols=n, subplot_titles=[f"{lab(i)[:18]} → {lab(j)[:18]}"
                                                           for j in cols for i in cols],
                            vertical_spacing=0.08)
        for a, resp in enumerate(cols):
            for b_, imp in enumerate(cols):
                g = irf[(irf["impulse"] == imp) & (irf["response"] == resp)]
                fig.add_scatter(x=g["horizon"], y=g["value"], mode="lines", showlegend=False,
                                line=dict(color=ui.TEAL_DARK), row=a + 1, col=b_ + 1)
                fig.add_hline(y=0, line_color="#CBD5E1", row=a + 1, col=b_ + 1)
        fig.update_layout(height=260 * n, title="Orthogonalised impulse responses (shocks do not die out "
                          "in a VECM: permanent effects are expected)", margin=dict(t=70))
        fig.update_annotations(font_size=10)
        st.plotly_chart(fig, width="stretch")
    with tabs[5]:
        fc = out.forecast
        for c in cols:
            g = fc[fc["variable"] == c]
            fig = go.Figure()
            fig.add_scatter(x=g["step"], y=g["high"], mode="lines", line=dict(width=0), showlegend=False)
            fig.add_scatter(x=g["step"], y=g["low"], mode="lines", fill="tonexty",
                            fillcolor="rgba(20,184,166,.18)", line=dict(width=0), name="95% interval")
            fig.add_scatter(x=g["step"], y=g["mean"], mode="lines+markers", name="Forecast",
                            line=dict(color=ui.TEAL_DARK, width=3))
            fig.update_layout(height=260, title=lab(c), xaxis_title="Steps ahead", margin=dict(t=40))
            st.plotly_chart(fig, width="stretch")
    with tabs[6]:
        st.dataframe(ui.fmt_table(out.diagnostics), hide_index=True, width="stretch")
        ui.explain_tests(out.diagnostics, "vecm_diag")
        st.markdown("**Stability (eigenvalues of the companion matrix)**")
        st.dataframe(ui.fmt_table(out.roots), hide_index=True, width="stretch")
        ui.show_stats(out.stats)
    ui.credibility("vecm", f"VECM: {', '.join(lab(c) for c in cols)}", cred.vecm(out, trace, S["r"]))
    ui.downloads("vecm", {"Beta": out.beta, "Alpha": out.alpha, "Short run": out.short_run,
                          "Weak exogeneity": out.weak_exog.set_index("Test"),
                          "Johansen": trace.set_index(trace.columns[0])})

ui.footer()
