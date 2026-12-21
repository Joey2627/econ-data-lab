import numpy as np
import pandas as pd
import streamlit as st

from econlab import codegen as cg
from econlab import credibility as cred
from econlab import dpanel, models, ui
from econlab.interpret import pval

ui.header("Dynamic panel GMM", "Panels where the outcome depends on its own past: Arellano-Bond "
          "(difference GMM) and Blundell-Bond (system GMM), as in Stata's xtabond2.",
          image="card_panel.png", eyebrow="Panel data")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("dpanel", ds)

if not (ds.is_panel and ds.time and pd.api.types.is_numeric_dtype(ds.df[ds.time])):
    st.info("Dynamic panel GMM needs panel data: many units (such as countries) with a numeric "
            "time column (such as year).")
    st.stop()

with st.container(border=True):
    c1, c2 = st.columns([3, 1])
    with c1:
        y = ui.pick_var("Dependent variable (y)", ds, "dp_y")
    lags = c2.number_input("Lags of y", 1, 3, 1, key="dp_lags")
    xs = ui.pick_vars("Regressors (x)", ds, "dp_x", exclude=[y])
    c1, c2 = st.columns(2)
    endog = c1.multiselect("Endogenous regressors (instrumented with lags 2+)", xs,
                           format_func=ds.label, key="dp_endog",
                           help="Variables that respond to current shocks to y. The rest are "
                                "treated as exogenous unless marked predetermined.")
    pred = c2.multiselect("Predetermined regressors (instrumented with lags 1+)",
                          [x for x in xs if x not in endog], format_func=ds.label, key="dp_pred",
                          help="Not affected by current shocks, but possibly by past ones.")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Estimator", ["system", "difference"], key="dp_method",
                          format_func={"system": "System GMM (Blundell-Bond)",
                                       "difference": "Difference GMM (Arellano-Bond)"}.get)
    steps = c2.selectbox("Steps", ["two", "one"], key="dp_steps",
                         format_func={"two": "Two-step, Windmeijer-corrected errors",
                                      "one": "One-step, robust errors"}.get)
    maxlag = c3.selectbox("Deepest lag used as an instrument", [3, 4, 5, 6, None], index=1,
                          key="dp_maxlag", format_func=lambda v: "All available" if v is None else str(v),
                          help="Limiting the lags keeps the instrument count down; too many "
                               "instruments overfit the endogenous variables and weaken the "
                               "Hansen test.")
    c1, c2 = st.columns(2)
    collapse = c1.toggle("Collapse instruments (Roodman 2009)", True, key="dp_collapse")
    te = c2.toggle("Period dummies", True, key="dp_te",
                   help="Remove shocks common to all units in a period; recommended for the "
                        "AR(2) test to be valid.")
    go_btn = st.button("Estimate", type="primary")

if go_btn:
    ui.record_run("dpanel")
    kw = dict(lags=int(lags), method=method, steps=steps, gmm_lags=(2, maxlag), collapse=collapse,
              endogenous=list(endog), predetermined=list(pred), x_max_lag=maxlag,
              time_effects=te)
    try:
        with st.spinner("Estimating..."):
            out = dpanel.dynamic_gmm(ds.df, ds.entity, ds.time, y, list(xs), **kw)
        # The classic sanity check: rho should lie between fixed effects (biased down) and
        # pooled OLS (biased up).
        bounds = None
        try:
            d = ds.df[[ds.entity, ds.time, y, *xs]].sort_values([ds.entity, ds.time]).copy()
            lagname = f"L1.{y}"
            d[lagname] = d.groupby(ds.entity)[y].shift(1)
            ols = models.panel(d, ds.entity, ds.time, y, [lagname, *xs], "pooled", "clustered")
            fe = models.panel(d, ds.entity, ds.time, y, [lagname, *xs], "fe", "clustered")
            bounds = (float(ols.table.loc[lagname, "Coefficient"]),
                      float(fe.table.loc[lagname, "Coefficient"]))
        except Exception:
            pass
        st.session_state["dp_out"] = (out, y, list(xs), kw, bounds)
        ui.record_model("dpanel", f"Dynamic panel GMM ({method}): {ds.label(y)}",
                        cg.dpanel_code(ds, y, xs, kw),
                        spec={"y": y, "xs": list(xs), **kw, "gmm_lags": [2, maxlag],
                              "entity": ds.entity, "time": ds.time},
                        data=ds.df[[ds.entity, ds.time, y, *xs]], out=out)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("dp_out", None)

saved = st.session_state.get("dp_out")
if saved:
    out, y, xs, kw, bounds = saved
    lab = ds.labels.get(y, y)
    st.subheader(f"{'System' if out.method == 'system' else 'Difference'} GMM: {lab}")
    for w in out.warnings:
        st.warning(w)
    rho = out.table.loc["L1." + y] if "L1." + y in out.table.index else None
    T = out.tests.set_index("Test")
    ar2 = T[T.index.str.contains("AR\\(2\\)")]["p-value"]
    hj = T[T.index.str.startswith("Hansen J")]["p-value"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Persistence (lagged y)", f"{rho['Coefficient']:.3f}" if rho is not None else "–")
    c2.metric("AR(2) p-value", f"{float(ar2.iloc[0]):.3f}" if len(ar2) else "–")
    c3.metric("Hansen p-value", f"{float(hj.iloc[0]):.3f}" if len(hj) else "–")
    c4.metric("Instruments / groups", f"{out.n_instruments} / {out.n_groups}")

    pts = []
    if rho is not None:
        r = float(rho["Coefficient"])
        pts.append(f"**Persistence:** {lab} carries over {r:.0%} of last period's value "
                   f"({pval(rho['p-value'])})"
                   + (f"; the long-run multiplier is 1/(1 − ρ) = {1 / (1 - r):.2f}." if r < 1 else
                      ". A coefficient of 1 or more means the process is not stationary."))
        for x in xs:
            if x in out.table.index and r < 1:
                b = float(out.table.loc[x, "Coefficient"])
                pts.append(f"{ds.label(x)}: short-run effect {b:+.4g} "
                           f"({pval(out.table.loc[x, 'p-value'])}), long-run effect "
                           f"{b / (1 - r):+.4g}.")
    if len(ar2):
        p2 = float(ar2.iloc[0])
        pts.append(f"**AR(2):** p = {p2:.3f}. " + ("No second-order serial correlation, so lagged "
                   "levels are valid instruments." if p2 >= 0.05 else "**Warning:** second-order "
                   "correlation; start the instruments at lag 3 or add a lag of y."))
    if len(hj):
        ph = float(hj.iloc[0])
        pts.append(f"**Hansen test:** p = {ph:.3f}. " + (
            "**Suspiciously high**: with many instruments the test loses power (Roodman 2009)."
            if ph > 0.95 else "The instruments are not rejected." if ph >= 0.05 else
            "**The instruments are rejected**: reduce the lags or rethink the exogeneity assumptions."))
    if bounds and rho is not None:
        lo, hi = bounds[1], bounds[0]
        r = float(rho["Coefficient"])
        inside = min(lo, hi) - 0.02 <= r <= max(lo, hi) + 0.02
        pts.append(f"**Bond (2002) check:** the GMM persistence ({r:.3f}) should lie between fixed "
                   f"effects ({lo:.3f}, biased down) and pooled OLS ({hi:.3f}, biased up): "
                   + ("it does." if inside else "**it does not**, a sign of weak or invalid instruments."))
    ui.interpretation(pts)
    ui.rq_answer("dpanel", out, y, ds)

    ui.results("dpanel", out, [{"depvar": y, "entity": ds.entity, "time": ds.time}], ds.labels,
               title="Dynamic panel GMM")
    st.markdown("**Specification tests**")
    st.dataframe(ui.fmt_table(out.tests), hide_index=True, width="stretch")
    ui.explain_tests(out.tests, "dpanel")
    with st.expander("Instruments and model statistics"):
        st.dataframe(out.instruments, hide_index=True, width="stretch")
        ui.show_stats(out.stats)
    checks = cred.dpanel(out, bounds, y)
    ui.credibility("dpanel", f"Dynamic panel GMM: {lab}", checks)
    ui.pin_button("dpanel", out, [{"depvar": y, "entity": ds.entity, "time": ds.time}])
    ui.downloads("dpanel", {"Coefficients": out.table, "Tests": out.tests.set_index("Test"),
                            "Instruments": out.instruments})

ui.footer()
