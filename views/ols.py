import plotly.express as px
import streamlit as st

from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import models, ui

ui.header("OLS regression", "Ordinary least squares with robust inference and diagnostics.",
          image="card_ols.png", eyebrow="Regression")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("ols", ds)

with st.container(border=True):
    y = ui.pick_var("Dependent variable (y)", ds, "ols_y")
    xs =ui.pick_vars("Explanatory variables (x)", ds, "ols_x", exclude=[y])
    c1, c2, c3, c4 = st.columns(4)
    covs = dict(models.COV_TYPES)
    if not ds.entity:
        covs.pop("cluster")
    cov = c1.selectbox("Standard errors", list(covs), format_func=covs.get, key="ols_cov")
    hac = c2.number_input("HAC lags (0 = automatic)", 0, 20, 0, disabled=cov != "HAC")
    constant = c3.checkbox("Include constant", True)
    sample = "All"
    if ds.entity:
        sample = c4.selectbox(f"Sample", ["All", *ds.entities()], key="ols_sample",
                              help=f"Use every {ds.entity}, or just one.")
    if ds.time and ds.df[ds.time].dtype.kind in "iu":
        lo, hi = int(ds.df[ds.time].min()), int(ds.df[ds.time].max())
        if lo < hi:
            yrs = st.slider("Periods", lo, hi, (lo, hi), key="ols_years")
        else:
            yrs = (lo, hi)
    else:
        yrs = None
    go = st.button("Run regression", type="primary", disabled=not xs)

if go:
    ui.record_run("ols")
    d = ds.df
    if sample != "All":
        d = d[d[ds.entity] == sample]
    if yrs:
        d = d[d[ds.time].between(*yrs)]
    try:
        ts = bool(ds.time) and (not ds.entity or sample != "All")
        if ts:
            d = d.sort_values(ds.time)
        st.session_state["ols_out"] = models.ols(d, y, xs, cov, hac or None,
                                                 groups=ds.entity, constant=constant,
                                                 time_series=ts)
        st.session_state["ols_meta"] = (y, xs, covs[cov], sample)
        ui.record_model("ols", f"OLS: {ds.label(y)}",
                        cg.ols_code(ds, y, xs, cov, hac, constant, sample, yrs),
                        spec={"y": y, "xs": xs, "cov": cov, "hac": hac, "constant": constant,
                              "entity": ds.entity, "time": ds.time},
                        data=d.loc[st.session_state["ols_out"].data.index,
                                   list(dict.fromkeys([c for c in (ds.entity, ds.time) if c]
                                                      + [y, *xs]))],
                        out=st.session_state["ols_out"])
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("ols_out", None)

out = st.session_state.get("ols_out")
if out is not None and st.session_state.get("ols_meta", (None,))[0] in ds.df.columns:
    y, xs, cov_label, sample = st.session_state["ols_meta"]
    st.subheader(f"{ds.labels.get(y, y)}")
    st.caption(f"{out.nobs:,} observations · {cov_label} standard errors"
               + (f" · sample: {sample}" if sample != "All" else ""))
    ui.stat_tiles(out.stats, ["Observations", "R-squared", "Adjusted R-squared", "Prob (F statistic)"])
    cov_key = next((k for k, v in models.COV_TYPES.items() if v == cov_label), "HC1")
    ui.interpretation(interp.ols(out, y, ds.labels, cov_key))
    ui.rq_answer("ols", out, y, ds)
    ui.results("ols", out, [{"depvar": y, "se_note": cov_label}], ds.labels)
    with st.expander("All model statistics"):
        ui.show_stats(out.stats)
    sc = models.standardized_coefs(out, y)
    if not sc.empty:
        with st.expander("Standardized coefficients and elasticities"):
            st.dataframe(ui.fmt_table(sc.rename(index=lambda i: ds.labels.get(i, i)), 3),
                         width="stretch")
            st.caption("Beta: the change in y, in standard deviations, for a one-standard-deviation "
                       "change in x; it lets you compare variables measured in different units. "
                       "Elasticity: the % change in y for a 1% change in x, at the sample means "
                       "(meaningful for variables in levels, not in rates or logs).")

    st.markdown("**Diagnostics**")
    st.dataframe(ui.fmt_table(out.diagnostics), hide_index=True, width="stretch")
    ui.explain_tests(out.diagnostics, "ols")
    if not out.vif.empty:
        vif = out.vif.assign(Variable=lambda t: t["Variable"].map(lambda c: ds.labels.get(c, c)))
        st.markdown("**Multicollinearity (VIF; above 10 is a warning sign)**")
        st.dataframe(ui.fmt_table(vif, 2), hide_index=True, width="stretch")

    with st.expander("Residual plots"):
        import numpy as np
        from scipy import stats as sps
        res = out.result
        c1, c2, c3 = st.columns(3)
        f1 = px.scatter(x=res.fittedvalues, y=res.resid, labels={"x": "Fitted", "y": "Residual"},
                        template=ui.TEMPLATE, title="Residuals vs fitted")
        f1.add_hline(y=0, line_dash="dot")
        c1.plotly_chart(f1, width="stretch")
        f2 = px.histogram(x=res.resid, nbins=30, labels={"x": "Residual"},
                          template=ui.TEMPLATE, title="Residual distribution")
        c2.plotly_chart(f2, width="stretch")
        r = np.sort(np.asarray(res.resid) / np.std(res.resid))
        q = sps.norm.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))
        f3 = px.scatter(x=q, y=r, labels={"x": "Normal quantiles", "y": "Standardized residual"},
                        template=ui.TEMPLATE, title="Normal Q-Q plot")
        f3.add_scatter(x=[q.min(), q.max()], y=[q.min(), q.max()], mode="lines",
                       line=dict(dash="dash", color=ui.CORAL), showlegend=False)
        c3.plotly_chart(f3, width="stretch")

    with st.expander("Influential observations"):
        inf, cut = models.influence(out)
        ids = [c for c in (ds.entity, ds.time) if c]
        shown = ds.df.loc[inf.index, ids].join(inf) if ids else inf
        st.dataframe(ui.fmt_table(shown, 3), hide_index=True, width="stretch")
        n_inf = int((inf["Influential?"] == "Yes").sum())
        cook_cut = cut["Cook's distance"]
        st.caption(f"The rows that move the estimates most. Cut-offs: Cook's distance > "
                   f"{cook_cut:.3f} (4/n), leverage > {cut['Leverage']:.3f} (2k/n), "
                   "|studentized residual| > 3. "
                   + (f"{n_inf} of the top rows pass a cut-off: check they are not data errors, and "
                      "re-run without them as a robustness check." if n_inf else
                      "No row stands out."))

    with st.expander("Full statsmodels output"):
        st.code(out.result.summary().as_text(), language=None)

    if out.result.model.k_constant:
        ui.bootstrap_panel("ols", ds.df.loc[out.data.index], y, xs,
                           ds.entity if ds.is_panel else None, labels=ds.labels)
    rq_x = (ui.get_rq() or {}).get("x")
    key = rq_x if rq_x in xs else xs[0]
    ui.credibility("ols", f"OLS: {ds.label(y)}", cred.ols(out, cov_key, ds.is_panel),
                   robustness=lambda: cred.robustness_ols(ds.df.loc[out.data.index], y, xs, key,
                                                          cov_key, ds.entity, ds.time))
    ui.pin_button("ols", out, [{"depvar": y, "se_note": cov_label}])
    ui.downloads("ols", {"Coefficients": out.table, "Model stats": out.stats,
                         "Diagnostics": out.diagnostics.set_index("Test")},
                 out.result.summary().as_text())

ui.footer()
