import streamlit as st

from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import models, ui

ui.header("Panel data", "Many units observed over time: fixed effects, random effects and more.",
          image="card_panel.png", eyebrow="Panel data")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)

if not (ds.is_panel and ds.time):
    st.info("Panel models need a unit column (such as country) and a time column with more than "
            "one unit. Load World Bank data for several countries, or set both columns when you upload.")
    st.stop()

with st.container(border=True):
    y = ui.pick_var("Dependent variable (y)", ds, "pn_y")
    xs = ui.pick_vars("Explanatory variables (x)", ds, "pn_x", exclude=[y])
    c1, c2 = st.columns(2)
    model = c1.selectbox("Estimator", list(models.PANEL_MODELS), format_func=models.PANEL_MODELS.get,
                         key="pn_model")
    cov = c2.selectbox("Standard errors", list(models.PANEL_COV), format_func=models.PANEL_COV.get,
                       key="pn_cov")
    c1, c2 = st.columns(2)
    units = c1.multiselect(f"{ds.entity.title()} (empty = all)", ds.entities(), key="pn_units")
    yrs = None
    if ds.df[ds.time].dtype.kind in "iu":
        lo, hi = int(ds.df[ds.time].min()), int(ds.df[ds.time].max())
        if lo < hi:
            yrs = c2.slider("Periods", lo, hi, (lo, hi), key="pn_years")
    c1, c2, c3 = st.columns(3)
    run = c1.button("Estimate", type="primary", disabled=not xs, width="stretch")
    run_h = c2.button("Hausman test (FE vs RE)", disabled=not xs, width="stretch")
    run_c = c3.button("Compare pooled / FE / RE / two-way", disabled=not xs, width="stretch")


def sample():
    d = ds.df
    if units:
        d = d[d[ds.entity].isin(units)]
    if yrs:
        d = d[d[ds.time].between(*yrs)]
    return d


try:
    if run:
        ui.record_run("panel")
        st.session_state["pn_spec"] = (y, xs, sample())
        st.session_state["pn_out"] = ("fit", models.panel(sample(), ds.entity, ds.time, y, xs, model, cov),
                                      model, cov)
        ui.record_model("panel", f"Panel, {models.PANEL_MODELS[model].lower()}: {ds.label(y)}",
                        cg.panel_code(ds, y, xs, model, cov, units, yrs),
                        spec={"y": y, "xs": xs, "model": model, "cov": cov,
                              "entity": ds.entity, "time": ds.time},
                        data=models.complete_rows(sample(), [ds.entity, ds.time, y, *xs]),
                        out=st.session_state["pn_out"][1])
    if run_h:
        st.session_state["pn_out"] = ("hausman", models.hausman(sample(), ds.entity, ds.time, y, xs))
    if run_c:
        st.session_state["pn_out"] = ("compare", models.compare_panel(
            sample(), ds.entity, ds.time, y, xs, ["pooled", "fe", "re", "twfe"], cov), cov)
except Exception as err:
    st.error(str(err))
    st.session_state.pop("pn_out", None)

saved = st.session_state.get("pn_out")
if saved and saved[0] == "fit":
    _, out, m, c = saved
    st.subheader(models.PANEL_MODELS[m])
    st.caption(f"{out.nobs:,} observations · {out.entities} {ds.entity} units · {out.periods} periods · "
               f"{models.PANEL_COV[c]} standard errors")
    ui.stat_tiles(out.stats, ["Observations", "R-squared (within)", "R-squared (overall)",
                              "Prob (F statistic)"])
    py, pxs, pdata = st.session_state.get("pn_spec", (y, xs, None))
    ui.interpretation(interp.panel(out, m, py, ds.labels, ds.entity or "unit"))
    ui.rq_answer("panel", out, py, ds)
    ui.show_coefs(out.table, ds.labels)
    if m in ("fe", "twfe", "te") and "const" in out.table.index:
        st.caption("The constant is the average of the fixed effects (as in Stata's xtreg, fe).")
    with st.expander("All model statistics"):
        ui.show_stats(out.stats)
    with st.expander("Full linearmodels output"):
        st.code(str(out.result.summary), language=None)
    rq_x = (ui.get_rq() or {}).get("x")
    key = rq_x if rq_x in pxs else pxs[0]
    ui.credibility("panel", f"Panel, {models.PANEL_MODELS[m].lower()}: {ds.label(py)}",
                   cred.panel(out, m, c),
                   robustness=(lambda: cred.robustness_panel(pdata, ds.entity, ds.time, py, pxs,
                                                             key, m, c))
                   if pdata is not None else None)
    ui.pin_button("panel", out, [{"depvar": py, "model": m, "entity": ds.entity, "time": ds.time,
                                  "se_note": models.PANEL_COV[c]}])
    ui.downloads("panel", {"Coefficients": out.table, "Model stats": out.stats},
                 str(out.result.summary))

elif saved and saved[0] == "hausman":
    h = saved[1]
    st.subheader("Hausman test")
    c1, c2, c3 = st.columns(3)
    c1.metric("χ² statistic", f"{h['statistic']:.3f}")
    c2.metric("Degrees of freedom", h["df"])
    c3.metric("p-value", f"{h['p-value']:.4f}")
    ui.interpretation(interp.hausman(h), key="hausman")
    st.dataframe(ui.fmt_table(h["comparison"].rename(index=lambda i: ds.labels.get(i, i))),
                 width="stretch")
    st.caption("H0: the unit effects are uncorrelated with the regressors. Uses classical "
               "covariance matrices, as in the textbook test.")
    ui.downloads("hausman", {"Comparison": h["comparison"]})

elif saved and saved[0] == "compare":
    table, c = saved[1], saved[2]
    st.subheader("Model comparison")
    st.caption(f"Standard errors in parentheses ({models.PANEL_COV[c]}). "
               "\\*\\*\\* p<0.01, \\*\\* p<0.05, \\* p<0.1")
    shown = table.copy()
    shown.index = [ds.labels.get(i, i) for i in shown.index]
    st.dataframe(shown, width="stretch")
    ui.downloads("panel_compare", {"Comparison": table})

ui.footer()
