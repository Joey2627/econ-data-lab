import pandas as pd
import streamlit as st

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import inference as inf
from econlab import ui

ui.header("IV / 2SLS", "Instrumental variables for regressors that are endogenous: reverse "
          "causality, omitted variables or measurement error.", image="card_iv.png",
          eyebrow="Regression")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("iv", ds)

with st.container(border=True):
    y = ui.pick_var("Dependent variable (y)", ds, "iv_y")
    endog = ui.pick_vars("Endogenous regressor(s): the variables you suspect are endogenous", ds,
                         "iv_endog", exclude=[y])
    instr = ui.pick_vars("Instrument(s): affect y only through the endogenous regressors", ds,
                         "iv_instr", exclude=[y, *endog])
    exog = ui.pick_vars("Exogenous controls (optional)", ds, "iv_exog", exclude=[y, *endog, *instr])
    c0, c1, c2 = st.columns(3)
    ESTS = {**adv.IV_ESTIMATORS, "fuller1": "Fuller LIML (α = 1, nearly unbiased with weak IV)",
            "fuller4": "Fuller LIML (α = 4, lowest mean squared error)"}
    estimator = c0.selectbox("Estimator", list(ESTS), format_func=ESTS.get,
                             key="iv_est",
                             help="2SLS is the default. LIML is less biased when instruments are "
                                  "weak or many. Efficient GMM uses the instruments optimally "
                                  "under heteroskedasticity (only differs when overidentified).")
    covs = dict(adv.IV_COV)
    if not ds.entity:
        covs.pop("clustered")
    cov = c1.selectbox("Standard errors", list(covs), format_func=covs.get, key="iv_cov")
    sample = "All"
    fe, te = False, False
    if ds.entity:
        sample = c2.selectbox("Sample", ["All", *ds.entities()], key="iv_sample")
        if sample == "All" and ds.time:
            c1_, c2_ = st.columns(2)
            fe = c1_.toggle(f"{ds.entity.title()} fixed effects (within IV, as xtivreg, fe)", False,
                            key="iv_fe", help="Removes everything constant about each unit before "
                                              "instrumenting. Not available with Fuller or HAC errors.")
            te = c2_.toggle("Period dummies", False, key="iv_te", disabled=not fe)
    if fe and (estimator.startswith("fuller") or cov == "kernel"):
        st.caption("Fixed-effects IV uses 2SLS, LIML or GMM with classical, robust or clustered errors.")
    go = st.button(f"Estimate {estimator.upper()}", type="primary", disabled=not (endog and instr))

if go:
    ui.record_run("iv")
    d = ds.df if sample == "All" else ds.df[ds.df[ds.entity] == sample]
    try:
        fe_ok = fe and not estimator.startswith("fuller") and cov != "kernel"
        if fe_ok:
            res = inf.panel_iv(d, ds.entity, ds.time, y, endog, instr, exog, cov, te, estimator)
        elif estimator.startswith("fuller"):
            res = inf.fuller_liml(d, y, endog, instr, exog, float(estimator[6:]),
                                  cov if cov != "kernel" else "robust", ds.entity)
        else:
            res = adv.iv2sls(d, y, endog, instr, exog, cov, ds.entity, estimator)
        weak = None
        if not fe_ok and cov != "kernel":
            try:
                weak = inf.weak_iv_tests(d, y, endog, instr, exog, cov, ds.entity,
                                         "liml" if estimator in ("liml",) or estimator.startswith("fuller")
                                         else "2sls")
            except Exception:
                weak = None
        st.session_state["iv_out"] = (res, y, covs[cov] + (f"; {ds.entity} fixed effects" if fe_ok else ""),
                                      endog, instr, weak)
        ui.record_model("iv", f"IV / {estimator.upper()}{' (FE)' if fe_ok else ''}: {ds.label(y)}",
                        cg.iv_code(ds, y, endog, instr, exog, cov, sample, estimator, fe_ok, te),
                        spec={"y": y, "endog": endog, "instr": instr, "exog": exog, "cov": cov,
                              "entity": ds.entity, "time": ds.time, "estimator": estimator,
                              "fe": fe_ok, "time_effects": te},
                        data=d[list(dict.fromkeys(([ds.entity] if ds.entity else [])
                                                  + ([ds.time] if fe_ok and ds.time else [])
                                                  + [y, *endog, *exog, *instr]))]
                        .replace([float("inf"), -float("inf")], float("nan"))
                        .dropna(subset=[y, *endog, *exog, *instr]),
                        out=st.session_state["iv_out"][0])
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("iv_out", None)

saved = st.session_state.get("iv_out")
if saved:
    out, y, cov_label, endog_, instr_, weak_t = saved if len(saved) == 6 else (*saved, None)
    st.subheader(ds.labels.get(y, y))
    st.caption(f"{out.nobs:,} observations · {cov_label} standard errors")
    ui.stat_tiles(out.stats, ["Observations", "R-squared", "Adjusted R-squared", "Prob (Wald)"])
    ui.interpretation(interp.iv(out, y, endog_, instr_, ds.labels))
    ui.rq_answer("iv", out, y, ds)

    est_name = out.estimator.upper()
    st.markdown("#### 1. First stage: are the instruments strong?")
    st.dataframe(ui.fmt_table(out.first_stage.rename(index=lambda i: ds.labels.get(i, i))),
                 width="stretch")
    if not out.first_coefs.empty:
        with st.expander("First-stage coefficients of the instruments"):
            fc = ui.standard_coefs(out.first_coefs)
            fc.index = fc.index.map(lambda t: f"{ds.labels.get(t[0], t[0])} ← {ds.labels.get(t[1], t[1])}")
            st.dataframe(ui.fmt_table(fc), width="stretch")
            st.caption("Each instrument's effect on the endogenous regressor, holding the controls "
                       "fixed. Check the signs make economic sense: that is the relevance story "
                       "a referee will ask for.")
    weak = (out.first_stage["First-stage F"] < 10).any()
    ui.verdict("Warning: at least one first-stage F is below 10, so the instruments may be weak and "
               "2SLS can be badly biased." if weak else
               "The instruments look strong: every first-stage F is above the rule-of-thumb 10.")

    wt = weak_t if weak_t is not None else (
        out.tests[out.tests["Test"].str.contains("Cragg|Kleibergen|Anderson canon", case=False)]
        if len(out.tests) else None)
    if wt is not None and len(wt):
        st.markdown("**Weak-instrument tests** (as Stata's ivreg2)")
        st.dataframe(ui.fmt_table(wt), hide_index=True, width="stretch")
        sy = getattr(weak_t, "attrs", {}).get("stock_yogo") if weak_t is not None else None
        if sy is not None and len(sy):
            with st.expander("Stock-Yogo critical values"):
                st.dataframe(ui.fmt_table(sy), hide_index=True, width="stretch")
                st.caption("Weak instruments are rejected when the F statistic exceeds the critical "
                           "value: e.g. above the '10% maximal IV size' value, a nominal 5% Wald test "
                           "rejects at most 10% of the time. With robust or clustered errors, compare "
                           "the Kleibergen-Paap F with these values as a rough guide.")
        ui.explain_tests(wt, "iv_weak")

    st.markdown(f"#### 2. Second stage: {est_name} estimates")
    ui.results("iv", out, [{"depvar": y, "se_note": cov_label, "name": est_name}], ds.labels)

    st.markdown("#### 3. Specification tests")
    if len(out.tests):
        st.dataframe(ui.fmt_table(out.tests), hide_index=True, width="stretch")
        ui.explain_tests(pd.concat([out.tests, pd.DataFrame([{
            "Test": "First-stage F", "Statistic": float("nan"), "p-value": float("nan")}])]), "iv")
        st.caption("Wu-Hausman / C statistic: rejecting means OLS is inconsistent and IV is "
                   "needed. Anderson-Rubin: a test of the endogenous effect that stays valid even "
                   "with weak instruments; if it rejects, the effect is not zero whatever the "
                   "instrument strength. Sargan, Wooldridge and Hansen J (only with more "
                   "instruments than endogenous regressors): rejecting means at least one "
                   "instrument is invalid.")

    with st.expander("Compare with OLS (ignoring endogeneity)", expanded=True):
        from econlab.publish import column_from
        ui.standard_table([column_from("iv_ols", out, ds.labels, depvar=y, se_note=cov_label),
                           column_from("iv", out, ds.labels, depvar=y, se_note=cov_label,
                                       name=est_name)], "iv_vs_ols", labels=ds.labels)
        st.caption("If OLS and IV differ a lot, endogeneity matters. A larger IV coefficient "
                   "often points to measurement error or omitted variables biasing OLS toward zero.")
    with st.expander("Full linearmodels output"):
        st.code(str(out.result.summary), language=None)
    ui.credibility("iv", f"IV / {est_name}: {ds.label(y)}", cred.iv(out, len(instr_), len(endog_)))
    ui.pin_button("iv", out, [{"depvar": y, "se_note": cov_label, "name": est_name}])
    ui.downloads("iv2sls", {"Coefficients": out.table, "First stage": out.first_stage,
                            "Tests": out.tests.set_index("Test") if len(out.tests) else out.tests},
                 str(out.result.summary))

ui.footer()
