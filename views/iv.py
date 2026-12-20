import pandas as pd
import streamlit as st

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import ui

ui.header("IV / 2SLS", "Instrumental variables for regressors that are endogenous: reverse "
          "causality, omitted variables or measurement error.", image="card_iv.png",
          eyebrow="Regression")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)

with st.container(border=True):
    y = ui.pick_var("Dependent variable (y)", ds, "iv_y")
    endog = ui.pick_vars("Endogenous regressor(s): the variables you suspect are endogenous", ds,
                         "iv_endog", exclude=[y])
    instr = ui.pick_vars("Instrument(s): affect y only through the endogenous regressors", ds,
                         "iv_instr", exclude=[y, *endog])
    exog = ui.pick_vars("Exogenous controls (optional)", ds, "iv_exog", exclude=[y, *endog, *instr])
    c1, c2 = st.columns(2)
    covs = dict(adv.IV_COV)
    if not ds.entity:
        covs.pop("clustered")
    cov = c1.selectbox("Standard errors", list(covs), format_func=covs.get, key="iv_cov")
    sample = "All"
    if ds.entity:
        sample = c2.selectbox("Sample", ["All", *ds.entities()], key="iv_sample")
    go = st.button("Estimate 2SLS", type="primary", disabled=not (endog and instr))

if go:
    ui.record_run("iv")
    d = ds.df if sample == "All" else ds.df[ds.df[ds.entity] == sample]
    try:
        st.session_state["iv_out"] = (adv.iv2sls(d, y, endog, instr, exog, cov, ds.entity), y,
                                      covs[cov], endog, instr)
        ui.record_model("iv", f"IV / 2SLS: {ds.label(y)}",
                        cg.iv_code(ds, y, endog, instr, exog, cov, sample),
                        spec={"y": y, "endog": endog, "instr": instr, "exog": exog, "cov": cov,
                              "entity": ds.entity},
                        data=d[list(dict.fromkeys(([ds.entity] if ds.entity else [])
                                                  + [y, *endog, *exog, *instr]))]
                        .replace([float("inf"), -float("inf")], float("nan"))
                        .dropna(subset=[y, *endog, *exog, *instr]),
                        out=st.session_state["iv_out"][0])
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("iv_out", None)

saved = st.session_state.get("iv_out")
if saved:
    out, y, cov_label, endog_, instr_ = saved
    st.subheader(ds.labels.get(y, y))
    st.caption(f"{out.nobs:,} observations · {cov_label} standard errors")
    ui.stat_tiles(out.stats, ["Observations", "R-squared", "Adjusted R-squared", "Prob (Wald)"])
    ui.interpretation(interp.iv(out, y, endog_, instr_, ds.labels))
    ui.rq_answer("iv", out, y, ds)

    st.markdown("#### 1. First stage: are the instruments strong?")
    st.dataframe(ui.fmt_table(out.first_stage.rename(index=lambda i: ds.labels.get(i, i))),
                 width="stretch")
    weak = (out.first_stage["First-stage F"] < 10).any()
    ui.verdict("Warning: at least one first-stage F is below 10, so the instruments may be weak and "
               "2SLS can be badly biased." if weak else
               "The instruments look strong: every first-stage F is above the rule-of-thumb 10.")

    st.markdown("#### 2. Second stage: 2SLS estimates")
    ui.show_coefs(out.table, ds.labels)

    st.markdown("#### 3. Specification tests")
    if len(out.tests):
        st.dataframe(ui.fmt_table(out.tests), hide_index=True, width="stretch")
        st.caption("Wu-Hausman: rejecting means OLS is inconsistent and IV is needed. Sargan and "
                   "Wooldridge (only with more instruments than endogenous regressors): rejecting "
                   "means at least one instrument is invalid.")

    with st.expander("Compare with OLS (ignoring endogeneity)"):
        comp = pd.DataFrame({"OLS": out.ols_table["Coefficient"], "2SLS": out.table["Coefficient"],
                             "OLS s.e.": out.ols_table["Std. error"],
                             "2SLS s.e.": out.table["Std. error"]})
        st.dataframe(ui.fmt_table(comp.rename(index=lambda i: ds.labels.get(i, i))), width="stretch")
    with st.expander("Full linearmodels output"):
        st.code(str(out.result.summary), language=None)
    ui.credibility("iv", f"IV / 2SLS: {ds.label(y)}", cred.iv(out, len(instr_), len(endog_)))
    ui.pin_button("iv", out, [{"depvar": y, "se_note": cov_label}])
    ui.downloads("iv2sls", {"Coefficients": out.table, "First stage": out.first_stage,
                            "Tests": out.tests.set_index("Test") if len(out.tests) else out.tests},
                 str(out.result.summary))

ui.footer()
