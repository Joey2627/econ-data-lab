import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from econlab import codegen as cg
from econlab import credibility as cred
from econlab import pardl, ui
from econlab.interpret import pval

ui.header("Panel ARDL (PMG, MG, DFE)", "Long-run relationships in long panels: a long run shared "
          "by every unit, with each unit's own short-run dynamics and speed of adjustment "
          "(Pesaran, Shin and Smith 1999).", image="card_ardl.png", eyebrow="Panel time series")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("pardl", ds)

if not (ds.is_panel and ds.time):
    st.info("Panel ARDL needs panel data: several units (such as countries) observed over many "
            "periods, with a time column.")
    st.stop()

EST = {"pmg": "Pooled mean group (PMG)", "mg": "Mean group (MG)", "dfe": "Dynamic fixed effects (DFE)"}

with st.container(border=True):
    y = ui.pick_var("Dependent variable (y, in levels)", ds, "pardl_y")
    xs = ui.pick_vars("Long-run regressors (x, in levels)", ds, "pardl_x", exclude=[y])
    c1, c2, c3, c4 = st.columns(4)
    p = c1.number_input("Lags of y (p)", 1, 4, 1, key="pardl_p",
                        help="ARDL(p, q): p lags of y; the error-correction form uses p − 1 lagged "
                             "differences of y.")
    q = c2.number_input("Lags of each x (q)", 0, 4, 1, key="pardl_q")
    show = c3.selectbox("Report", list(EST), format_func=EST.get, key="pardl_show")
    cov = c4.selectbox("DFE standard errors", ["clustered", "unadjusted"],
                       format_func={"clustered": "Clustered by unit", "unadjusted": "Classical"}.get,
                       key="pardl_cov")
    st.caption(f"All three estimators are fitted on the same sample, and the Hausman tests compare "
               f"them. Each {ds.entity} needs enough periods for its own short-run regression: "
               f"with annual data, ARDL(1,1) is the usual start.")
    go_btn = st.button("Estimate", type="primary", disabled=not xs)

if go_btn:
    ui.record_run("pardl")
    try:
        with st.spinner("Estimating PMG, MG and DFE..."):
            fits, tests = pardl.compare(ds.df, ds.entity, ds.time, y, xs, int(p), int(q), cov)
        st.session_state["pardl_out"] = (fits, tests, y, xs, int(p), int(q), cov)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("pardl_out", None)

saved = st.session_state.get("pardl_out")
if saved:
    fits, tests, y, xs, p, q, cov = saved
    out = fits[show]
    ui.record_model("pardl", f"Panel ARDL ({show.upper()}): {ds.label(y)}",
                    cg.pardl_code(ds, y, xs, p, q, show, cov),
                    spec={"y": y, "xs": list(xs), "p": p, "q": q, "estimator": show, "cov": cov,
                          "entity": ds.entity, "time": ds.time},
                    data=ds.df.loc[ds.df[ds.entity].isin(out.units.index),
                                   [ds.entity, ds.time, y, *xs]].dropna(), out=out)
    lab = ds.labels.get(y, y)
    st.subheader(f"{EST[show]}: {lab}")
    for n in out.notes:
        st.caption(n)
    ect = out.short_run.loc["ECT"] if "ECT" in out.short_run.index else None
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Speed of adjustment (ECT)", f"{ect['Coefficient']:.3f}" if ect is not None else "–")
    hl = pardl.half_life(float(ect["Coefficient"])) if ect is not None else np.nan
    c2.metric("Half-life of a shock", f"{hl:.1f} periods" if np.isfinite(hl) else "–")
    c3.metric(f"{ds.entity.title()}s", int(out.stats.loc["Units", "Value"]))
    c4.metric("Observations", f"{out.nobs:,}")

    pts = []
    if ect is not None:
        phi, pe = float(ect["Coefficient"]), float(ect["p-value"])
        if -2 < phi < 0 and pe < 0.05:
            pts.append(f"**A long-run relationship exists:** the error-correction term is negative "
                       f"and significant ({phi:.3f}, {pval(pe)}). About {abs(phi):.0%} of a gap from "
                       f"the long run closes each period"
                       + (f"; half of a shock is gone after {hl:.1f} periods." if np.isfinite(hl) else "."))
        elif phi >= 0:
            pts.append(f"**No error correction:** the adjustment coefficient is not negative "
                       f"({phi:.3f}), so the model does not return to a long-run relationship. "
                       "The long-run coefficients below should not be interpreted.")
        else:
            pts.append(f"The error-correction term ({phi:.3f}) is not significant ({pval(pe)}): weak "
                       "evidence of a long-run relationship.")
    for x in xs:
        if x in out.long_run.index:
            r = out.long_run.loc[x]
            pts.append(f"In the long run, a one-unit higher {ds.label(x)} goes with "
                       f"{r['Coefficient']:+.4g} in {lab} ({pval(r['p-value'])}).")
    h = tests[tests["Test"].str.contains("PMG", case=False)] if len(tests) else tests
    if len(h):
        hp = float(h["p-value"].iloc[0])
        pts.append("**Hausman MG vs PMG:** " + (
            f"p = {hp:.3f}, so the common long run is not rejected: PMG is preferred (efficient)."
            if hp >= 0.05 else f"p = {hp:.3f}: long-run effects differ by {ds.entity}, so report MG."))
    ui.interpretation(pts)
    ui.rq_answer("pardl", out, y, ds)

    t1, t2, t3, t4 = st.tabs(["Long run, all estimators", "Short run", f"By {ds.entity}",
                              "Tests"])
    with t1:
        st.markdown("Long-run coefficients (θ). PMG pools them; MG averages each "
                    f"{ds.entity}'s own; DFE pools everything except the intercepts.")
        ui.results("pardl", fits, [{"depvar": y, "estimator": e, "entity": ds.entity}
                                   for e in ("pmg", "mg", "dfe")], ds.labels,
                    detailed=out.long_run, key="pardl_lr", title="Panel ARDL: long-run estimates")
    with t2:
        st.markdown("Short-run coefficients" + (f", averaged across {ds.entity}s" if show != "dfe"
                                                else "") + ". ECT is the speed of adjustment.")
        ui.show_coefs(out.short_run, ds.labels)
    with t3:
        u = out.units
        if "ECT" in u.columns:
            uu = u.sort_values("ECT")
            fig = go.Figure(go.Bar(x=uu["ECT"], y=[str(i) for i in uu.index], orientation="h",
                                   marker_color=[ui.TEAL_DARK if v < 0 else ui.CORAL for v in uu["ECT"]]))
            fig.update_layout(height=max(300, 22 * len(uu)), title=f"Speed of adjustment by {ds.entity}",
                              xaxis_title="ECT (negative = returns to the long run)", margin=dict(t=50))
            st.plotly_chart(fig, width="stretch")
        st.dataframe(ui.fmt_table(u), width="stretch")
        if len(out.dropped):
            st.markdown("**Left out**")
            st.dataframe(out.dropped, hide_index=True, width="stretch")
    with t4:
        allt = pd.concat([tests, out.tests], ignore_index=True)
        st.dataframe(ui.fmt_table(allt.drop(columns=[c for c in ("Note",) if c in allt.columns])),
                     hide_index=True, width="stretch")
        for n in tests.get("Note", pd.Series(dtype=str)).dropna():
            if n:
                st.caption(n)
        ui.explain_tests(allt, "pardl")
        ui.show_stats(out.stats)

    checks = cred.pardl(out, tests)
    ui.credibility("pardl", f"Panel ARDL ({show.upper()}): {lab}", checks)
    ui.pin_button("pardl", fits, [{"depvar": y, "estimator": show, "entity": ds.entity}])
    ui.downloads("pardl", {"Long run": out.long_run, "Short run": out.short_run, "Units": out.units,
                           "Tests": pd.concat([tests, out.tests]).set_index("Test")})

ui.footer()
