import numpy as np
import plotly.graph_objects as go
import streamlit as st

from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import models, ui
from econlab.data import gaps, longest_run

ui.header("ARDL and bounds test", "Autoregressive distributed lag models for time series, "
          "with the Pesaran-Shin-Smith (2001) bounds test for a long-run relationship.",
          image="card_ardl.png", eyebrow="Cointegration")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)

if not ds.time:
    st.info("ARDL needs a time column. Set one when you upload the file.")
    st.stop()

with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    with c1:
        unit = ui.pick_entity(ds, "ardl_unit")
    with c2:
        y = ui.pick_var("Dependent variable (y)", ds, "ardl_y")
    xs = ui.pick_vars("Explanatory variables (x)", ds, "ardl_x", exclude=[y])

    c1, c2, c3, c4 = st.columns(4)
    trend = c1.selectbox("Deterministic terms", list(models.TRENDS), format_func=models.TRENDS.get,
                         key="ardl_trend")
    default_case = {"n": 1, "c": 3, "ct": 5}[trend]
    allowed = {"n": [1], "c": [2, 3], "ct": [4, 5]}[trend]
    case = c2.selectbox("Bounds-test case", allowed, index=allowed.index(default_case),
                        format_func=models.BOUNDS_CASES.get, key=f"ardl_case_{trend}")
    ic = c3.selectbox("Lag selection", ["aic", "bic", "hqic"], format_func=str.upper, key="ardl_ic")
    auto = c4.toggle("Choose lags automatically", True, key="ardl_auto")

    fixed = None
    if auto:
        c1, c2 = st.columns(2)
        maxlag = c1.number_input("Max lags of y (p)", 1, 8, 2, key="ardl_p")
        maxorder = c2.number_input("Max lags of each x (q)", 0, 8, 2, key="ardl_q")
        st.caption("With annual data, 1 to 2 lags is usually enough; more lags eat degrees of freedom fast.")
    else:
        cols = st.columns(len(xs) + 1)
        p = cols[0].number_input(f"p (lags of y)", 1, 8, 1, key="ardl_fix_p")
        fixed = {"p": p}
        for col, x in zip(cols[1:], xs):
            fixed[x] = col.number_input(f"q: {ds.labels.get(x, x)[:24]}", 0, 8, 1, key=f"ardl_fix_{x}")
        maxlag = max(fixed.values())
        maxorder = maxlag
    go_btn = st.button("Estimate ARDL", type="primary", disabled=not xs)

if go_btn:
    ui.record_run("ardl")
    d = ds.series(unit)[[ds.time, y, *xs]]
    try:
        d = models.complete_rows(d, [ds.time, y, *xs])
    except ValueError:
        pass  # models.ardl raises the same message below
    note = ""
    if gaps(d[ds.time]):
        full = len(d)
        d = longest_run(d, ds.time)
        note = (f"The series has gaps, so only the longest unbroken stretch is used: "
                f"{d[ds.time].min()}–{d[ds.time].max()} ({len(d)} of {full} rows).")
    try:
        out = models.ardl(d, y, xs, int(maxlag), int(maxorder), ic, trend, case, fixed)
        st.session_state["ardl_out"] = (out, unit, note, list(d[ds.time]))
        ui.record_model("ardl", f"ARDL: {ds.label(y)}" + (f" ({unit})" if unit else ""),
                        cg.ardl_code(ds, unit, y, xs, maxlag, maxorder, ic, trend, case, fixed),
                        spec={"y": y, "xs": xs, "order": {k: int(v) for k, v in out.order.items()},
                              "trend": trend, "case": case, "time": ds.time},
                        data=d[[ds.time, y, *xs]], out=out)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("ardl_out", None)

saved = st.session_state.get("ardl_out")
if saved:
    out, unit, note, times = saved
    y = out.data.columns[0]
    lab = lambda n: ds.labels.get(n, n)
    if note:
        st.warning(note)
    st.subheader(f"{out.stats.loc['Model', 'Value']}: {lab(y)}" + (f" · {unit}" if unit else ""))
    st.caption(f"Sample {times[0]}–{times[-1]} · {out.stats.loc['Observations', 'Value']} observations "
               "used after lags")
    ui.interpretation(interp.ardl(out, y, ds.labels))
    ui.rq_answer("ardl", out, y, ds)

    # Bounds test
    b = out.bounds
    st.markdown("#### 1. Bounds test for cointegration")
    c1, c2, c3 = st.columns(3)
    c1.metric("F statistic", f"{b['F statistic']:.3f}")
    c2.metric("5% lower bound, I(0)", f"{b['5% bounds'][0]:.3f}")
    c3.metric("5% upper bound, I(1)", f"{b['5% bounds'][1]:.3f}")
    ui.verdict(b["verdict"])
    crit = b["crit"].copy()
    crit.index = [f"{100 - float(i):g}%" for i in crit.index]
    crit.index.name = "Significance"
    with st.expander(f"Critical values ({b['case']}) and p-values"):
        st.dataframe(ui.fmt_table(crit.rename(columns={"lower": "I(0) bound", "upper": "I(1) bound"}), 3),
                     width="stretch")
        st.write(f"p-value if all regressors are I(0): **{b['p lower (all I(0))']:.4f}** · "
                 f"if all are I(1): **{b['p upper (all I(1))']:.4f}**")
        st.caption("Critical values and p-values from the large-sample simulations in statsmodels "
                   "(PSS 2001 cases). For small samples, they are approximate.")

    st.markdown("#### 2. Long-run coefficients")
    ui.show_coefs(out.long_run, ds.labels)
    st.caption("Long-run effect of each x on y, θ = −β/φ from the error-correction form, "
               "with delta-method standard errors. Interpret only if the bounds test finds "
               "cointegration.")

    st.markdown("#### 3. Error-correction term")
    ui.show_coefs(out.ecm)
    ect = out.ecm.iloc[0]
    if ect["Coefficient"] < 0 and ect["p-value"] < 0.05:
        hl = None
        if -1 < ect["Coefficient"] < 0:
            hl = np.log(0.5) / np.log(1 + ect["Coefficient"])
        ui.verdict(f"The adjustment term is negative and significant: about "
                   f"{-100 * ect['Coefficient']:.0f}% of any gap from the long-run path closes each period"
                   + (f" (half-life ≈ {hl:.1f} periods)." if hl and hl > 0 else "."))
    else:
        st.caption("A valid error-correction term is negative (between −2 and 0) and significant.")

    st.markdown("#### 4. ARDL coefficients (short run)")
    ui.show_coefs(out.table, ds.labels)

    st.markdown("#### 5. Diagnostics")
    st.dataframe(ui.fmt_table(out.diagnostics), hide_index=True, width="stretch")
    try:
        cs = models.cusum(out.ardl)
        x = [times[int(r)] if int(r) < len(times) else r for r in cs["row"]]
        fig = go.Figure()
        fig.add_scatter(x=x, y=cs["CUSUM"], name="CUSUM", line=dict(color="#1f4e8c", width=2))
        fig.add_scatter(x=x, y=cs["upper"], name="5% bounds", line=dict(color="#c0392b", dash="dash"))
        fig.add_scatter(x=x, y=cs["lower"], showlegend=False, line=dict(color="#c0392b", dash="dash"))
        fig.update_layout(template=ui.TEMPLATE, height=340, title="CUSUM stability test",
                          margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")
        inside = ((cs["CUSUM"] <= cs["upper"]) & (cs["CUSUM"] >= cs["lower"])).all()
        st.caption("Coefficients look stable: the CUSUM stays inside the 5% bounds." if inside else
                   "The CUSUM leaves the 5% bounds: the coefficients may not be stable over the sample.")
    except Exception:
        pass

    with st.expander("Full statsmodels output"):
        st.code(out.ardl.summary().as_text(), language=None)
        st.code(out.uecm.summary().as_text(), language=None)

    bounds_table = crit.assign(F_statistic=b["F statistic"])
    ui.credibility("ardl", f"ARDL: {lab(y)}" + (f" ({unit})" if unit else ""), cred.ardl(out))
    ui.pin_button("ardl", out, [{"depvar": y, "part": "long"}])
    ui.downloads("ardl", {"Long run": out.long_run, "Short run": out.table,
                          "Bounds test": bounds_table},
                 out.ardl.summary().as_text() + "\n\n" + out.uecm.summary().as_text())

ui.footer()
