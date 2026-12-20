import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import ui
from econlab.data import gaps, longest_run

ui.header("VAR and Granger causality", "Several time series that drive each other: Granger "
          "causality, impulse responses, variance decomposition and Johansen cointegration.",
          image="card_var.png", eyebrow="Time series")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("var", ds)

if not ds.time:
    st.info("A VAR needs a time column. Set one when you upload the file.")
    st.stop()

with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    with c1:
        unit = ui.pick_entity(ds, "var_unit")
    with c2:
        cols = ui.pick_vars("Variables (2 to 6)", ds, "var_cols", max_selections=6)
    st.caption("A VAR in levels needs stationary series. If the unit-root tests say I(1), use "
               "differences or growth rates (Get data → Create variables), or test for "
               "cointegration in the Johansen tab first.")
    c1, c2, c3, c4 = st.columns(4)
    maxlags = c1.number_input("Max lags to consider", 1, 8, 2, key="var_ml")
    ic = c2.selectbox("Choose lags by", ["aic", "bic", "hqic", "fpe"], format_func=str.upper)
    fixed = c3.number_input("Or fix the lag (0 = automatic)", 0, 8, 0)
    steps = c4.number_input("Response horizon (periods)", 4, 30, 10)
    trend = st.selectbox("Deterministic terms", ["c", "ct", "n"],
                         format_func={"c": "Constant", "ct": "Constant and trend", "n": "None"}.get)
    b1, b2 = st.columns(2)
    run = b1.button("Estimate VAR", type="primary", disabled=len(cols) < 2, width="stretch")
    run_j = b2.button("Johansen cointegration test", disabled=len(cols) < 2, width="stretch")


def series():
    d = ds.series(unit)[[ds.time, *cols]].dropna()
    note = ""
    if gaps(d[ds.time]):
        n0 = len(d)
        d = longest_run(d, ds.time)
        note = (f"The data have gaps; using the longest unbroken stretch, "
                f"{d[ds.time].min()}–{d[ds.time].max()} ({len(d)} of {n0} rows).")
    return d, note


try:
    if run:
        ui.record_run("var")
        d, note = series()
        st.session_state["var_out"] = ("var", adv.var_model(d, cols, int(maxlags), ic, int(fixed) or None,
                                                            trend, int(steps)), note, unit)
        ui.record_model("var", "VAR" + (f" ({unit})" if unit else ""),
                        cg.var_code(ds, unit, cols, maxlags, ic, fixed, trend, steps),
                        spec={"cols": cols, "lag": int(st.session_state["var_out"][1].lag),
                              "trend": trend, "steps": int(steps), "time": ds.time,
                              "ic": ic if not fixed else None},
                        data=d[[ds.time, *cols]], out=st.session_state["var_out"][1])
    if run_j:
        d, note = series()
        det = {"n": -1, "c": 0, "ct": 1}[trend]
        table, rank = adv.johansen(d, cols, det, max(1, (int(fixed) or int(maxlags)) - 1))
        st.session_state["var_out"] = ("johansen", (table, rank, len(d)), note, unit)
except Exception as err:
    st.error(str(err))
    st.session_state.pop("var_out", None)

saved = st.session_state.get("var_out")
lab = lambda c: ds.labels.get(c, c)
if saved and saved[0] == "var":
    _, out, note, unit = saved
    if note:
        st.warning(note)
    cols_ = list(out.data.columns)
    st.subheader(f"VAR({out.lag})" + (f" · {unit}" if unit else ""))
    c1, c2, c3 = st.columns(3)
    c1.metric("Lag order", out.lag)
    c2.metric("Observations", int(out.result.nobs))
    c3.metric("Stable?", "Yes" if out.stable else "No")
    if not out.stable:
        st.warning("The VAR is not stable (a root lies on or outside the unit circle), so impulse "
                   "responses will not die out. Use differenced or stationary variables.")
    ui.interpretation(interp.var(out, ds.labels))
    ui.rq_answer("var", out, None, ds)

    st.markdown("#### 1. Granger causality")
    g = out.granger.copy()
    g["Cause (x)"] = g["Cause (x)"].map(lab)
    g["Effect (y)"] = g["Effect (y)"].map(lab)
    st.dataframe(ui.fmt_table(g), hide_index=True, width="stretch")
    st.caption("H0: past values of x do not help predict y. 'Granger causes' means 'helps "
               "forecast', not necessarily a causal effect.")
    if len(out.block):
        with st.expander("Block exogeneity: do all the other variables together help predict each one?"):
            b = out.block.assign(Equation=out.block["Equation"].map(lab))
            st.dataframe(ui.fmt_table(b), hide_index=True, width="stretch")
            st.caption("Wald test that every lag of every other variable is zero in that "
                       "equation. Not rejecting means the variable is (block) exogenous: it "
                       "evolves on its own.")

    st.markdown("#### Estimated equations")
    import pandas as pd
    r = out.result
    det = pd.concat({lab(c): pd.DataFrame({"Coefficient": r.params[c], "Std. error": r.stderr[c],
                                           "t": r.tvalues[c], "p-value": r.pvalues[c]})
                     for c in cols_})
    det.index = [f"{e}: {t}" for e, t in det.index]
    ui.results("var", out, [{"equation": c} for c in cols_], ds.labels, detailed=det, key="var_eq")
    st.caption("One column per equation; each row is a lag of a variable. Individual VAR "
               "coefficients are hard to read: impulse responses below summarize them.")

    st.markdown("#### 2. Impulse responses (orthogonalized, 95% bands)")
    ir = out.irf
    n = len(cols_)
    short = {c: lab(c)[:28] for c in cols_}
    fig = make_subplots(rows=n, cols=n, shared_xaxes=True, vertical_spacing=0.06, horizontal_spacing=0.05,
                        subplot_titles=[f"{short[i]} → {short[r]}" for r in cols_ for i in cols_])
    for a, resp in enumerate(cols_, 1):
        for b, imp in enumerate(cols_, 1):
            s = ir[(ir["response"] == resp) & (ir["impulse"] == imp)]
            fig.add_trace(go.Scatter(x=list(s["step"]) + list(s["step"])[::-1],
                                     y=list(s["high"]) + list(s["low"])[::-1], fill="toself", mode="lines",
                                     fillcolor="rgba(20,184,166,.18)", line=dict(width=0),
                                     hoverinfo="skip", showlegend=False), row=a, col=b)
            fig.add_trace(go.Scatter(x=s["step"], y=s["value"], line=dict(color=ui.TEAL_DARK, width=2.5),
                                     showlegend=False), row=a, col=b)
            fig.add_hline(y=0, line_color="#CBD5E1", row=a, col=b)
    fig.update_annotations(font_size=11)
    fig.update_layout(height=230 * n + 40, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.caption("Each panel: the response of the row variable to a one-standard-deviation shock in "
               "the column variable. Ordering (Cholesky) follows the order you picked the variables.")

    st.markdown("#### 3. Forecast-error variance decomposition")
    fe = out.fevd.assign(variable=lambda t: t["variable"].map(short), shock=lambda t: t["shock"].map(short))
    fig = px.area(fe, x="step", y="share", color="shock", facet_col="variable",
                  labels={"share": "Share of forecast variance", "step": "Horizon", "shock": "Shock from"})
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=340, margin=dict(t=40), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

    if len(out.forecast):
        st.markdown("#### 4. Forecasts (95% intervals)")
        fc = out.forecast
        t_last = ds.series(unit).dropna(subset=cols_)[ds.time].max()
        step_x = (lambda h: t_last + h) if isinstance(t_last, (int, np.integer)) else (lambda h: h)
        figf = make_subplots(rows=1, cols=n, subplot_titles=[short[c] for c in cols_])
        hist = out.data.tail(20).reset_index(drop=True)
        hx = [step_x(h) for h in range(-len(hist) + 1, 1)]
        for j, c in enumerate(cols_, 1):
            f = fc[fc["variable"] == c]
            xs_ = [step_x(h) for h in f["step"]]
            figf.add_trace(go.Scatter(x=hx, y=hist[c], line=dict(color="#475569"), showlegend=False),
                           row=1, col=j)
            figf.add_trace(go.Scatter(x=xs_ + xs_[::-1], y=list(f["high"]) + list(f["low"])[::-1],
                                      fill="toself", fillcolor="rgba(20,184,166,.18)",
                                      line=dict(width=0), hoverinfo="skip", showlegend=False),
                           row=1, col=j)
            figf.add_trace(go.Scatter(x=xs_, y=f["mean"], line=dict(color=ui.TEAL_DARK, width=2.5),
                                      showlegend=False), row=1, col=j)
        figf.update_annotations(font_size=11)
        figf.update_layout(template=ui.TEMPLATE, height=320, margin=dict(t=40))
        st.plotly_chart(figf, width="stretch")
        st.caption("Grey: recent data. Teal: forecast with its 95% interval, which widens with "
                   "the horizon.")

    st.markdown("#### 5. Lag selection, stability and diagnostics")
    c1, c2 = st.columns(2)
    sel = out.selection.copy()
    for col in sel.columns:
        best = sel[col].idxmin()
        sel[col] = sel[col].map(lambda v: f"{v:.3f}")
        sel.loc[best, col] += " *"
    c1.dataframe(sel, width="stretch")
    c1.caption("\\* = lag order each criterion prefers.")
    c2.dataframe(ui.fmt_table(out.diagnostics), hide_index=True, width="stretch")
    ui.explain_tests(pd.concat([pd.DataFrame([{"Test": "Granger causality",
                                               "Statistic": float("nan"), "p-value": float("nan")}]),
                                out.diagnostics]), "var")
    if len(out.roots):
        with st.expander("Stability: roots of the companion matrix"):
            st.dataframe(ui.fmt_table(out.roots, 4), hide_index=True, width="stretch")
            th = np.linspace(0, 2 * np.pi, 200)
            figr = go.Figure()
            figr.add_scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#CBD5E1"),
                             showlegend=False)
            figr.add_scatter(x=out.roots["Real"], y=out.roots["Imaginary"], mode="markers",
                             marker=dict(size=10, color=[ui.TEAL if m < 1 else ui.CORAL
                                                         for m in out.roots["Modulus"]]),
                             showlegend=False)
            figr.update_layout(template=ui.TEMPLATE, height=360, width=380,
                               xaxis=dict(scaleanchor="y", range=[-1.3, 1.3]),
                               yaxis=dict(range=[-1.3, 1.3]), margin=dict(t=20))
            st.plotly_chart(figr)
            st.caption("The VAR is stable when every root lies inside the unit circle. Roots "
                       "close to 1 mean shocks die out slowly (near unit roots).")
    with st.expander("Full statsmodels output"):
        st.code(str(out.result.summary()), language=None)
    ui.credibility("var", f"VAR({out.lag})" + (f" ({unit})" if unit else ""), cred.var(out))
    ui.downloads("var", {"Granger": out.granger.set_index("Cause (x)"),
                         "Impulse responses": out.irf.set_index("response"),
                         "Variance decomposition": out.fevd.set_index("variable")},
                 str(out.result.summary()))

elif saved and saved[0] == "johansen":
    _, (table, rank, n), note, unit = saved
    if note:
        st.warning(note)
    st.subheader("Johansen cointegration test" + (f" · {unit}" if unit else ""))
    c1, c2 = st.columns(2)
    c1.metric("Cointegrating relationships (trace test, 5%)", rank)
    c2.metric("Observations", n)
    ui.interpretation(interp.johansen(rank, len(table)), key="johansen")
    st.dataframe(ui.fmt_table(table, 3), hide_index=True, width="stretch")
    st.caption("Test each row from the top: the first row that is not rejected gives the rank. "
               "Use it on variables in levels that are I(1).")
    ui.downloads("johansen", {"Johansen": table.set_index("H0: rank ≤")})

ui.footer()
