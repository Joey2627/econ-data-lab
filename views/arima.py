import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import ui
from econlab.data import gaps, longest_run

ui.header("ARIMA forecasting", "Model one series on its own past and forecast it, with "
          "confidence bands.", image="card_arima.png", eyebrow="Time series")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("arima", ds)

if not ds.time:
    st.info("ARIMA needs a time column. Set one when you upload the file.")
    st.stop()

with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    with c1:
        unit = ui.pick_entity(ds, "ar_unit")
    with c2:
        y = ui.pick_var("Series to forecast", ds, "ar_y")
    auto = st.toggle("Choose the model automatically (unit-root test for d, lowest AIC for p and q)",
                     True, key="ar_auto")
    c1, c2, c3, c4 = st.columns(4)
    if auto:
        maxp = c1.number_input("Max p (AR)", 0, 5, 3)
        maxq = c2.number_input("Max q (MA)", 0, 5, 3)
        order = None
    else:
        p = c1.number_input("p (AR)", 0, 6, 1)
        d = c2.number_input("d (differences)", 0, 2, 1)
        q = c3.number_input("q (MA)", 0, 6, 0)
        order = (int(p), int(d), int(q))
        maxp = maxq = 0
    steps = c4.number_input("Forecast periods", 1, 30, 5)
    level = st.select_slider("Confidence level", [0.8, 0.9, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}")
    go_btn = st.button("Estimate and forecast", type="primary")

if go_btn:
    ui.record_run("arima")
    d0 = ds.series(unit)[[ds.time, y]].dropna()
    note = ""
    if gaps(d0[ds.time]):
        n0 = len(d0)
        d0 = longest_run(d0, ds.time)
        note = f"The series has gaps; using {d0[ds.time].min()}–{d0[ds.time].max()} ({len(d0)} of {n0})."
    try:
        out = adv.arima(d0.set_index(ds.time)[y], order, int(maxp), int(maxq), steps=int(steps),
                        alpha=1 - level)
        st.session_state["ar_out"] = (out, y, unit, note, level)
        ui.record_model("arima", f"ARIMA: {ds.label(y)}" + (f" ({unit})" if unit else ""),
                        cg.arima_code(ds, unit, y, order, maxp, maxq, steps, 1 - level),
                        spec={"y": y, "order": [int(v) for v in out.order],
                              "trend": "c" if out.order[1] == 0 else "t" if out.order[1] == 1 else "n",
                              "steps": int(steps), "level": float(level), "time": ds.time},
                        data=d0[[ds.time, y]], out=out)
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("ar_out", None)

saved = st.session_state.get("ar_out")
if saved:
    out, y, unit, note, level = saved
    if note:
        st.warning(note)
    st.subheader(f"{out.stats.loc['Model', 'Value']}: {ds.labels.get(y, y)}" + (f" · {unit}" if unit else ""))

    f, fc = out.fitted, out.forecast
    fig = go.Figure()
    fig.add_scatter(x=f["period"], y=f["actual"], name="Actual", line=dict(color=ui.NAVY, width=2.5))
    fig.add_scatter(x=f["period"], y=f["fitted"], name="Fitted", line=dict(color="#94A3B8", width=1.5, dash="dot"))
    fig.add_scatter(x=list(fc["period"]) + list(fc["period"])[::-1], y=list(fc["high"]) + list(fc["low"])[::-1],
                    fill="toself", mode="lines", fillcolor="rgba(20,184,166,.2)", line=dict(width=0),
                    name=f"{level:.0%} interval", hoverinfo="skip")
    fig.add_scatter(x=[f["period"].iloc[-1], *fc["period"]], y=[f["actual"].iloc[-1], *fc["forecast"]],
                    name="Forecast", line=dict(color=ui.TEAL_DARK, width=3), mode="lines+markers")
    fig.update_layout(height=430, legend=dict(orientation="h", y=-0.15), margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    ui.interpretation(interp.arima(out, y, ds.labels, level))
    ui.rq_answer("arima", out, y, ds)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Forecast**")
        st.dataframe(ui.fmt_table(fc, 3), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Coefficients**")
        ui.show_coefs(out.table)

    st.markdown("**Diagnostics**")
    st.dataframe(ui.fmt_table(out.diagnostics), hide_index=True, width="stretch")
    ui.explain_tests(out.diagnostics, "arima")

    a = out.acf.iloc[1:]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["ACF", "PACF"])
    for i, col in enumerate(["ACF", "PACF"], 1):
        fig.add_bar(x=a["lag"], y=a[col], marker_color=ui.TEAL, showlegend=False, row=1, col=i)
        for s in (1, -1):
            fig.add_hline(y=s * a["band"].iloc[0], line_dash="dash", line_color=ui.CORAL, row=1, col=i)
    fig.update_layout(height=300, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.caption("Autocorrelations of the (differenced) series; bars beyond the dashed lines are "
               "significant at 5%. A spike pattern in the ACF suggests MA terms, in the PACF AR terms.")

    if len(out.search):
        with st.expander("Models compared (lowest AIC first)"):
            st.dataframe(ui.fmt_table(out.search.head(15), 2), hide_index=True, width="stretch")
    with st.expander("Full statsmodels output"):
        st.code(out.result.summary().as_text(), language=None)
    ui.credibility("arima", f"{out.stats.loc['Model', 'Value']}: {ds.label(y)}",
                   cred.arima(out, out.fitted["actual"], len(out.forecast)))
    ui.pin_button("arima", out, [{"depvar": y}])
    ui.downloads("arima", {"Forecast": fc.set_index("period"), "Coefficients": out.table},
                 out.result.summary().as_text())

ui.footer()
