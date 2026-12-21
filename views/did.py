import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import ui

ui.header("Difference-in-differences", "The effect of a policy or shock: compare how treated "
          "units changed against how untreated units changed.", image="card_did.png",
          eyebrow="Causal inference")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("did", ds)

if not (ds.is_panel and ds.time and pd.api.types.is_numeric_dtype(ds.df[ds.time])):
    st.info("Difference-in-differences needs panel data: several units (such as countries) with a "
            "numeric time column (such as year).")
    st.stop()

with st.container(border=True):
    y = ui.pick_var("Outcome (y)", ds, "did_y")
    how = st.radio("How is treatment defined?",
                   ["Pick treated units and a start period", "Use a 0/1 treatment variable"],
                   horizontal=True, key="did_how")
    lo, hi = int(ds.df[ds.time].min()), int(ds.df[ds.time].max())
    treated, start, tcol = None, None, None
    if how.startswith("Pick"):
        c1, c2 = st.columns([2, 1])
        treated = c1.multiselect(f"Treated {ds.entity} (everyone else is the control group)",
                                 ds.entities(), key="did_units")
        start = c2.number_input("Treatment starts in", lo + 1, hi, min(hi, max(lo + 1, (lo + hi) // 2)),
                                key="did_start")
    else:
        tcol = st.selectbox("Treatment variable (1 from the period a unit is treated, else 0)",
                            ds.variables(), format_func=ds.label, key="did_tcol",
                            help="Create one on the Clean data page (Dummies). Units may start "
                                 "treatment in different periods.")
    controls = ui.pick_vars("Controls (optional)", ds, "did_controls", exclude=[y, tcol])
    c1, c2 = st.columns(2)
    method = c1.selectbox("Estimator", ["twfe", "classic"], format_func={
        "twfe": "Two-way fixed effects (unit + period effects)",
        "classic": "Classic 2×2 (treated, post, treated × post)"}.get, key="did_method")
    window = c2.slider("Event-study window (periods before / after)", 2, 10, 5, key="did_window")
    if method == "classic" and tcol:
        st.caption("The classic 2×2 needs every treated unit to start in the same period; with "
                   "staggered timing use two-way FE or the Staggered DiD page.")
    go_btn = st.button("Estimate", type="primary",
                       disabled=not ((treated and start) or tcol))

if go_btn:
    ui.record_run("did")
    try:
        st.session_state["did_out"] = (adv.did(ds.df, ds.entity, ds.time, y, controls, treated,
                                               start, tcol, method, window), y)
        ui.record_model("did", f"Difference-in-differences: {ds.label(y)}",
                        cg.did_code(ds, y, controls, treated, start, tcol, method, window),
                        spec={"y": y, "controls": controls, "method": method, "window": window,
                              "entity": ds.entity, "time": ds.time,
                              "treated": list(treated) if treated is not None else None,
                              "start": start, "tcol": tcol},
                        data=st.session_state["did_out"][0].data,
                        out=st.session_state["did_out"][0])
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("did_out", None)

saved = st.session_state.get("did_out")
if saved:
    out, y = saved
    lab = ds.labels.get(y, y)
    st.subheader(f"Effect on {lab}")
    e = out.estimate.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DiD effect (δ)", f"{e['Coefficient']:.4f}")
    c2.metric("Std. error", f"{e['Std. error']:.4f}")
    c3.metric("p-value", "< 0.0001" if e["p-value"] < 1e-4 else f"{e['p-value']:.4f}")
    c4.metric("Treated / control units", f"{int(out.stats.loc['Treated units', 'Value'])} / "
                                         f"{int(out.stats.loc['Control units', 'Value'])}")
    ui.interpretation(interp.did(out, y, ds.time, ds.labels, ds.entity or "unit"))
    ui.rq_answer("did", out, y, ds)
    st.caption("Standard errors are clustered by unit.")

    t = out.trends
    fig = go.Figure()
    fig.add_scatter(x=t[ds.time], y=t["Control"], name="Control group (mean)",
                    line=dict(color="#94A3B8", width=3))
    fig.add_scatter(x=t[ds.time], y=t["Treated"], name="Treated group (mean)",
                    line=dict(color=ui.TEAL_DARK, width=3))
    if out.data is not None:
        starts = out.data.loc[out.data["treated"] == 1, "first_treat"].dropna().unique()
        if len(starts) == 1:
            fig.add_vline(x=float(starts[0]) - 0.5, line_dash="dash", line_color=ui.CORAL,
                          annotation_text="treatment starts", annotation_font_color=ui.CORAL)
    fig.update_layout(height=380, title="Parallel trends check: average outcome by group",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")

    if out.event is not None:
        ev = out.event
        fig = go.Figure()
        fig.add_scatter(x=ev["k"], y=ev["high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=ev["k"], y=ev["low"], mode="lines", fill="tonexty", fillcolor="rgba(20,184,166,.18)",
                        line=dict(width=0), name="95% interval", hoverinfo="skip")
        fig.add_scatter(x=ev["k"], y=ev["coef"], mode="lines+markers", name="Effect",
                        line=dict(color=ui.TEAL_DARK, width=3), marker=dict(size=8))
        fig.add_hline(y=0, line_color="#CBD5E1")
        fig.add_vline(x=-0.5, line_dash="dash", line_color=ui.CORAL)
        fig.update_layout(height=380, title="Event study: effect by period relative to treatment "
                          "(period −1 = reference)", xaxis_title="Periods since treatment",
                          legend=dict(orientation="h", y=-0.25), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        p = ev.attrs.get("pretrend_p")
        if p is not None and pd.notna(p):
            ui.verdict(f"Pre-treatment coefficients are jointly {'<b>not</b> ' if p >= 0.05 else ''}"
                       f"different from zero (p = {p:.3f}): "
                       + ("consistent with parallel trends." if p >= 0.05 else
                          "<b>warning</b>, the groups were already diverging before treatment."))
            ui.explain_tests(pd.DataFrame([{"Test": "Joint pre-trend test", "Statistic": float("nan"),
                                            "p-value": p}]), "did")

    if out.means is not None:
        st.markdown("**2×2 table of means**")
        st.dataframe(ui.fmt_table(out.means), width="stretch")
    st.markdown("**Results**")
    ui.results("did", out, [{"depvar": y, "entity": ds.entity, "time": ds.time}], ds.labels)
    st.caption("With treatment starting at different times, two-way FE averages comparisons that "
               "can be biased if effects change over time; the event study helps you check.")
    tables = {"Estimate": out.estimate, "Coefficients": out.table, "Trends": out.trends.set_index(ds.time)}
    if out.event is not None:
        tables["Event study"] = out.event.set_index("k")
    if out.data is not None and ds.entity:
        d = out.data
        ctrl = [c for c in d.columns if c not in {ds.entity, ds.time, y, "treated", "post", "D", "first_treat"}]
        if "treated × post" in out.table.index:
            bd = d.assign(treated_x_post=d["treated"] * d["post"])
            ui.bootstrap_panel("did", bd, y, ["treated", "post", "treated_x_post", *ctrl], ds.entity,
                               labels={**ds.labels, "treated_x_post": "treated × post"},
                               coefs=["treated_x_post"],
                               ri=dict(entity=ds.entity, time=ds.time, y=y, treat="D", controls=ctrl))
        else:
            tdum = pd.get_dummies(d[ds.time], prefix="t", drop_first=True, dtype=float)
            ui.bootstrap_panel("did", pd.concat([d, tdum], axis=1), y, ["D", *ctrl, *tdum.columns],
                               ds.entity, fe=ds.entity, labels=ds.labels, coefs=["D"],
                               ri=dict(entity=ds.entity, time=ds.time, y=y, treat="D", controls=ctrl))
    ui.credibility("did", f"Difference-in-differences: {lab}", cred.did(out))
    ui.pin_button("did", out, [{"depvar": y, "entity": ds.entity, "time": ds.time}])
    ui.downloads("did", tables)

ui.footer()
