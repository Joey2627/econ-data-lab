import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import interpret as interp
from econlab import codegen as cg
from econlab import ui

ui.header("Quantile regression", "How the effect of x changes across the distribution of y: "
          "at the bottom, the middle and the top.", image="card_quantile.png", eyebrow="Regression")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)
ui.advisor_note("quantile", ds)

with st.container(border=True):
    y = ui.pick_var("Dependent variable (y)", ds, "qr_y")
    xs = ui.pick_vars("Explanatory variables (x)", ds, "qr_x", exclude=[y])
    qs = st.multiselect("Quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
                        default=[0.1, 0.25, 0.5, 0.75, 0.9], key="qr_qs")
    go_btn = st.button("Estimate", type="primary", disabled=not (xs and qs))

if go_btn:
    ui.record_run("quantile")
    try:
        st.session_state["qr_out"] = (adv.quantile_reg(ds.df, y, xs, tuple(sorted(qs))), y, xs)
        ui.record_model("quantile", f"Quantile regression: {ds.label(y)}",
                        cg.quantile_code(ds, y, xs, tuple(sorted(qs))),
                        spec={"y": y, "xs": xs, "qs": sorted(qs)},
                        data=ds.df[[y, *xs]].dropna(),
                        out=st.session_state["qr_out"][0])
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("qr_out", None)

saved = st.session_state.get("qr_out")
if saved:
    out, y, xs = saved
    st.subheader(ds.labels.get(y, y))
    st.caption(f"{out.nobs:,} observations · 95% intervals · the dashed line is OLS (the mean effect)")

    w = out.wide
    fig = make_subplots(rows=1, cols=len(xs), subplot_titles=[ds.labels.get(x, x)[:45] for x in xs])
    for i, x in enumerate(xs, 1):
        g = w[w["variable"] == x]
        fig.add_trace(go.Scatter(x=list(g["quantile"]) + list(g["quantile"])[::-1],
                                 y=list(g["high"]) + list(g["low"])[::-1], fill="toself", mode="lines",
                                 fillcolor="rgba(20,184,166,.18)", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=1, col=i)
        fig.add_trace(go.Scatter(x=g["quantile"], y=g["coef"], mode="lines+markers",
                                 line=dict(color=ui.TEAL_DARK, width=3), name="Quantile",
                                 showlegend=i == 1), row=1, col=i)
        fig.add_hline(y=out.ols.loc[x, "Coefficient"], line_dash="dash", line_color=ui.NAVY,
                      row=1, col=i)
        fig.add_hline(y=0, line_color="#CBD5E1", row=1, col=i)
    fig.update_xaxes(title_text="Quantile of y", tickformat=".2f")
    fig.update_layout(height=380, margin=dict(t=50), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    ui.interpretation(interp.quantile(out, y, xs, ds.labels))
    ui.rq_answer("quantile", out, y, ds)

    from econlab.publish import Column, _coefs, column_from
    qcols = [column_from("quantile", out, ds.labels, depvar=y, q=q) for q in out.tables]
    qcols.append(Column("OLS (mean)", ds.labels.get(y, y), _coefs(out.ols), {},
                        {"Observations": out.nobs}, "", "ols"))
    ui.standard_table(qcols, "quantile", labels=ds.labels)
    with st.expander("Detailed coefficients by quantile"):
        tabs = st.tabs([f"q = {q:g}" for q in out.tables] + ["OLS"])
        for tab, (q, t) in zip(tabs, out.tables.items()):
            with tab:
                ui.show_coefs(t, ds.labels)
                st.caption(f"Pseudo R² = {out.pseudo_r2[q]:.4f}")
        with tabs[-1]:
            ui.show_coefs(out.ols, ds.labels)
    ui.credibility("quantile", f"Quantile regression: {ds.label(y)}", cred.quantile(out))
    ui.pin_button("quantile", out, [{"depvar": y, "q": q} for q in out.tables])
    ui.downloads("quantile", {"Coefficients by quantile": w.set_index(["quantile", "variable"])})

ui.footer()
