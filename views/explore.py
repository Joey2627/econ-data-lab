import plotly.express as px
import streamlit as st

from econlab import ui

ui.header("Explore", "See your data before you model it.",
          image="card_explore.png", eyebrow="Visualize")
ds = ui.require_dataset()
ui.dataset_badge(ds)

TEMPLATE = ui.TEMPLATE
tab_t, tab_s, tab_c = st.tabs(["Over time", "Scatter", "Correlations"])

with tab_t:
    if not ds.time:
        st.info("This dataset has no time column. Set one when you upload the file.")
    else:
        c1, c2 = st.columns([2, 3])
        var = c1.selectbox("Variable", ds.variables(), format_func=ds.label, key="ex_t_var")
        if ds.entity:
            ents = ds.entities()
            pick = c2.multiselect(f"{ds.entity.title()}", ents, default=ents[:6], key="ex_t_ent")
            d = ds.df[ds.df[ds.entity].isin(pick)]
        else:
            d = ds.df
        log = st.toggle("Log scale", key="ex_t_log")
        fig = px.line(d.dropna(subset=[var]), x=ds.time, y=var,
                      color=ds.entity if ds.entity else None, markers=len(d) < 80,
                      log_y=log, template=TEMPLATE,
                      labels={var: ds.labels.get(var, var), ds.time: ds.time.title()})
        fig.update_layout(height=460, legend_title_text="", margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")

with tab_s:
    c1, c2, c3 = st.columns(3)
    xv = c1.selectbox("X axis", ds.variables(), format_func=ds.label, key="ex_s_x")
    yv = c2.selectbox("Y axis", ds.variables(), index=min(1, len(ds.variables()) - 1),
                      format_func=ds.label, key="ex_s_y")
    d = ds.df
    if ds.time and ds.entity:
        periods = sorted(d[ds.time].dropna().unique())
        when = c3.selectbox("Period", ["All periods", *periods], key="ex_s_t")
        if when != "All periods":
            d = d[d[ds.time] == when]
    d = d.dropna(subset=list({xv, yv}))
    if len(d) < 2:
        st.info("Not enough data points for this pair.")
    else:
        fig = px.scatter(d, x=xv, y=yv, color=ds.entity if ds.entity and d[ds.entity].nunique() <= 20 else None,
                         hover_data=[c for c in (ds.entity, ds.time) if c],
                         trendline="ols", trendline_scope="overall", template=TEMPLATE,
                         labels={xv: ds.labels.get(xv, xv), yv: ds.labels.get(yv, yv)})
        fig.update_layout(height=480, legend_title_text="", margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{len(d):,} points. Line: OLS fit across all points. "
                   f"Correlation: {d[xv].corr(d[yv]):.3f}")

with tab_c:
    vars_ = st.multiselect("Variables", ds.variables(), default=ds.variables()[:8],
                           format_func=ds.label, key="ex_c_vars")
    if len(vars_) >= 2:
        corr = ds.df[vars_].corr()
        short = {c: (ds.labels.get(c, c)[:28] + "…") if len(ds.labels.get(c, c)) > 29
                 else ds.labels.get(c, c) for c in vars_}
        fig = px.imshow(corr.rename(index=short, columns=short), text_auto=".2f",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1, template=TEMPLATE)
        fig.update_layout(height=120 + 55 * len(vars_), margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
        st.caption("Pairwise Pearson correlations using all available observations.")

ui.footer()
