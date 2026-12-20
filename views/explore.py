import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from econlab import describe as dsc
from econlab import ui
from econlab.data import to_csv_bytes

ui.header("Explore", "Describe your data before you model it: summary statistics, distributions, "
          "trends and correlations.", image="card_explore.png", eyebrow="Visualize")
ds = ui.require_dataset()
ui.dataset_badge(ds)

TEMPLATE = ui.TEMPLATE
VARS = ds.variables()
if not VARS:
    st.info("There are no numeric variables to explore yet.")
    st.stop()
lab = lambda c: ds.labels.get(c, c)
short = lambda c, n=28: (lab(c)[:n - 1] + "…") if len(lab(c)) > n else lab(c)
groupable = [c for c in ds.df.columns if c not in VARS and c != ds.time
             and ds.df[c].nunique() <= 60] + ([ds.time] if ds.time else [])

tab_s, tab_d, tab_t, tab_x, tab_c = st.tabs([
    ":material/table_chart: Summary statistics", ":material/bar_chart: Distributions",
    ":material/timeline: Over time", ":material/scatter_plot: Scatter",
    ":material/grid_view: Correlations"])

# --- Summary statistics ----------------------------------------------------------------
with tab_s:
    cols = st.multiselect("Variables", VARS, default=VARS[:10], format_func=ds.label, key="ex_s_vars")
    c1, c2 = st.columns([3, 1])
    which = c1.multiselect("Statistics", list(dsc.STATS), default=dsc.DEFAULT_STATS,
                           format_func=lambda k: dsc.STATS[k], key="ex_s_stats")
    common = c2.toggle("Same sample for all", key="ex_s_common",
                       help="Use only rows where every chosen variable is present: the sample a "
                            "regression on these variables would use.")
    if cols:
        d = ds.df.dropna(subset=cols) if common else ds.df
        table = dsc.summary(d, cols, ds.labels, which or dsc.DEFAULT_STATS)
        st.dataframe(ui.fmt_table(table, 3), width="stretch")
        st.caption(f"{'Common sample: ' + format(len(d), ',') + ' rows. ' if common else ''}"
                   "For a normal distribution, skewness and excess kurtosis are 0; a small "
                   "Jarque-Bera p-value means the variable is clearly not normal.")
        e1, e2 = st.columns(2)
        e1.download_button("⬇ CSV", to_csv_bytes(table.reset_index()), "summary_statistics.csv",
                           "text/csv", width="stretch")
        e2.download_button("⬇ LaTeX", dsc.to_latex(table).encode("utf-8"), "summary_statistics.tex",
                           "text/plain", width="stretch")

        if ds.is_panel:
            st.markdown("##### Panel variation: overall, between and within units")
            st.caption("Fixed-effects models use only the within variation. A variable that "
                       "barely changes within units (small within SD) is poorly identified "
                       "with unit fixed effects.")
            dec = dsc.panel_decomposition(ds.df, ds.entity, cols, ds.labels)
            st.dataframe(ui.fmt_table(dec, 3), hide_index=True, width="stretch")
            shares = {c: dsc.within_share(ds.df, ds.entity, c) for c in cols}
            low = [lab(c) for c, s in shares.items() if pd.notna(s) and s < 0.1]
            if low:
                ui.verdict("Less than 10% of the variance is within units for: " + "; ".join(low)
                           + ". Their effects are hard to estimate with unit fixed effects.")

        if groupable:
            st.markdown("##### By group")
            g1, g2 = st.columns([2, 1])
            grp = g1.selectbox("Group by", groupable, key="ex_s_grp")
            stat = g2.selectbox("Statistic", ["mean", "median", "sd", "count", "min", "max"],
                                key="ex_s_gstat")
            bg = dsc.by_group(ds.df, cols, grp, ds.labels, stat)
            st.dataframe(ui.fmt_table(bg, 3), width="stretch", height=min(420, 60 + 35 * len(bg)))

# --- Distributions ----------------------------------------------------------------------
with tab_d:
    c1, c2, c3 = st.columns([2, 1, 1])
    var = c1.selectbox("Variable", VARS, format_func=ds.label, key="ex_d_var")
    kind = c2.selectbox("Chart", ["Histogram", "Box plot", "Violin", "Density (KDE)", "Q-Q plot"],
                        key="ex_d_kind")
    by = c3.selectbox("Split by", ["(none)", *groupable], key="ex_d_by")
    d = ds.df.dropna(subset=[var])
    color = None if by == "(none)" else by
    if color and d[color].nunique() > 20:
        top = d[color].value_counts().head(20).index
        d = d[d[color].isin(top)]
        st.caption("Showing the 20 largest groups.")
    if d.empty:
        st.info("No values for this variable.")
    else:
        if kind == "Histogram":
            bins = st.slider("Bins", 5, 100, 30, key="ex_d_bins")
            fig = px.histogram(d, x=var, color=color, nbins=bins, marginal="box", barmode="overlay",
                               opacity=0.75, template=TEMPLATE, labels={var: lab(var)})
        elif kind == "Box plot":
            fig = px.box(d, x=color, y=var, points="outliers", template=TEMPLATE,
                         hover_data=[c for c in (ds.entity, ds.time) if c], labels={var: lab(var)})
        elif kind == "Violin":
            fig = px.violin(d, x=color, y=var, box=True, points="outliers", template=TEMPLATE,
                            labels={var: lab(var)})
        elif kind == "Density (KDE)":
            from scipy import stats as sps
            fig = go.Figure()
            groups = [(None, d)] if not color else list(d.groupby(color))
            for name, g in groups:
                x = g[var].astype(float)
                if len(x) < 5 or x.std() == 0:
                    continue
                grid = np.linspace(x.min(), x.max(), 200)
                fig.add_scatter(x=grid, y=sps.gaussian_kde(x)(grid), mode="lines", fill="tozeroy",
                                name=str(name) if name is not None else lab(var), opacity=0.6)
            fig.update_layout(template=TEMPLATE, xaxis_title=lab(var), yaxis_title="Density")
        else:
            from scipy import stats as sps
            x = np.sort(d[var].astype(float).values)
            theo = sps.norm.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
            z = (x - x.mean()) / x.std() if x.std() else x
            fig = go.Figure()
            fig.add_scatter(x=theo, y=z, mode="markers", marker=dict(color=ui.TEAL, size=6),
                            name="Data")
            lim = [float(theo.min()), float(theo.max())]
            fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=ui.CORAL, dash="dash"),
                            name="Normal")
            fig.update_layout(template=TEMPLATE, xaxis_title="Normal quantiles",
                              yaxis_title=f"Standardized {lab(var)}")
            st.caption("Points on the dashed line mean the variable is roughly normal; curves away "
                       "from it at the ends mean heavy tails or skew.")
        fig.update_layout(height=460, margin=dict(t=30), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
        s = dsc.summary(d, [var], ds.labels, ["N", "Mean", "SD", "Median", "Skewness", "Kurtosis"])
        st.dataframe(ui.fmt_table(s, 3), width="stretch")
        sk = s["Skewness"].iloc[0]
        if pd.notna(sk) and abs(sk) > 1 and (d[var] > 0).all():
            st.caption("Strongly skewed and always positive: a log transformation (Get data → "
                       "Create variables) often makes it better behaved in a regression.")

# --- Over time -------------------------------------------------------------------------
with tab_t:
    if not ds.time:
        st.info("This dataset has no time column. Set one when you upload the file.")
    else:
        c1, c2 = st.columns([2, 3])
        var = c1.selectbox("Variable", VARS, format_func=ds.label, key="ex_t_var")
        if ds.entity:
            ents = ds.entities()
            pick = c2.multiselect(f"{ds.entity.title()}", ents, default=ents[:6], key="ex_t_ent")
            d = ds.df[ds.df[ds.entity].isin(pick)]
        else:
            d = ds.df
        o1, o2, o3 = st.columns(3)
        log = o1.toggle("Log scale", key="ex_t_log")
        index = o2.toggle("Index (first period = 100)", key="ex_t_index",
                          help="Compare growth paths of series on different scales.")
        band = o3.toggle("Average with range", key="ex_t_band", disabled=not ds.entity,
                         help="The mean across all units, with the 10th–90th percentile band.")
        d = d.dropna(subset=[var]).sort_values(ds.time).copy()
        if index and len(d):
            first = d.groupby(ds.entity)[var].transform("first") if ds.entity else d[var].iloc[0]
            d[var] = 100 * d[var] / first
        if band and ds.entity:
            agg = ds.df.groupby(ds.time)[var].agg(
                mean="mean", lo=lambda x: x.quantile(.1), hi=lambda x: x.quantile(.9)
            ).dropna().reset_index()
            fig = go.Figure()
            fig.add_scatter(x=list(agg[ds.time]) + list(agg[ds.time])[::-1],
                            y=list(agg["hi"]) + list(agg["lo"])[::-1], fill="toself",
                            fillcolor="rgba(20,184,166,.18)", line=dict(width=0),
                            name="10th–90th percentile", hoverinfo="skip")
            fig.add_scatter(x=agg[ds.time], y=agg["mean"], name="Average",
                            line=dict(color=ui.TEAL_DARK, width=3))
            fig.update_layout(template=TEMPLATE, yaxis_title=lab(var))
            if log:
                fig.update_yaxes(type="log")
        else:
            fig = px.line(d, x=ds.time, y=var, color=ds.entity if ds.entity else None,
                          markers=len(d) < 80, log_y=log, template=TEMPLATE,
                          labels={var: lab(var) + (" (index)" if index else ""),
                                  ds.time: ds.time.title()})
        fig.update_layout(height=460, legend_title_text="", margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")

# --- Scatter -----------------------------------------------------------------------------
with tab_x:
    c1, c2, c3 = st.columns(3)
    xv = c1.selectbox("X axis", VARS, format_func=ds.label, key="ex_s_x")
    yv = c2.selectbox("Y axis", VARS, index=min(1, len(VARS) - 1), format_func=ds.label, key="ex_s_y")
    d = ds.df
    if ds.time and ds.entity:
        periods = sorted(d[ds.time].dropna().unique())
        when = c3.selectbox("Period", ["All periods", "Unit averages", *periods], key="ex_s_t")
        if when == "Unit averages":
            d = d.groupby(ds.entity, as_index=False)[list({xv, yv})].mean()
        elif when != "All periods":
            d = d[d[ds.time] == when]
    o1, o2, o3 = st.columns(3)
    logx = o1.toggle("Log x", key="ex_s_logx")
    logy = o2.toggle("Log y", key="ex_s_logy")
    fit = o3.selectbox("Fit line", ["Linear (OLS)", "Smooth (LOWESS)", "None"], key="ex_s_fit")
    d = d.dropna(subset=list({xv, yv}))
    if len(d) < 2:
        st.info("Not enough data points for this pair.")
    else:
        trend = {"Linear (OLS)": "ols", "Smooth (LOWESS)": "lowess", "None": None}[fit]
        colour = ds.entity if ds.entity and ds.entity in d and d[ds.entity].nunique() <= 20 else None
        fig = px.scatter(d, x=xv, y=yv, color=colour,
                         hover_data=[c for c in (ds.entity, ds.time) if c and c in d],
                         trendline=trend, trendline_scope="overall", log_x=logx, log_y=logy,
                         template=TEMPLATE, labels={xv: lab(xv), yv: lab(yv)})
        fig.update_layout(height=480, legend_title_text="", margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
        if xv != yv and len(d) >= 3:
            r, p, _ = dsc.correlation(d, [xv, yv])
            rs, _, _ = dsc.correlation(d, [xv, yv], "spearman")
            st.caption(f"{len(d):,} points. Pearson r = {r.iloc[0, 1]:.3f} (p = {p.iloc[0, 1]:.4f}); "
                       f"Spearman ρ = {rs.iloc[0, 1]:.3f}. Correlation is not causation: use the "
                       "regression pages to control for other factors.")

    with st.expander("Scatter-plot matrix (several variables at once)"):
        mv = st.multiselect("Variables (2 to 6)", VARS, default=VARS[:min(4, len(VARS))],
                            format_func=ds.label, max_selections=6, key="ex_spm")
        if len(mv) >= 2:
            dd = ds.df.dropna(subset=mv)
            fig = px.scatter_matrix(dd, dimensions=mv, labels={c: short(c, 18) for c in mv},
                                    template=TEMPLATE, opacity=0.6)
            fig.update_traces(diagonal_visible=False, marker=dict(size=4, color=ui.TEAL))
            fig.update_layout(height=170 * len(mv) + 60, margin=dict(t=20))
            st.plotly_chart(fig, width="stretch")

# --- Correlations ------------------------------------------------------------------------
with tab_c:
    vars_ = st.multiselect("Variables", VARS, default=VARS[:8], format_func=ds.label, key="ex_c_vars")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Method", list(dsc.METHODS), format_func=dsc.METHODS.get, key="ex_c_m")
    listwise = c2.toggle("Same rows for every pair", key="ex_c_lw",
                         help="Listwise: only rows where all variables are present (like a "
                              "regression). Otherwise each pair uses every row it can.")
    within = c3.toggle("Within units (demeaned)", key="ex_c_within", disabled=not ds.is_panel,
                       help="Correlate changes within each unit over time, removing permanent "
                            "differences between units: the variation fixed effects use.")
    if len(vars_) >= 2:
        d = ds.df
        if within and ds.is_panel:
            d = d[vars_].sub(d.groupby(ds.entity)[vars_].transform("mean"))
        r, p, n = dsc.correlation(d, vars_, method, listwise)
        names = [short(c) for c in vars_]
        txt = r.map(lambda v: "" if pd.isna(v) else f"{v:.2f}") + p.map(dsc._stars)
        fig = go.Figure(go.Heatmap(
            z=r.values, x=names, y=names, text=txt.values, texttemplate="%{text}",
            zmin=-1, zmax=1, colorscale="RdBu_r",
            hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>"))
        fig.update_layout(template=TEMPLATE, height=140 + 55 * len(vars_), margin=dict(t=30),
                          yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
        off = n.values[np.triu_indices(len(vars_), 1)]
        st.caption(f"{dsc.METHODS[method]} correlations"
                   + (" of within-unit deviations" if within and ds.is_panel else "")
                   + ". \\*\\*\\* p<0.01, \\*\\* p<0.05, \\* p<0.1. "
                   + ("Every pair uses the same rows." if listwise else
                      f"Pairs use between {int(off.min()):,} and {int(off.max()):,} rows."))
        for w in dsc.strong_pairs(r, p, ds.labels):
            st.warning(w)
        with st.expander("Journal-style table (lower triangle, with stars)"):
            jt = dsc.correlation_table(r, p, ds.labels)
            st.dataframe(jt, width="stretch")
            e1, e2, e3 = st.columns(3)
            e1.download_button("⬇ Table (CSV)", to_csv_bytes(jt.reset_index()), "correlations.csv",
                               "text/csv", width="stretch")
            e2.download_button("⬇ Table (LaTeX)", dsc.to_latex(jt, "Correlation matrix").encode("utf-8"),
                               "correlations.tex", "text/plain", width="stretch")
            e3.download_button("⬇ r, p and N (CSV)",
                               to_csv_bytes(pd.concat({"r": r, "p": p, "N": n}).reset_index()),
                               "correlations_full.csv", "text/csv", width="stretch")

ui.footer()
