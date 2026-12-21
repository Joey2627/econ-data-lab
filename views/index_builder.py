import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from econlab import cleaning
from econlab import codegen as cg
from econlab import compindex as ci
from econlab import ui
from econlab.statar import safe_names

ui.header("Composite index builder", "Combine several indicators into one index, such as a "
          "financial development, governance or remittance-exposure index, following the "
          "OECD/JRC Handbook: check, normalize, weight, aggregate, and test robustness.",
          image="card_explore.png", eyebrow="Data")
ds = ui.require_dataset()
ui.dataset_badge(ds)
ui.research_banner(ds)

with st.container(border=True):
    cols = ui.pick_vars("Indicators to combine (at least 2; PCA and factor weights need 3 or more)",
                        ds, "ix_cols")
    invert = st.multiselect("Higher is worse: flip these so that higher always means more of the "
                            "concept (e.g. inflation, cost of remitting, corruption)", cols,
                            format_func=ds.label, key="ix_inv")
    groups = None
    if st.toggle("Build sub-indices first (pillars such as access, depth, efficiency)",
                 key="ix_groups_on", disabled=len(cols) < 2):
        ng = st.number_input("Number of sub-indices", 2, 5, 2, key="ix_ng")
        groups, gcols = {}, st.columns(int(ng))
        for i, c in enumerate(gcols):
            nm = c.text_input("Name", f"Pillar {i + 1}", key=f"ix_gn{i}")
            members = c.multiselect("Indicators", cols, format_func=ds.label, key=f"ix_gm{i}")
            if nm and members:
                groups[nm] = members
        placed = [c for g in groups.values() for c in g]
        if sorted(placed) != sorted(cols):
            st.caption("Put every indicator in exactly one sub-index.")
    c1, c2, c3 = st.columns(3)
    norm = c1.selectbox("Normalization", list(ci.NORMALIZE), format_func=ci.NORMALIZE.get,
                        key="ix_norm")
    weighting = c2.selectbox("Weights", list(ci.WEIGHTS), format_func=ci.WEIGHTS.get, index=1,
                             key="ix_w",
                             help="PCA and factor weights come from the indicators' correlations: "
                                  "indicators that share more with the others get more weight. "
                                  "Equal weights are the most transparent and often preferred by "
                                  "referees; compare both in the robustness check.")
    agg = c3.selectbox("Aggregation", list(ci.AGGREGATE), format_func=ci.AGGREGATE.get,
                       key="ix_agg",
                       help="The arithmetic mean lets a high score on one indicator make up for "
                            "a low score on another; the geometric mean limits that.")
    custom = None
    if weighting == "custom" and cols:
        ed = st.data_editor(pd.DataFrame({"Indicator": [ds.label(c) for c in cols],
                                          "Weight": [1.0] * len(cols)}),
                            disabled=["Indicator"], hide_index=True, key="ix_custom")
        custom = dict(zip(cols, ed["Weight"].astype(float)))
    c1, c2 = st.columns(2)
    by_period = c1.toggle("Normalize within each period", False, key="ix_byp",
                          disabled=not (ds.time and ds.is_panel),
                          help="Off (recommended): one scale for all years, so the index can be "
                               "compared over time. On: each year is scaled separately, so only "
                               "comparisons between units in the same year are meaningful.")
    rescale = c2.toggle("Report the index on 0-100", True, key="ix_rescale")
    go_btn = st.button("Build index", type="primary", disabled=len(cols) < 2,
                       icon=":material/workspaces:")

args = dict(invert=list(invert), norm=norm, weighting=weighting, aggregate=agg, custom=custom,
            groups=groups or None, by_period=by_period, rescale=rescale)
if go_btn:
    try:
        with st.spinner("Building the index..."):
            out = ci.build_index(ds.df, cols, time=ds.time, **args)
        st.session_state["ix_out"] = (out, list(cols), args)
        st.session_state.pop("ix_sens", None)
    except Exception as err:
        st.session_state.pop("ix_out", None)
        st.error(str(err))

saved = st.session_state.get("ix_out")
if not saved:
    st.info("Pick the indicators and settings, then **Build index**. You will see whether the "
            "indicators belong together, the weights, the index itself, and how robust the "
            "ranking is to the choices you made.")
    ui.footer()
    st.stop()

out, cols, args = saved
lab = lambda c: ds.labels.get(c, c)
d = ds.df.loc[out.index.index]
unit = d[ds.entity].astype(str) if ds.entity else pd.Series(d.index.astype(str), index=d.index)
ix = out.index

a = out.adequacy["Statistic"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cronbach's alpha", f"{a.iloc[0]:.2f}")
m2.metric("KMO", f"{a.iloc[1]:.2f}", ci.kmo_word(a.iloc[1]), delta_color="off")
m3.metric("First component explains", f"{out.pca.eigen['Proportion'].iloc[0]:.0%}"
          if out.pca is not None else "–")
m4.metric("Rows used", f"{out.nobs:,}", f"{out.dropped:,} dropped (missing)" if out.dropped else None,
          delta_color="off")
good = a.iloc[0] >= 0.7 and a.iloc[1] >= 0.6 and out.adequacy["p-value"].iloc[2] < 0.05
weak = a.iloc[0] < 0.6 or a.iloc[1] < 0.5
ui.verdict("The indicators hang together well: one index is a reasonable summary." if good else
           "<b>Caution:</b> the indicators share little common variation, so one index may mix "
           "different concepts. Check the directions, drop the weakest indicators, or use "
           "sub-indices." if weak else
           "The indicators are related, but not strongly: report the checks and the robustness "
           "analysis with the index.")
for n in out.notes:
    st.caption(n)

tabs = st.tabs(["Checks", "Weights", "PCA", "Index", "Robustness", "Save, code and text"])

with tabs[0]:
    st.markdown("**Do these indicators measure one thing?**")
    st.dataframe(ui.fmt_table(out.adequacy), width="stretch")
    ui.explain_tests(out.adequacy.reset_index(), "index")
    _, per = ci.kmo(ci._orient_data(d[cols], args["invert"]))
    items = out.items.assign(**{"KMO": per}).rename(index=lab)
    st.markdown("**Each indicator**")
    st.dataframe(ui.fmt_table(items), width="stretch")
    low = [lab(c) for c in cols if out.items.loc[c, "Item-rest correlation"] < 0]
    if low:
        st.warning("These indicators move against the others: " + ", ".join(low)
                   + ". If higher values are worse, flip them above.")
    st.caption("Item-rest correlation: how an indicator moves with the sum of the others. Alpha if "
               "dropped: alpha without it; a higher value means the indicator may measure "
               "something else. Same as Stata's `alpha, std item` and `estat kmo`.")
    C = out.corr.rename(index=lab, columns=lab)
    short = {c: (c[:28] + "…" if len(c) > 29 else c) for c in C.columns}
    fig = go.Figure(go.Heatmap(z=C.values, x=[short[c] for c in C.columns],
                               y=[short[c] for c in C.index], zmin=-1, zmax=1,
                               colorscale="RdBu_r", text=np.round(C.values, 2),
                               texttemplate="%{text}", hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(height=120 + 40 * len(cols), title="Correlations (after flipping)",
                      margin=dict(t=50, l=10, r=10, b=10))
    st.plotly_chart(fig, width="stretch")

with tabs[1]:
    w = out.weights.rename(index=lab)
    fig = px.bar(w.reset_index(), x="Weight", y="Variable", orientation="h",
                 color="Group" if "Group" in w else None,
                 color_discrete_sequence=[ui.TEAL, ui.CORAL, ui.GOLD, ui.SKY, ui.VIOLET])
    fig.update_layout(height=120 + 36 * len(w), yaxis=dict(autorange="reversed", title=""),
                      xaxis_tickformat=".0%", margin=dict(t=20, l=10, r=10, b=10),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(ui.fmt_table(w), width="stretch")
    st.caption({
        "equal": "Every indicator counts the same.",
        "pca1": "Weights are the first principal component's coefficients, scaled to sum to one: "
                "indicators that move most with the others weigh more.",
        "pca": "Components with eigenvalue above 1 are kept and varimax-rotated; each indicator is "
               "weighted by its squared loading on its main component, and components by their "
               "share of explained variance (Nicoletti, Scarpetta and Boylaud 2000).",
        "factor": "Principal-factor analysis (as Stata's `factor, pf`), varimax-rotated, weighted "
                  "as in Nicoletti, Scarpetta and Boylaud (2000).",
        "entropy": "Indicators whose values differ more across observations carry more information "
                   "and get more weight.",
        "custom": "Your weights, scaled to sum to one.",
    }[args["weighting"]])
    if out.factor_loadings is not None:
        st.markdown("**Rotated loadings**")
        st.dataframe(ui.fmt_table(out.factor_loadings.rename(index=lab)), width="stretch")

with tabs[2]:
    if out.pca is None:
        st.info("PCA needs at least two indicators.")
    else:
        e = out.pca.eigen
        fig = go.Figure()
        fig.add_bar(x=e.index, y=e["Eigenvalue"], marker_color=ui.TEAL, name="Eigenvalue")
        fig.add_scatter(x=e.index, y=e["Cumulative"] * e["Eigenvalue"].sum(), yaxis="y2",
                        mode="lines+markers", line=dict(color=ui.CORAL), name="Cumulative share")
        fig.add_hline(y=1, line_dash="dash", line_color="#94A3B8",
                      annotation_text="eigenvalue = 1 (Kaiser)")
        fig.update_layout(height=360, title="Scree plot",
                          yaxis2=dict(overlaying="y", side="right", tickformat=".0%",
                                      range=[0, e["Eigenvalue"].sum() * 1.05], showgrid=False,
                                      tickvals=[e["Eigenvalue"].sum() * q for q in (0, .25, .5, .75, 1)],
                                      ticktext=["0%", "25%", "50%", "75%", "100%"]),
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ui.fmt_table(e), width="stretch")
        k = min(4, e.shape[0])
        st.markdown("**Eigenvectors** (Stata's `pca` components) and **loadings** (correlation of "
                    "each indicator with each component)")
        c1, c2 = st.columns(2)
        c1.dataframe(ui.fmt_table(out.pca.vectors.iloc[:, :k].rename(index=lab)), width="stretch")
        c2.dataframe(ui.fmt_table(out.pca.loadings.iloc[:, :k].rename(index=lab)), width="stretch")
        st.caption("Keep components with eigenvalue above 1 (Kaiser's rule) or where the scree plot "
                   "levels off. If the first component explains most of the variance and every "
                   "indicator loads on it with the same sign, one index is a fair summary.")

with tabs[3]:
    view = pd.DataFrame({"unit": unit, "index": ix})
    if ds.time:
        view["time"] = d[ds.time]
    if ds.time and ds.is_panel:
        periods = sorted(view["time"].dropna().unique())
        per = st.select_slider("Period", periods, value=periods[-1], key="ix_period")
        cur = view[view["time"] == per]
    else:
        per, cur = None, view
    cur = cur.sort_values("index", ascending=False)
    show = cur if len(cur) <= 40 else pd.concat([cur.head(20), cur.tail(20)])
    fig = px.bar(show, x="index", y="unit", orientation="h", color="index",
                 color_continuous_scale=[[0, ui.CORAL], [0.5, "#E2E8F0"], [1, ui.TEAL]])
    fig.update_layout(height=140 + 18 * len(show), coloraxis_showscale=False,
                      yaxis=dict(autorange="reversed", title=""), xaxis_title="Index",
                      title="Ranking" + (f", {per}" if per is not None else "")
                            + (" (top and bottom 20)" if len(cur) > 40 else ""),
                      margin=dict(t=50, l=10, r=10, b=10))
    st.plotly_chart(fig, width="stretch")
    if "iso3" in ds.df.columns:
        mp = cur.assign(iso3=ds.df.loc[cur.index, "iso3"].values)
        fig = px.choropleth(mp, locations="iso3", color="index", hover_name="unit",
                            color_continuous_scale=[[0, ui.CORAL], [0.5, "#F1F5F9"], [1, ui.TEAL]])
        fig.update_layout(height=420, margin=dict(t=10, l=0, r=0, b=0),
                          geo=dict(showframe=False, projection_type="natural earth"))
        st.plotly_chart(fig, width="stretch")
    if ds.time and ds.is_panel:
        top = list(cur["unit"].head(5))
        pick = st.multiselect("Index over time for", sorted(view["unit"].unique()), default=top,
                              key="ix_units")
        if pick:
            fig = px.line(view[view["unit"].isin(pick)].sort_values("time"), x="time", y="index",
                          color="unit", markers=True)
            fig.update_layout(height=380, xaxis_title="", yaxis_title="Index",
                              legend=dict(orientation="h", y=-0.2, title=""), margin=dict(t=20))
            st.plotly_chart(fig, width="stretch")
    if out.sub is not None:
        st.markdown("**Sub-indices**")
        st.dataframe(ui.fmt_table(out.sub.assign(unit=unit).set_index("unit").head(200)),
                     width="stretch")

with tabs[4]:
    st.markdown("How much does the ranking depend on your choices? This rebuilds the index under "
                "every combination of normalization, weights and aggregation, and without each "
                "indicator in turn (the OECD/JRC uncertainty analysis).")
    if args.get("groups"):
        st.caption("The check uses the indicators directly, without the sub-indices.")
    if st.button("Run robustness checks", icon=":material/fact_check:", key="ix_sens_btn"):
        with st.spinner("Rebuilding the index under every combination..."):
            try:
                st.session_state["ix_sens"] = ci.sensitivity(
                    ds.df, cols, args["invert"],
                    base=dict(norm=args["norm"], weighting=args["weighting"] if args["weighting"] != "custom" else "equal",
                              aggregate=args["aggregate"], by_period=args["by_period"]),
                    entity=ds.entity, time=ds.time,
                    weightings=("equal", "pca1", "pca", "factor", "entropy") if len(cols) >= 3
                    else ("equal", "pca1", "entropy"))
            except Exception as err:
                st.error(str(err))
    sens = st.session_state.get("ix_sens")
    if sens:
        v = sens["variants"]
        lo, med = v["Spearman ρ with baseline"].min(), v["Spearman ρ with baseline"].median()
        ui.verdict(f"Across {len(v)} versions, the ranking correlates with yours at a median "
                   f"Spearman ρ of {med:.2f} (lowest {lo:.2f}). "
                   + ("The ranking is robust to the construction choices." if lo >= 0.9 else
                      "The ranking is fairly robust, but some choices matter; report the range."
                      if lo >= 0.75 else
                      "<b>The ranking depends on the construction choices</b>: report the "
                      "alternatives, and justify your choice."))
        u = sens["units"].head(40)
        fig = go.Figure()
        fig.add_scatter(x=u.index, y=u["Median rank"], mode="markers", name="Median across versions",
                        marker=dict(color="#94A3B8", size=7),
                        error_y=dict(type="data", symmetric=False,
                                     array=u["Worst rank (95th pct)"] - u["Median rank"],
                                     arrayminus=u["Median rank"] - u["Best rank (5th pct)"],
                                     color="#CBD5E1"))
        fig.add_scatter(x=u.index, y=u["Baseline rank"], mode="markers", name="Your index",
                        marker=dict(color=ui.TEAL_DARK, size=9, symbol="diamond"))
        fig.update_layout(height=420, yaxis=dict(autorange="reversed", title="Rank (1 = highest)"),
                          title="Rank uncertainty" + (f", {sens['period']}" if sens["period"] is not None else "")
                                + (" (first 40)" if len(sens["units"]) > 40 else ""),
                          legend=dict(orientation="h", y=-0.3), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Every version**")
        st.dataframe(ui.fmt_table(v.drop(columns=["Normalization", "Weights", "Aggregation"]), 3),
                     width="stretch")
        if not sens["drop"].empty:
            st.markdown("**Without each indicator**")
            st.dataframe(ui.fmt_table(sens["drop"].rename(index=lab), 3), width="stretch")
            st.caption("A big rank shift when one indicator is dropped means the index leans on it.")

with tabs[5]:
    st.markdown("**Add the index to your data** so you can use it in any model, the explorer and "
                "the replication package.")
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    name = c1.text_input("Name of the new variable", "index_" + args["weighting"], key="ix_name")
    if c2.button("Add to dataset", type="primary", icon=":material/add:"):
        try:
            new, msg = cleaning.add_index(ds, name, cols, **args)
            ui.set_dataset(new, step=cg.step(cleaning.add_index, (name, cols), args), note=msg)
            st.success(msg + " It is now in the variable lists on every page.")
        except Exception as err:
            st.error(str(err))
    st.markdown("**Methodology paragraph**")
    st.code(ci.describe(dict(out.spec), ds.labels, ci.checks(out)), language=None, wrap_lines=True)
    st.caption("References: Nardo et al. (2008), OECD/JRC Handbook on Constructing Composite "
               "Indicators; Nicoletti, Scarpetta and Boylaud (2000); Jolliffe (2002); Cronbach "
               "(1951); Kaiser (1974); Bartlett (1950). The Methodology draft page adds this "
               "paragraph, with the full references, once the index is in your data.")
    names = safe_names(cols)
    t1, t2 = st.tabs(["Stata", "R"])
    t1.code(ci.stata_code(out.spec, names), language="stata")
    t2.code(ci.r_code(out.spec, names), language="r")
    table = pd.DataFrame({**({ds.entity: d[ds.entity]} if ds.entity else {}),
                          **({ds.time: d[ds.time]} if ds.time else {}), "index": ix})
    tables = {"Index": table, "Weights": out.weights, "Checks": out.adequacy,
              "Indicators": out.items, "Correlations": out.corr}
    if out.pca is not None:
        tables |= {"Eigenvalues": out.pca.eigen, "Eigenvectors": out.pca.vectors}
    if st.session_state.get("ix_sens"):
        tables |= {"Robustness": st.session_state["ix_sens"]["variants"]}
    ui.downloads("composite_index", tables)

ui.footer()
