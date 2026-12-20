import pandas as pd
import plotly.express as px
import streamlit as st

from econlab import cleaning as cl
from econlab import codegen as cg
from econlab import ui
from econlab.data import Dataset, prepare

ui.header("Clean data", "Fix missing values and outliers, filter and reshape, remove duplicates, "
          "and build dummies. Every step can be undone.", image="card_clean.png", eyebrow="Data")
ds = ui.require_dataset()

hist = st.session_state.setdefault("clean_history", [])  # list of (previous dataset, message)


def apply(fn, *args, **kw):
    """Run a cleaning step, remember the previous data for undo, and refresh."""
    try:
        new, msg = fn(ds, *args, **kw)
    except Exception as err:
        st.error(str(err))
        return
    hist.append((ds, msg))
    ui.set_dataset(new, step=cg.step(fn, args, kw), note=msg)
    st.session_state["clean_msg"] = msg
    st.rerun()


top1, top2 = st.columns([4, 1], vertical_alignment="center")
with top1:
    ui.dataset_badge(ds)
with top2:
    if st.button("Undo last step", icon=":material/undo:", disabled=not hist, width="stretch"):
        prev, msg = hist.pop()
        ui.set_dataset(prev, keep=True)
        st.session_state["clean_msg"] = f"Undone: {msg}"
        st.rerun()
if st.session_state.get("clean_msg"):
    st.success(st.session_state.pop("clean_msg"))
if hist:
    with st.expander(f"Steps applied ({len(hist)})"):
        for i, (_, m) in enumerate(hist, 1):
            st.markdown(f"{i}. {m}")

tabs = st.tabs(["Overview", "Missing values", "Outliers", "Filter & reshape", "Duplicates",
                "Dummies & interactions"])
vars_ = ds.variables()

# --- Overview -----------------------------------------------------------------------------
with tabs[0]:
    rep = cl.missing_report(ds)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(ds.df):,}")
    c2.metric("Variables", len(vars_))
    c3.metric("Missing values", f"{int(rep['Missing'].sum()):,}")
    c4.metric("Duplicate unit-periods", cl.duplicate_count(ds))
    st.markdown("**Missing values by variable**")
    st.dataframe(ui.fmt_table(rep.drop(columns="Column"), 1), hide_index=True, width="stretch")
    if ds.entity and vars_:
        cov = cl.missing_matrix(ds, vars_)
        short = {c: (ds.labels.get(c, c)[:26] + "…") if len(ds.labels.get(c, c)) > 27
                 else ds.labels.get(c, c) for c in vars_}
        fig = px.imshow(100 * cov.rename(columns=short), aspect="auto", zmin=0, zmax=100,
                        color_continuous_scale=[[0, ui.CORAL], [0.5, "#FDE68A"], [1, ui.TEAL]],
                        labels={"color": "% present"})
        fig.update_layout(height=max(260, 24 * len(cov) + 120), margin=dict(t=30, b=10),
                          title="Data coverage: % of periods present, by unit and variable")
        st.plotly_chart(fig, width="stretch")

# --- Missing values -------------------------------------------------------------------------
with tabs[1]:
    st.markdown("##### Analyze")
    miss_cols = [c for c in rep.loc[rep["Missing"] > 0, "Column"]]
    if not miss_cols:
        st.success("No missing values in the numeric variables.")
    else:
        acols = st.multiselect("Variables to analyze", vars_, default=miss_cols[:8],
                               format_func=ds.label, key="cl_mv_an")
        if acols:
            n_cc = cl.complete_cases(ds, acols)
            a1, a2, a3 = st.columns(3)
            a1.metric("Rows", f"{len(ds.df):,}")
            a2.metric("Complete on all of these", f"{n_cc:,}",
                      delta=f"{100 * n_cc / max(len(ds.df), 1):.0f}% kept", delta_color="off")
            a3.metric("Lost to listwise deletion", f"{len(ds.df) - n_cc:,}",
                      help="A regression with these variables drops every row with a gap in any "
                           "of them.")
            an1, an2, an3 = st.tabs(["Over time", "Patterns", "Is it random?"])
            with an1:
                if ds.time:
                    mp = cl.missing_by_period(ds, acols)
                    short = {c: (ds.labels.get(c, c)[:26] + "…") if len(ds.labels.get(c, c)) > 27
                             else ds.labels.get(c, c) for c in acols}
                    fig = px.imshow(mp.rename(columns=short).T, aspect="auto", zmin=0, zmax=100,
                                    color_continuous_scale=[[0, ui.TEAL], [0.5, "#FDE68A"], [1, ui.CORAL]],
                                    labels={"color": "% missing", "x": ds.time.title(), "y": ""})
                    fig.update_layout(height=max(240, 34 * len(acols) + 120), margin=dict(t=20))
                    st.plotly_chart(fig, width="stretch")
                    st.caption("Where each series starts and stops, and the years with gaps. "
                               "Recent years are often missing because data arrive with a lag.")
                else:
                    st.caption("Needs a time column.")
            with an2:
                pat = cl.missing_patterns(ds, acols)
                st.dataframe(ui.fmt_table(pat, 1), hide_index=True, width="stretch")
                st.caption("Each row is one combination of present (✓) and missing (✗) values, "
                           "most common first. A few dominant patterns usually mean whole series "
                           "start late or stop early; many scattered patterns mean random gaps.")
            with an3:
                tcol = st.selectbox("Missingness in", [c for c in acols if c in miss_cols] or acols,
                                    format_func=ds.label, key="cl_mv_test")
                mt = cl.missingness_tests(ds, tcol, [v for v in vars_ if v != tcol][:15])
                if mt.empty:
                    st.caption("Not enough data to compare.")
                else:
                    st.dataframe(ui.fmt_table(mt, 3), hide_index=True, width="stretch")
                    rel = mt.loc[mt["Related to missingness?"] == "Yes", "Variable"].tolist()
                    if rel:
                        ui.verdict(f"Rows where **{ds.labels.get(tcol, tcol)}** is missing differ "
                                   f"systematically in: {', '.join(rel)}. The data are not missing "
                                   "completely at random, so dropping incomplete rows may bias "
                                   "results; consider filling within units or a robustness check.")
                    else:
                        st.caption("No significant differences: consistent with values missing at "
                                   "random with respect to these variables.")

    st.divider()
    st.markdown("##### Fix")
    cols = st.multiselect("Variables", vars_, default=miss_cols[:5],
                          format_func=ds.label, key="cl_mv_cols")
    c1, c2, c3 = st.columns([2, 1, 1])
    method = c1.selectbox("Method", list(cl.FILL_METHODS), format_func=cl.FILL_METHODS.get,
                          index=1, key="cl_mv_method")
    within = c2.checkbox(f"Within each {ds.entity or 'unit'}", value=True, disabled=not ds.entity,
                         help="Never use one country's values to fill another's.")
    limit = c3.number_input("Max gap to fill (0 = any)", 0, 50, 0,
                            disabled=method not in ("interpolate", "ffill", "bfill"))
    if method == "interpolate":
        st.caption("Interpolation only fills gaps between two known values; it never extrapolates "
                   "past the first or last observation.")
    if st.button("Apply", type="primary", key="cl_mv_go", disabled=not cols):
        apply(cl.fill_missing, cols, method, within, limit or None)

# --- Outliers ---------------------------------------------------------------------------------
with tabs[2]:
    if not vars_:
        st.info("No numeric variables.")
    else:
        rules = cl.OUTLIER_RULES
        c1, c2, c3 = st.columns([2, 1, 1])
        method = c1.selectbox("Rule", list(rules), format_func=lambda r: rules[r][0],
                              key="cl_out_rule")
        k = c2.number_input("Threshold (k)", 0.5, 25.0, float(rules[method][1]), 0.5,
                            key=f"cl_out_k_{method}")
        within = c3.checkbox(f"Within each {ds.entity or 'unit'}", value=False,
                             disabled=not ds.entity or method == "rolling",
                             help="Judge each value against its own unit's distribution.")
        st.caption(rules[method][2])

        scan, one, multi = st.tabs(["All variables", "One variable", "Several variables jointly"])
        with scan:
            summ = cl.outlier_summary(ds, vars_, method, k, within)
            st.dataframe(ui.fmt_table(summ.drop(columns="Column"), 3), hide_index=True,
                         width="stretch",
                         column_config={"% of values": st.column_config.ProgressColumn(
                             format="%.1f%%", min_value=0, max_value=max(5.0, float(summ["% of values"].max())))})
            st.caption("Outliers are not errors by themselves: crises and booms are real. Check "
                       "the flagged values before removing anything, and prefer flagging or "
                       "winsorizing to deleting.")
        with one:
            col = st.selectbox("Variable", vars_, format_func=ds.label, key="cl_out_col")
            mask = cl.outlier_mask(ds, col, method, k, within)
            st.caption(f"**{int(mask.sum())}** outliers found in {ds.labels.get(col, col)}.")
            plot = ds.df.assign(_outlier=mask.map({True: "Outlier", False: "Normal"}))
            if method == "rolling" and ds.time:
                ents = [e for e in ds.entities() if mask[ds.df[ds.entity] == e].any()] if ds.entity else []
                shown = ents[:6] or (ds.entities()[:3] if ds.entity else [])
                pdat = plot[plot[ds.entity].isin(shown)] if ds.entity else plot
                fig = px.line(pdat.sort_values(ds.time), x=ds.time, y=col, color=ds.entity,
                              labels={col: ds.labels.get(col, col)})
                out_pts = pdat[pdat["_outlier"] == "Outlier"]
                fig.add_scatter(x=out_pts[ds.time], y=out_pts[col], mode="markers",
                                marker=dict(color=ui.CORAL, size=11, symbol="x"), name="Outlier")
                fig.update_layout(height=420, margin=dict(t=20))
            else:
                fig = px.strip(plot, x=col, y=ds.entity if ds.entity and ds.df[ds.entity].nunique() <= 30 else None,
                               color="_outlier", hover_data=[c for c in (ds.entity, ds.time) if c],
                               color_discrete_map={"Normal": "#94A3B8", "Outlier": ui.CORAL},
                               labels={col: ds.labels.get(col, col), "_outlier": ""})
                fig.update_layout(height=min(700, 200 + 18 * (ds.df[ds.entity].nunique() if ds.entity else 4)),
                                  margin=dict(t=20))
            st.plotly_chart(fig, width="stretch")
            if mask.any():
                st.dataframe(ds.df.loc[mask, [c for c in (ds.entity, ds.time) if c] + [col]],
                             hide_index=True, width="stretch", height=200)
            c1, c2 = st.columns([2, 1])
            action = c1.selectbox("What to do", ["flag", "winsorize", "missing", "drop"], format_func={
                "flag": "Flag them in a new 0/1 column", "winsorize": "Winsorize (new clipped column)",
                "missing": "Set them to missing", "drop": "Drop those rows"}.get)
            pct = c2.number_input("Winsorize at (%)", 0.5, 25.0, 1.0, 0.5,
                                  disabled=action != "winsorize") / 100
            if st.button("Apply", type="primary", key="cl_out_go"):
                apply(cl.treat_outliers, col, action, method, k, within, pct)
        with multi:
            st.caption("A row can look normal in each variable separately but be unusual as a "
                       "combination. The Mahalanobis distance measures how far each row is from "
                       "the centre of all the chosen variables together.")
            mcols = st.multiselect("Variables", vars_, default=vars_[:min(4, len(vars_))],
                                   format_func=ds.label, key="cl_out_multi")
            alpha = st.select_slider("Significance level", [0.05, 0.01, 0.001, 0.0001], value=0.001,
                                     key="cl_out_alpha")
            if len(mcols) >= 2:
                try:
                    mo = cl.multivariate_outliers(ds, mcols, alpha)
                except ValueError as err:
                    st.info(str(err))
                else:
                    n_out = int((mo["Outlier?"] == "Yes").sum())
                    st.metric("Unusual rows", f"{n_out:,} of {len(mo):,}")
                    st.dataframe(ui.fmt_table(mo.head(50).rename(columns=lambda c: ds.labels.get(c, c)), 3),
                                 hide_index=True, width="stretch", height=300)

# --- Filter & reshape ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown("##### Keep rows")
    c1, c2 = st.columns(2)
    units = c1.multiselect(f"Keep only these {ds.entity or 'units'} (empty = all)",
                           ds.entities(), key="cl_f_units", disabled=not ds.entity)
    period = None
    if ds.time and pd.api.types.is_integer_dtype(ds.df[ds.time]):
        lo, hi = int(ds.df[ds.time].min()), int(ds.df[ds.time].max())
        if lo < hi:
            period = c2.slider("Periods", lo, hi, (lo, hi), key="cl_f_period")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    fcol = c1.selectbox("And where (optional)", ["(no condition)", *vars_], format_func=lambda c: c
                        if c.startswith("(") else ds.label(c), key="cl_f_col")
    op = c2.selectbox("is", [">", ">=", "<", "<=", "==", "!=", "between", "not missing", "missing"],
                      disabled=fcol.startswith("("))
    v1 = c3.number_input("value", value=0.0, disabled=fcol.startswith("(") or "missing" in op)
    v2 = c4.number_input("and", value=0.0, disabled=op != "between")
    if st.button("Apply filter", type="primary", key="cl_f_go"):
        cond = {} if fcol.startswith("(") else {"col": fcol, "op": op, "value": v1, "value2": v2}
        apply(cl.filter_rows, units or None, period, **cond)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Balance the panel")
        st.caption("Keep only units observed in every period, for the variables you pick.")
        bcols = st.multiselect("Variables that must be present", vars_, format_func=ds.label,
                               key="cl_bal")
        if st.button("Balance", disabled=not (ds.entity and ds.time)):
            apply(cl.balance_panel, bcols or None)
    with c2:
        st.markdown("##### Rename or remove columns")
        rc = st.selectbox("Column", list(ds.df.columns), key="cl_rn_col")
        nn = st.text_input("New name", value=rc, key=f"cl_rn_new_{rc}")
        nl = st.text_input("Description (optional)", value=ds.labels.get(rc, ""), key=f"cl_rn_lab_{rc}")
        r1, r2 = st.columns(2)
        if r1.button("Rename", width="stretch"):
            apply(cl.rename_column, rc, nn, nl or None)
        if r2.button("Remove column", width="stretch", disabled=rc in (ds.time, ds.entity)):
            apply(cl.drop_columns, [rc])

    text_cols = [c for c in ds.df.columns if c not in ds.id_columns and c not in vars_]
    if text_cols:
        st.divider()
        st.markdown("##### Convert text columns to numbers")
        tc = st.multiselect("Columns stored as text", text_cols, default=text_cols)
        if st.button("Convert", disabled=not tc):
            apply(cl.to_numeric, tc)

    st.divider()
    st.markdown("##### Reshape")
    mode = st.radio("Layout change", ["Years in columns → rows (wide to long)",
                                      "Variable names in a column → one column each (long to wide)"],
                    key="cl_rs_mode")
    cols_all = list(ds.df.columns)
    if mode.startswith("Years"):
        st.caption("For tables like World Bank or Excel downloads: Country | 1990 | 1991 | …")
        ids = st.multiselect("Columns that identify a row (kept as they are)", cols_all,
                             default=[c for c in (ds.entity,) if c], key="cl_rs_ids")
        c1, c2 = st.columns(2)
        vname = c1.text_input("Name for the values", "value")
        pname = c2.text_input("Name for the period column", "year")
        if st.button("Reshape to long", disabled=not ids):
            try:
                long = cl.wide_to_long(ds.df, ids, vname, pname)
                ent = ids[0]
                new = Dataset(prepare(long, pname, ent), pname, ent, {}, ds.source)
                hist.append((ds, f"Reshaped wide → long ({len(long):,} rows)."))
                ui.set_dataset(new, step=cg.reshape_long_step(ids, vname, pname))
                st.session_state["clean_msg"] = f"Reshaped wide → long: {len(long):,} rows."
                st.rerun()
            except Exception as err:
                st.error(str(err))
    else:
        st.caption("For tables like: country | year | variable | value")
        c1, c2, c3 = st.columns(3)
        idx = c1.multiselect("Row identifiers", cols_all, default=[c for c in (ds.entity, ds.time) if c],
                             key="cl_rs_idx")
        names = c2.selectbox("Column holding variable names", cols_all, key="cl_rs_names")
        values = c3.selectbox("Column holding values", cols_all, key="cl_rs_values")
        if st.button("Reshape to wide", disabled=not idx or names in idx or values in idx):
            try:
                wide = cl.long_to_wide(ds.df, idx, names, values)
                t = ds.time if ds.time in idx else None
                e = ds.entity if ds.entity in idx else None
                new = Dataset(prepare(wide, t, e), t, e, {}, ds.source)
                hist.append((ds, f"Reshaped long → wide ({wide.shape[1]} columns)."))
                ui.set_dataset(new, step=cg.reshape_wide_step(idx, names, values, t, e))
                st.session_state["clean_msg"] = f"Reshaped long → wide: {wide.shape[1]} columns."
                st.rerun()
            except Exception as err:
                st.error(str(err))

# --- Duplicates --------------------------------------------------------------------------------
with tabs[4]:
    by_ids = st.radio("What counts as a duplicate?",
                      ["Same unit and period", "Completely identical rows"],
                      disabled=not (ds.entity or ds.time)) == "Same unit and period"
    n = cl.duplicate_count(ds, by_ids)
    st.metric("Duplicates found", n)
    if n:
        keys = [c for c in (ds.entity, ds.time) if c] if by_ids else None
        dup = ds.df[ds.df.duplicated(subset=keys or None, keep=False)]
        st.dataframe(dup.head(200), hide_index=True, width="stretch", height=240)
    keep = st.selectbox("Keep", ["first", "last"])
    if st.button("Remove duplicates", type="primary", disabled=n == 0):
        apply(cl.drop_duplicates, by_ids, keep)

# --- Dummies & interactions ----------------------------------------------------------------------
with tabs[5]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Dummies from a category")
        cat_opts = [c for c in ds.df.columns if c in (ds.entity, ds.time, "iso3")
                    or not pd.api.types.is_float_dtype(ds.df[c])]
        dc = st.selectbox("Column", cat_opts, key="cl_dum_col",
                          help="E.g. the country (unit dummies), the year (time dummies), a region.")
        drop_first = st.checkbox("Leave out one category as the base", True)
        if st.button("Create dummies", key="cl_dum_go"):
            apply(cl.dummies_from_column, dc, drop_first)

        st.markdown("##### Period dummy")
        if ds.time and pd.api.types.is_numeric_dtype(ds.df[ds.time]):
            lo, hi = int(ds.df[ds.time].min()), int(ds.df[ds.time].max())
            pn = st.text_input("Name", "crisis")
            pr = st.slider("Equals 1 during", lo, hi, (max(lo, min(hi, 2008)), max(lo, min(hi, 2009))),
                           key="cl_pd")
            if st.button("Create period dummy"):
                apply(cl.period_dummy, pn, *pr)
        else:
            st.caption("Needs a numeric time column.")
    with c2:
        st.markdown("##### Dummy from a condition")
        if vars_:
            cc = st.selectbox("Variable", vars_, format_func=ds.label, key="cl_cd_col")
            a1, a2 = st.columns(2)
            cop = a1.selectbox("is", [">", ">=", "<", "<=", "=="], key="cl_cd_op")
            cv = a2.number_input("value", value=float(ds.df[cc].median()) if ds.df[cc].notna().any()
                                 else 0.0, key=f"cl_cd_v_{cc}")
            cn = st.text_input("Name", f"d_{cc}"[:40], key=f"cl_cd_n_{cc}")
            if st.button("Create dummy"):
                apply(cl.condition_dummy, cc, cop, cv, cn)

        st.markdown("##### Interaction term")
        if len(vars_) >= 2:
            ia = st.selectbox("First variable", vars_, format_func=ds.label, key="cl_ia_a")
            ib = st.selectbox("Second variable", [v for v in vars_ if v != ia], format_func=ds.label,
                              key="cl_ia_b")
            if st.button("Create interaction"):
                apply(cl.interaction, ia, ib)

ui.footer()
