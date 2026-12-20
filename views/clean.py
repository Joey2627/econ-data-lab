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
    ui.set_dataset(new, step=cg.step(fn, args, kw))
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
    cols = st.multiselect("Variables", vars_, default=[c for c in rep.loc[rep["Missing"] > 0, "Column"]][:5],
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
        c1, c2, c3 = st.columns([2, 1, 1])
        col = c1.selectbox("Variable", vars_, format_func=ds.label, key="cl_out_col")
        method = c2.selectbox("Rule", ["iqr", "z"], format_func={"iqr": "IQR (Tukey fences)",
                                                                  "z": "z-score"}.get)
        k = c3.number_input("Threshold (k)", 0.5, 10.0, 1.5 if method == "iqr" else 3.0, 0.5,
                            key=f"cl_out_k_{method}")
        within = st.checkbox(f"Judge outliers within each {ds.entity or 'unit'}",
                             value=False, disabled=not ds.entity)
        mask = cl.outlier_mask(ds, col, method, k, within)
        st.caption(f"**{int(mask.sum())}** outliers found in {ds.labels.get(col, col)}.")
        plot = ds.df.assign(_outlier=mask.map({True: "Outlier", False: "Normal"}))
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
