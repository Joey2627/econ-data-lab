import streamlit as st

from econlab import interpret as interp
from econlab import models, ui

ui.header("Unit-root tests", "Is a series stationary? Test levels and first differences "
          "to find each variable's order of integration.",
          image="card_unit_root.png", eyebrow="Time series")
ds = ui.require_dataset()
ui.dataset_badge(ds)

if not ds.time:
    st.info("Unit-root tests need a time column. Set one when you upload the file.")
    st.stop()

modes = ["Single series"] + (["Panel (Fisher-type)"] if ds.is_panel else [])
mode = st.radio("Test type", modes, horizontal=True, key="ur_mode")

with st.container(border=True):
    if mode == "Single series":
        c1, c2 = st.columns([1, 2])
        with c1:
            unit = ui.pick_entity(ds, "ur_unit")
        with c2:
            cols = ui.pick_vars("Variables", ds, "ur_vars", default=ds.variables()[:3])
        tests = st.multiselect("Tests", list(models.TESTS), default=["ADF", "KPSS"], key="ur_tests")
    else:
        cols = [ui.pick_var("Variable", ds, "urp_var")]
        diff = st.checkbox("Test the first difference instead of the level", key="urp_diff")
    c1, c2, c3 = st.columns(3)
    reg = c1.selectbox("Deterministic terms", list(models.DETERMINISTIC),
                       format_func=models.DETERMINISTIC.get, key="ur_reg",
                       help="Include a trend for trending series such as GDP; none only for "
                            "series that hover around zero.")
    ic = c2.selectbox("Lag selection", ["AIC", "BIC", "t-stat"], key="ur_ic")
    ml = c3.number_input("Maximum lags (0 = automatic)", 0, 24, 0, key="ur_ml",
                         help="Automatic uses 12·(T/100)^¼. With short annual data, 2 to 4 is "
                              "often more sensible.")
    go = st.button("Run tests", type="primary", disabled=not cols or (mode == "Single series" and not tests))

if go:
    try:
        if mode == "Single series":
            d = ds.series(unit).set_index(ds.time)
            table, summary = models.unit_root_table(d, cols, tests, reg, ic, ds.labels, ml or None)
            st.session_state["ur_out"] = ("single", table, summary, unit)
        else:
            res, units = models.panel_unit_root(ds.df, ds.entity, ds.time, cols[0], reg, ic,
                                                diff, ml or None)
            st.session_state["ur_out"] = ("panel", res, units, (cols[0], diff))
    except Exception as err:
        st.error(str(err))
        st.session_state.pop("ur_out", None)

out = st.session_state.get("ur_out")
if out and out[0] == "single" and mode == "Single series":
    _, table, summary, unit = out
    if unit is not None:
        st.caption(f"{ds.entity}: **{unit}**")
    st.subheader("Order of integration")
    st.dataframe(summary, hide_index=True, width="stretch")
    ui.interpretation(interp.unit_root(summary, list(summary.columns[1:])))
    st.caption("I(0): stationary in levels. I(1): stationary after differencing once. "
               "ADF and Zivot-Andrews test H0 = unit root; KPSS tests H0 = stationary, "
               "so the tests can disagree. ARDL needs every variable to be I(0) or I(1), none I(2).")
    st.subheader("All results")
    st.dataframe(ui.fmt_table(table, 3), hide_index=True, width="stretch")
    ui.explain_tests(table, "unit_root", general=True)
    ui.downloads("unit_root", {"Summary": summary.set_index("Variable"),
                               "Results": table.set_index("Variable")})

elif out and out[0] == "panel" and mode != "Single series":
    _, res, units, (col, diff) = out
    st.subheader(f"{ds.labels.get(col, col)}{' (first difference)' if diff else ''}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Units used", res["Units used"])
    c2.metric("Fisher ADF χ²", f"{res['Fisher ADF (Maddala-Wu) χ²']:.2f}",
              f"p = {res['p-value (χ²)']:.4f}", delta_color="off")
    c3.metric("Choi Z", f"{res['Choi Z (inverse normal)']:.3f}",
              f"p = {res['p-value (Z)']:.4f}", delta_color="off")
    ui.interpretation(interp.panel_unit_root(res, diff), key="panel_ur")
    st.caption("H0: every unit has a unit root. These Fisher-type tests (Maddala & Wu 1999; "
               "Choi 2001) combine unit-by-unit ADF p-values and allow unbalanced panels. "
               "They assume units are independent of each other.")
    st.markdown("**Unit-by-unit ADF results**")
    st.dataframe(ui.fmt_table(units, 4), hide_index=True, width="stretch")
    ui.downloads("panel_unit_root", {"Units": units.set_index(ds.entity)})

ui.footer()
