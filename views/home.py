import streamlit as st

from econlab import ui

ui.setup()
ui.header("EconLab", "Economic data and econometrics in your browser. Pull World Bank data "
          "or bring your own, explore it, run models, and download everything.")

ds = ui.get_dataset()
if ds is None:
    c1, c2 = st.columns([1, 3])
    c1.page_link("views/data.py", label="**Start: get data →**", icon=":material/database:")
    c2.caption("Pick countries and indicators from the World Bank, upload a CSV, Excel or "
               "Stata file, or load an example dataset with one click.")
else:
    ui.dataset_badge(ds)

st.subheader("What you can do")
rows = [
    [("Get data", "Any of 1,400+ World Development Indicators for 200+ economies, or your own "
      "CSV / Excel / Stata file. Download as CSV or Excel, wide or long."),
     ("Explore", "Line charts over time, scatter plots with fitted lines, summary statistics "
      "and correlation matrices."),
     ("OLS regression", "Robust, Newey-West or clustered standard errors, with heteroskedasticity, "
      "normality, functional-form and multicollinearity checks.")],
    [("Unit-root tests", "ADF, KPSS and Zivot-Andrews (with a structural break) in levels and "
      "differences, plus Fisher-type panel unit-root tests."),
     ("ARDL and bounds test", "Automatic lag selection, the Pesaran-Shin-Smith bounds test for "
      "cointegration, long-run coefficients and the error-correction term."),
     ("Panel data", "Pooled, fixed effects (one- and two-way), random effects, between and "
      "first-difference models, clustered or Driscoll-Kraay errors, and the Hausman test.")],
]
for row in rows:
    cols = st.columns(3)
    for col, (title, body) in zip(cols, row):
        with col:
            ui.card(title, body)
    st.write("")

st.subheader("A typical workflow")
st.markdown("""
1. **Get data**: choose countries, indicators and years (or upload a file).
2. **Create variables**: logs, differences, growth rates and lags, computed within each country.
3. **Check stationarity** with the unit-root tests to see which variables are I(0) or I(1).
4. **Estimate**: OLS for levels relationships, ARDL for mixed I(0)/I(1) time series,
   panel models for many countries at once.
5. **Download** the data and every results table.
""")
ui.footer()
