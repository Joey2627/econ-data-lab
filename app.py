"""EconLab: get economic data, explore it, and run econometric models in the browser.

Run locally:  streamlit run app.py
"""

import streamlit as st

from econlab import ui

st.set_page_config(page_title="EconLab · Economic data and econometrics",
                   page_icon="static/icon.svg", layout="wide")
st.logo("static/logo.svg", icon_image="static/icon.svg", size="large")
ui.setup()  # styles live in the app shell, so they persist while pages switch

pages = {
    "": [st.Page("views/home.py", title="Home", icon=":material/home:", default=True)],
    "Research": [
        st.Page("views/research.py", title="Research question", icon=":material/help:"),
        st.Page("views/advisor.py", title="Model advisor", icon=":material/explore:"),
        st.Page("views/credibility.py", title="Credibility report", icon=":material/fact_check:"),
    ],
    "Data": [
        st.Page("views/data.py", title="Get data", icon=":material/database:"),
        st.Page("views/clean.py", title="Clean data", icon=":material/cleaning_services:"),
        st.Page("views/dictionary.py", title="Data dictionary", icon=":material/menu_book:"),
        st.Page("views/explore.py", title="Explore", icon=":material/monitoring:"),
        st.Page("views/index_builder.py", title="Composite index", icon=":material/workspaces:"),
    ],
    "Regression": [
        st.Page("views/ols.py", title="OLS regression", icon=":material/functions:"),
        st.Page("views/iv.py", title="IV / 2SLS", icon=":material/alt_route:"),
        st.Page("views/quantile.py", title="Quantile regression", icon=":material/stacked_bar_chart:"),
    ],
    "Panel data": [
        st.Page("views/panel.py", title="Fixed and random effects", icon=":material/grid_on:"),
        st.Page("views/dpanel.py", title="Dynamic panel GMM", icon=":material/repeat:"),
        st.Page("views/pardl.py", title="Panel ARDL (PMG, MG, DFE)", icon=":material/stacked_line_chart:"),
    ],
    "Causal inference": [
        st.Page("views/did.py", title="Difference-in-differences", icon=":material/compare_arrows:"),
        st.Page("views/staggered.py", title="Staggered DiD and event studies", icon=":material/event:"),
        st.Page("views/rdd.py", title="Regression discontinuity", icon=":material/vertical_align_center:"),
        st.Page("views/synth.py", title="Synthetic control", icon=":material/join_inner:"),
    ],
    "Time series": [
        st.Page("views/unit_root.py", title="Unit-root tests", icon=":material/timeline:"),
        st.Page("views/ardl.py", title="ARDL and bounds test", icon=":material/stacked_line_chart:"),
        st.Page("views/var.py", title="VAR and Granger", icon=":material/hub:"),
        st.Page("views/vecm.py", title="Cointegration and VECM", icon=":material/link:"),
        st.Page("views/arima.py", title="ARIMA forecasting", icon=":material/trending_up:"),
    ],
    "Publish": [
        st.Page("views/publish.py", title="Tables, figures, replication", icon=":material/article:"),
        st.Page("views/methodology.py", title="Methodology draft", icon=":material/edit_note:"),
    ],
    "About": [st.Page("views/methods.py", title="Methods guide", icon=":material/menu_book:"),
              st.Page("views/creator.py", title="About the creator", icon=":material/person:")],
    "Legal": [st.Page("views/privacy.py", title="Privacy policy", icon=":material/shield_person:"),
              st.Page("views/terms.py", title="Terms of use", icon=":material/gavel:"),
              st.Page("views/cookies.py", title="Cookie policy", icon=":material/cookie:"),
              st.Page("views/licences.py", title="Data sources and licences",
                      icon=":material/license:")],
}

st.navigation(pages).run()
