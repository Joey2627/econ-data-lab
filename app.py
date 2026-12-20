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
    "Data": [
        st.Page("views/data.py", title="Get data", icon=":material/database:"),
        st.Page("views/explore.py", title="Explore", icon=":material/monitoring:"),
    ],
    "Econometrics": [
        st.Page("views/ols.py", title="OLS regression", icon=":material/functions:"),
        st.Page("views/unit_root.py", title="Unit-root tests", icon=":material/timeline:"),
        st.Page("views/ardl.py", title="ARDL and bounds test", icon=":material/stacked_line_chart:"),
        st.Page("views/panel.py", title="Panel data", icon=":material/grid_on:"),
    ],
    "About": [st.Page("views/methods.py", title="Methods guide", icon=":material/menu_book:")],
}

st.navigation(pages).run()
