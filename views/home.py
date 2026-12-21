import pandas as pd
import plotly.express as px
import streamlit as st

from econlab import ui
from econlab import worldbank as wb


S = ui.static_url
PHOTO = ui.photo("photo_hero")  # optional: add static/photo_hero.jpg to use your own picture

st.markdown(f"""
<style>
.st-key-hero {{
  position: relative; overflow: hidden; border-radius: 26px; padding: 46px 44px 40px 44px;
  background:
    {f'linear-gradient(110deg, rgba(11,31,58,.96) 0%, rgba(11,31,58,.86) 45%, rgba(11,31,58,.55) 100%), url("{PHOTO}") center/cover,' if PHOTO else ''}
    radial-gradient(900px 420px at 85% -10%, rgba(20,184,166,.35), transparent 60%),
    radial-gradient(700px 380px at -10% 120%, rgba(245,165,36,.18), transparent 60%),
    linear-gradient(125deg, {ui.NAVY} 0%, {ui.NAVY2} 100%);
  box-shadow: 0 30px 60px -30px rgba(11,31,58,.7);
}}
.st-key-hero::after {{
  content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .5;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 44px 44px;
}}
.hero-pill {{
  display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
  background: rgba(20,184,166,.14); border: 1px solid rgba(20,184,166,.35);
  color: #99F6E4; font-size: .78rem; font-weight: 600; letter-spacing: .02em;
}}
.hero-pill i {{ width: 7px; height: 7px; border-radius: 50%; background: {ui.TEAL};
  box-shadow: 0 0 0 4px rgba(20,184,166,.25); animation: pulse 2s infinite; }}
@keyframes pulse {{ 50% {{ box-shadow: 0 0 0 8px rgba(20,184,166,0); }} }}
.hero-h1 {{ color: white; font-size: clamp(2rem, 3.6vw, 3rem); font-weight: 800;
  line-height: 1.06; letter-spacing: -0.035em; margin: 18px 0 16px 0; }}
.hero-h1 span {{ background: linear-gradient(90deg, #5EEAD4, {ui.GOLD}); -webkit-background-clip: text;
  background-clip: text; color: transparent; }}
.hero-p {{ color: #C3D0E0; font-size: 1.1rem; line-height: 1.6; max-width: 540px; margin-bottom: 22px; }}
.st-key-hero [data-testid="stPageLink"] a {{
  border-radius: 12px; padding: 10px 18px; font-weight: 700; justify-content: center;
  background: linear-gradient(135deg, {ui.TEAL_DARK}, {ui.TEAL}); box-shadow: 0 10px 24px -10px rgba(20,184,166,.8);
}}
.st-key-hero [data-testid="stPageLink"] a * {{ color: white !important; font-weight: 700; }}
.st-key-hero [data-testid="stPageLink"] a:hover {{ filter: brightness(1.08); }}
.st-key-hero_cta2 [data-testid="stPageLink"] a {{
  background: rgba(255,255,255,.06) !important; border: 1px solid rgba(255,255,255,.22); box-shadow: none !important;
}}
.hero-video {{ position: relative; border-radius: 18px; overflow: hidden; margin-top: 6px;
  border: 1px solid rgba(255,255,255,.14); box-shadow: 0 30px 60px -20px rgba(0,0,0,.65); }}
.hero-video video {{ width: 100%; display: block; }}
.hero-cap {{ color: #93A9C4; font-size: .8rem; margin-top: 10px; text-align: center; }}
.hero-cap b {{ color: #5EEAD4; }}

.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 22px 0 8px 0; }}
.stat {{ background: white; border: 1px solid {ui.LINE}; border-radius: 16px; padding: 18px 20px; }}
.stat b {{ display: block; font-size: 1.9rem; font-weight: 800; color: {ui.NAVY}; letter-spacing: -0.03em; }}
.stat span {{ color: {ui.MUTED}; font-size: .9rem; }}
.stat b em {{ font-style: normal; color: {ui.TEAL}; }}

.sec {{ margin: 46px 0 18px 0; }}
.sec .eb {{ color: {ui.TEAL_DARK}; font-weight: 700; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; }}
.sec h2 {{ font-size: 2rem; margin: 6px 0 6px 0; padding: 0; }}
.sec p {{ color: {ui.MUTED}; font-size: 1.04rem; margin: 0; max-width: 720px; }}

[class*="st-key-tool_"] {{
  background: white; border: 1px solid {ui.LINE}; border-radius: 18px; padding: 12px 12px 16px 12px;
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; height: 100%;
}}
[class*="st-key-tool_"]:hover {{ transform: translateY(-4px); border-color: #A7E9DF;
  box-shadow: 0 24px 40px -24px rgba(11,31,58,.35); }}
.tool img {{ width: 100%; border-radius: 12px; aspect-ratio: 5/3; object-fit: cover; background: {ui.SOFT};
  border: 1px solid #EEF2F7; }}
.tool .k {{ display: inline-block; margin: 12px 4px 0 4px; font-size: .7rem; font-weight: 700; letter-spacing: .08em;
  text-transform: uppercase; color: {ui.TEAL_DARK}; background: #E6FAF6; padding: 3px 8px; border-radius: 6px; }}
.tool h3 {{ font-size: 1.15rem; margin: 8px 4px 4px 4px; padding: 0; }}
.tool p {{ color: {ui.MUTED}; font-size: .92rem; line-height: 1.5; margin: 0 4px 8px 4px; min-height: 4.2em; }}
[class*="st-key-tool_"] [data-testid="stPageLink"] a {{ padding-left: 4px; }}
[class*="st-key-tool_"] [data-testid="stPageLink"] a * {{ color: {ui.TEAL_DARK} !important; font-weight: 700; }}

.steps {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
.step {{ background: white; border: 1px solid {ui.LINE}; border-radius: 16px; padding: 20px; position: relative; }}
.step .n {{ width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-weight: 800;
  color: white; background: linear-gradient(135deg, {ui.NAVY2}, {ui.TEAL_DARK}); margin-bottom: 12px; }}
.step b {{ display: block; color: {ui.INK}; margin-bottom: 4px; }}
.step span {{ color: {ui.MUTED}; font-size: .9rem; line-height: 1.5; }}

.st-key-cta {{ border-radius: 22px; padding: 34px 38px; margin-top: 46px;
  background: radial-gradient(600px 200px at 100% 0%, rgba(245,165,36,.25), transparent 60%),
              linear-gradient(120deg, {ui.TEAL_DARK}, #0B4F6C); }}
.st-key-cta h2 {{ color: white; margin: 0; padding: 0; font-size: 1.7rem; }}
.st-key-cta p {{ color: #CCFBF1; margin: 6px 0 0 0; }}
.st-key-cta [data-testid="stPageLink"] a {{ background: white; border-radius: 12px; padding: 10px 18px; justify-content: center; }}
.st-key-cta [data-testid="stPageLink"] a * {{ color: {ui.TEAL_DARK} !important; font-weight: 800; }}

@media (max-width: 900px) {{
  .stats, .steps {{ grid-template-columns: repeat(2, 1fr); }}
  .st-key-hero {{ padding: 30px 22px; }}
}}
</style>
""", unsafe_allow_html=True)


# --- Hero -------------------------------------------------------------------------------
with st.container(key="hero"):
    left, right = st.columns([1, 1.12], gap="large", vertical_alignment="center")
    with left:
        st.markdown("""
<span class="hero-pill"><i></i>Free · Open data · No sign-up</span>
<div class="hero-h1">Economic data and econometrics, <span>in your browser.</span></div>
<div class="hero-p">Pull World Bank, IMF, OECD, FRED, BLS, BEA and Census data or bring your own, then run OLS,
IV, panel, difference-in-differences, ARDL, VAR and ARIMA models, with publication-ready tables you can download.</div>
""", unsafe_allow_html=True)
        c1, c2, _ = st.columns([1, 1.15, 0.35])
        with c1:
            st.page_link("views/data.py", label="Get started", icon=":material/arrow_forward:")
        with c2, st.container(key="hero_cta2"):
            st.page_link("views/methods.py", label="Methods guide", icon=":material/menu_book:")
    with right:
        st.markdown(f"""
<div class="hero-video">
  <video autoplay muted loop playsinline preload="auto" poster="{S('hero_poster.jpg')}">
    <source src="{S('hero.mp4')}" type="video/mp4">
  </video>
</div>
<div class="hero-cap"><b>▶ Live data film:</b> income and life expectancy, every country, 1970 to today</div>
""", unsafe_allow_html=True)

ds = ui.get_dataset()
n_ind = 1400
try:
    n_ind = len(wb.fetch_indicator_catalog())
except Exception:
    pass
st.markdown(f"""
<div class="stats">
  <div class="stat"><b>217<em>+</em></b><span>economies and regions</span></div>
  <div class="stat"><b>{n_ind:,}</b><span>World Bank indicators</span></div>
  <div class="stat"><b>65<em> yrs</em></b><span>of history, 1960 to today</span></div>
  <div class="stat"><b>40<em>+</em></b><span>estimators and tests</span></div>
</div>""", unsafe_allow_html=True)
if ds is not None:
    ui.dataset_badge(ds)


# --- Tools ------------------------------------------------------------------------------
st.markdown("""<div class="sec"><div class="eb">The toolkit</div><h2>Everything for applied work</h2>
<p>From raw data to a defensible estimate: each tool explains its output in plain language.</p></div>""",
            unsafe_allow_html=True)

TOOLS = [  # key, page, kicker, title, text, link label
    ("data", "views/data.py", "Data", "Get data",
     "World Bank, IMF, OECD and FRED data, US data from the BLS, BEA and Census, combined by "
     "country or state and year, or your CSV, Excel and Stata files.", "Get data"),
    ("clean", "views/clean.py", "Data", "Clean data",
     "Missing-value and outlier analysis, filters, reshaping, duplicates and dummies, with undo.",
     "Clean your data"),
    ("explore", "views/explore.py", "Visualize", "Explore",
     "Summary statistics, distributions, trends and correlation matrices with p-values.",
     "Explore your data"),
    ("ols", "views/ols.py", "Regression", "OLS regression",
     "Robust, Newey-West or clustered errors with full diagnostics.", "Run a regression"),
    ("iv", "views/iv.py", "Regression", "IV / 2SLS",
     "Instruments for endogeneity, with first-stage F, Wu-Hausman and Sargan tests.", "Estimate IV / 2SLS"),
    ("quantile", "views/quantile.py", "Regression", "Quantile regression",
     "Effects at the bottom, middle and top of the distribution.", "Run quantile regression"),
    ("panel", "views/panel.py", "Panel data", "Panel models",
     "Fixed and random effects, two-way FE, Driscoll-Kraay errors and Hausman.", "Estimate a panel model"),
    ("did", "views/did.py", "Causal inference", "Difference-in-differences",
     "Policy effects with two-way FE, event studies and a parallel-trends check.", "Estimate DiD"),
    ("unit_root", "views/unit_root.py", "Time series", "Unit-root tests",
     "ADF, KPSS, Zivot-Andrews with breaks, and panel unit-root tests.", "Test for unit roots"),
    ("ardl", "views/ardl.py", "Cointegration", "ARDL and bounds test",
     "Automatic lags, the bounds test, long-run effects and the ECM term.", "Estimate an ARDL"),
    ("var", "views/var.py", "Time series", "VAR and Granger",
     "Granger causality, impulse responses, variance decomposition, Johansen.", "Estimate a VAR"),
    ("arima", "views/arima.py", "Forecasting", "ARIMA forecasting",
     "Automatic model choice and forecasts with confidence bands.", "Make a forecast"),
]
for row in (TOOLS[0:3], TOOLS[3:6], TOOLS[6:9], TOOLS[9:12]):
    cols = st.columns(3, gap="medium")
    for col, (key, page, kicker, title, body, link) in zip(cols, row):
        with col, st.container(key=f"tool_{key}"):
            st.markdown(f'<div class="tool"><img src="{S(f"card_{key}.png")}" alt="{title}">'
                        f'<span class="k">{kicker}</span><h3>{title}</h3><p>{body}</p></div>',
                        unsafe_allow_html=True)
            st.page_link(page, label=link, icon=":material/arrow_forward:")


# --- Interactive chart ---------------------------------------------------------------
st.markdown("""<div class="sec"><div class="eb">Play with the data</div><h2>Six decades of development</h2>
<p>Press play, or drag the slider to any year. Hover over a bubble to see the country. This is the
same data you can load and model on this site.</p></div>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def gapminder() -> pd.DataFrame | None:
    snap = wb.load_snapshot()
    if snap is None:
        return None
    ctry = wb.fetch_countries()
    ctry = ctry[~ctry["aggregate"].astype(bool)]
    codes = ["NY.GDP.PCAP.KD", "SP.DYN.LE00.IN", "SP.POP.TOTL"]
    d = snap[snap["indicator"].isin(codes) & snap["iso3"].isin(ctry["iso3"])]
    d = d.astype({"iso3": str, "country": str, "indicator": str})
    w = d.pivot_table(index=["iso3", "country", "year"], columns="indicator", values="value",
                      observed=True).reset_index().dropna()
    w = w.merge(ctry[["iso3", "region"]], on="iso3")
    w = w[(w["year"] >= 1970) & (w["year"] % 2 == 0)]  # every other year keeps it light
    return w.sort_values(["year", "region"])


g = gapminder()
if g is not None and len(g):
    fig = px.scatter(g, x="NY.GDP.PCAP.KD", y="SP.DYN.LE00.IN", size="SP.POP.TOTL", color="region",
                     hover_name="country", animation_frame="year", animation_group="iso3",
                     log_x=True, size_max=55, range_x=[150, 150000], range_y=[25, 88],
                     color_discrete_sequence=[ui.CORAL, ui.SKY, ui.GOLD, ui.VIOLET, "#94A3B8",
                                              ui.TEAL, ui.LIME],
                     labels={"NY.GDP.PCAP.KD": "GDP per person (constant 2015 US$)",
                             "SP.DYN.LE00.IN": "Life expectancy (years)", "region": "",
                             "SP.POP.TOTL": "Population"})
    fig.update_traces(marker=dict(line=dict(width=0.6, color="white"), opacity=0.85))
    ticks = [200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    fig.update_xaxes(tickvals=ticks, ticktext=[f"${t/1000:g}k" if t >= 1000 else f"${t}" for t in ticks],
                     minor=dict(showgrid=False))
    fig.layout.sliders[0].currentvalue.prefix = "Year "
    fig.update_layout(height=560, margin=dict(t=20, l=10, r=10, b=10),
                      legend=dict(orientation="h", y=1.06, x=0, font=dict(size=12)))
    fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 280
    fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 220
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# --- How it works ------------------------------------------------------------------------
st.markdown("""<div class="sec"><div class="eb">Workflow</div><h2>From question to estimate in four steps</h2></div>
<div class="steps">
  <div class="step"><div class="n">1</div><b>Load data</b><span>Pick countries, indicators and years
  from the World Bank, IMF, OECD, FRED, BLS, BEA or Census, or upload a file, and combine them.</span></div>
  <div class="step"><div class="n">2</div><b>Transform</b><span>Logs, differences, growth rates and lags,
  computed within each country so nothing leaks across units.</span></div>
  <div class="step"><div class="n">3</div><b>Test</b><span>Check stationarity and the order of integration
  before choosing a model.</span></div>
  <div class="step"><div class="n">4</div><b>Estimate and export</b><span>Run the model, read the plain-language
  verdict, and download tables as CSV or text.</span></div>
</div>""", unsafe_allow_html=True)

with st.container(key="cta"):
    a, b = st.columns([3, 1], vertical_alignment="center")
    a.markdown("<h2>Ready to run your first model?</h2><p>Load an example dataset in one click and try "
               "every tool, no setup needed.</p>", unsafe_allow_html=True)
    with b:
        st.page_link("views/data.py", label="Load example data", icon=":material/bolt:")

with st.container(key="creator"):
    a, b = st.columns([5, 1], vertical_alignment="center")
    a.markdown(f"""<div style="display:flex;align-items:center;gap:1rem">
<img src="{ui.static_url('creator_face.jpg')}" alt="Joseph Afolabi"
     style="width:72px;height:72px;border-radius:50%;object-fit:cover;border:3px solid {ui.TEAL}">
<div><div style="font-size:.8rem;color:#64748B;text-transform:uppercase;letter-spacing:.08em">Built by</div>
<div style="font-size:1.2rem;font-weight:700">Joseph Afolabi</div>
<div style="color:#475569">Economist and creator of EconLab</div></div></div>""",
               unsafe_allow_html=True)
    with b:
        st.page_link("views/creator.py", label="About", icon=":material/person:")

ui.footer()
