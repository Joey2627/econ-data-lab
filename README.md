# EconLab

A website for economic data and econometrics. Visitors can:

- **Get data** from the World Bank's World Development Indicators (1,400+ indicators, 200+
  economies), the IMF (World Economic Outlook, with projections), the OECD (productivity,
  labour, wages, inequality, tax and social spending, or any OECD Data Explorer query), FRED
  (US and global macro and financial series), and the US statistical agencies: BLS
  (employment, wages, prices, productivity, by state too), BEA (national accounts, income and
  GDP by state and county) and the Census Bureau (American Community Survey and County
  Business Patterns, by state or county). Or upload a CSV, Excel (any sheet) or Stata file
  (labels kept). Combine sources by country and year (ISO3) or by US state/county and year
  (FIPS), and download everything again as CSV or Excel.
- **Document it** in a data dictionary: description, unit, source and coverage of every
  variable, editable, exported as a codebook.
- **Check it:** missing-value analysis (listwise-deletion loss, gaps over time, patterns,
  tests of whether gaps are random) and outlier detection (IQR, z, modified z, percentiles,
  Hampel jumps, Mahalanobis), with fixes that can be undone.
- **Build composite indices** (OECD/JRC Handbook): Cronbach's alpha, KMO and Bartlett checks;
  z-score, min-max or rank normalization; equal, PCA, factor-analysis, entropy or your own
  weights; arithmetic or geometric aggregation; sub-indices; robustness of the ranking to every
  choice; the index saved as a new variable (matches Stata's `pca`, `factor`, `alpha`, `estat kmo`)
- **Describe it:** summary statistics (with skewness, kurtosis, normality tests and panel
  between/within variation), distributions, trends, scatter plots and correlation matrices
  with p-values (Pearson, Spearman, Kendall; pairwise, listwise or within units).
- **Run models:**
  - **OLS** with robust, Newey-West or clustered standard errors and diagnostics
    (Breusch-Pagan, White, Jarque-Bera, RESET, Durbin-Watson, Breusch-Godfrey, VIF),
    influential observations, standardized coefficients and elasticities
  - **IV** by 2SLS, LIML or efficient GMM, with first-stage diagnostics and coefficients,
    Anderson-Rubin, Wu-Hausman and overidentification tests
  - **Unit-root tests:** ADF, KPSS and Zivot-Andrews in levels and differences, with the
    order of integration, plus Fisher-type panel unit-root tests (Maddala-Wu, Choi)
  - **ARDL** with an I(2) pre-test, automatic lag selection and a ranking of the best lag
    structures, the Pesaran-Shin-Smith bounds test, long-run coefficients, the
    error-correction term, diagnostics, CUSUM and CUSUM of squares
  - **Panel data:** pooled, fixed effects (entity, time, two-way), random effects, between and
    first differences; clustered, two-way clustered or Driscoll-Kraay errors; a "which model?"
    battery (poolability F, Breusch-Pagan LM, Hausman, Pesaran CD, Wooldridge) with a
    recommendation; side-by-side comparison
  - **VAR** with Granger and block-exogeneity tests, impulse responses, variance
    decomposition, stability roots, forecasts, and Johansen cointegration
  - **Dynamic panel GMM:** Arellano-Bond (difference) and Blundell-Bond (system), one- or
    two-step with Windmeijer errors, collapsed instruments, AR(1)/AR(2), Sargan/Hansen and
    difference-in-Hansen tests (matches Stata's `xtabond2`)
  - **Panel ARDL:** pooled mean group, mean group and dynamic fixed effects with Hausman
    tests, error-correction speeds and half-lives (matches `xtpmg`)
  - **Advanced IV:** Fuller LIML, fixed-effects IV, Cragg-Donald and Kleibergen-Paap weak-
    instrument tests with Stock-Yogo critical values
  - **Causal inference:** difference-in-differences with event studies; staggered DiD by
    Callaway-Sant'Anna, Sun-Abraham and the Goodman-Bacon decomposition (matches `csdid`);
    regression discontinuity with robust bias-corrected inference, density, placebo and
    balance tests (`rdrobust`, `rddensity`); synthetic control with placebo, leave-one-out
    and in-time tests (matches `synth`)
  - **Cointegration and VECM:** Johansen rank, Engle-Granger and Gregory-Hansen tests, VECM
    with long-run relations, adjustment speeds, weak-exogeneity tests, impulse responses and
    forecasts (matches `vec`)
  - **Robust inference:** wild cluster bootstrap for few clusters (as `boottest`), pairs
    bootstrap and randomization inference
  - Quantile regression and ARIMA
- **Report it:** every regression page shows a standardized journal-style table (LaTeX, Word,
  PDF, Excel, HTML, CSV) next to the detailed coefficients, with Python, Stata and R code.
- **Get advice at every step** (rule-based, no AI service needed):
  - a **research-question assistant** that suggests questions your variables can answer and
    checks whether the data can answer yours (rows, units, within-unit variation, length,
    stationarity, a treatment design)
  - a **model advisor** that detects the data structure (cross-section, time series, panel;
    balance, frequency, long or short panel), screens every variable (type, skew, within-unit
    variation, order of integration, 0→1 treatment patterns), then ranks every method for your
    data and question and explains why each fits or does not, with suggested settings
  - on every model page: the advisor's verdict, a plain-language **explanation of each
    diagnostic test** (what it checks, H0, what your result means, what to do), the
    **economic size** of significant effects, and **robustness checks suggested** for your
    data and results
  - a **methodology draft** written from what you actually did (question, sources,
    preparation steps, models and settings, test results, robustness), with a decision log,
    APA references, and Markdown or Word export
- **Optional Claude help:** with an Anthropic API key in the app's secrets
  (`ANTHROPIC_API_KEY`), Claude turns an idea into research questions that use your variables,
  and rewrites the methodology draft as polished prose, using only the facts in the analysis
  record. Only variable names, labels, settings and test results are sent, never the data.

Built with [Streamlit](https://streamlit.io), [statsmodels](https://www.statsmodels.org) and
[linearmodels](https://bashtage.github.io/linearmodels/).

## Run it on your computer

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The site opens at http://localhost:8501.

## Put it online (free)

1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click
   **Create app**, pick the repository, and set the main file to `app.py`.
3. You get a public URL such as `https://econlab.streamlit.app`.

Other hosts that run Python web apps (Render, Railway, Hugging Face Spaces) also work with
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## Where the World Bank data comes from

The World Bank API is often slow and sometimes down, so the site keeps a **snapshot** of the
~45 most-used indicators for every economy in `data/wdi_snapshot.parquet`, along with the
country list and indicator catalog. These load instantly (marked ⚡ on the site). Other
indicators are downloaded live, in parallel, and cached for a day.

A GitHub Action (`.github/workflows/refresh-data.yml`) refreshes the snapshot every Monday
and commits it, and Streamlit Cloud then redeploys automatically. To refresh by hand, run
`python scripts/refresh_data.py`, or click **Run workflow** under the repo's **Actions** tab.
To store more indicators, add their codes to `POPULAR_INDICATORS` in `econlab/worldbank.py`.

The same job stores weekly copies of the popular **FRED** series (`data/fred_snapshot.parquet`),
the ready-made **OECD** series (`data/oecd_snapshot.parquet`; the OECD blocks bursts of
requests, so live downloads are slow and the job paces itself) and the popular **BLS**
series plus state unemployment rates (`data/bls_snapshot.parquet`; this uses about 12 of the
25 requests a day the BLS allows without a key, and with a `BLS_API_KEY` secret it also
stores state participation, employment rates and payroll jobs).

## Design, pictures and video

Every visual on the site is drawn from real World Bank data, so there are no licensing issues:
the hero video (income vs life expectancy for every country, 1970 to today), the card images,
and the logo. They live in `static/`. To regenerate them after a data refresh:

```bash
pip install matplotlib imageio-ffmpeg
python scripts/make_assets.py
```

**Use your own photo in the home-page banner:** add `static/photo_hero.jpg` (or `.png`/`.webp`,
ideally at least 1600 px wide). It appears behind the headline under a navy overlay, so the
text stays readable. Use only photos you own or that are licensed for reuse (for example,
Unsplash or Pexels).

## Project layout

```
app.py              navigation and page setup
views/              one file per page (data, dictionary, clean, explore, each model, publish...)
econlab/
  worldbank.py      World Bank API client (snapshot + live API, indicator metadata)
  imf.py            IMF DataMapper client
  fred.py           FRED client (API key optional)
  oecd.py           OECD Data Explorer (SDMX) client: curated series + any query
  bls.py            BLS client: national series and state panels (key optional)
  bea.py            BEA client: NIPA tables and regional data (key required)
  census.py         Census client: ACS and County Business Patterns (key required)
  usgeo.py          US state FIPS codes and names shared by the US sources
  data.py           the Dataset object, file reading/writing, merging sources, transforms
  dictionary.py     the data dictionary and codebook
  compindex.py      composite indices: checks, PCA / factor / entropy weights, robustness
  describe.py       summary statistics, panel variation, correlations
  cleaning.py       missing values, outliers, filtering, reshaping, dummies
  models.py         OLS, unit roots, ARDL, panel models and their tests
  advanced.py       IV/LIML/GMM, quantile, DiD, VAR, Johansen, ARIMA
  dpanel.py         dynamic panel GMM (Arellano-Bond / Blundell-Bond)
  pardl.py          panel ARDL: PMG, MG, DFE and Hausman tests
  causal.py         regression discontinuity, synthetic control, staggered DiD
  inference.py      VECM, Engle-Granger, Gregory-Hansen, bootstrap, weak-IV tests,
                    Fuller LIML, fixed-effects IV
  codegen.py        the Python replication script
  statar.py         Stata and R versions of the replication code (statar_extra.py: the
                    advanced estimators)
  publish.py        journal-style regression tables and exports
  advisor.py        data-structure profile, model recommendations, robustness plans,
                    research-question suggestions and feasibility checks
  explain.py        what each diagnostic test checks and how to read the result
  methodology.py    methodology draft, decision log and references from the analysis record
  ai.py             optional Claude help (research questions, polished methodology)
  ui.py             shared page helpers and styling
scripts/            refresh_data.py (stored data) and make_assets.py (video, images, logo)
static/             the video, images and logo, served at app/static/
data/               the stored snapshot, country list and indicator catalog
tests/              checks that each estimator recovers known values from simulated data
.streamlit/         theme and server settings
```

## Tests

```bash
pip install pytest
pytest
```

## Data and licence

The EconLab code is under the [MIT License](LICENSE): anyone may use, copy, modify and share
it, including commercially, as long as they keep the copyright notice. It comes without
warranty. The licence covers the code only; the data each source provides keep their own
terms, below.

World Bank data are under [CC BY 4.0](https://datacatalog.worldbank.org/public-licenses):
cite *World Bank, World Development Indicators*. Cite the IMF (*World Economic Outlook*,
via IMF DataMapper), the OECD, FRED (*Federal Reserve Bank of St. Louis*), the BLS, the BEA
and the US Census Bureau when you use their data (the methodology draft writes these
references for you).
Uploaded files stay in the visitor's session and are not saved.

**FRED API key (optional).** Without a key, EconLab uses FRED's public CSV downloads, falling
back to the ALFRED mirror when the main site blocks cloud servers. A free key
([request one](https://fred.stlouisfed.org/docs/api/api_key.html)) adds search, series
descriptions and faster downloads. Set it as `FRED_API_KEY` in the environment, or on
Streamlit Cloud under **App settings → Secrets**:

```toml
FRED_API_KEY = "your key"
```

Visitors can also paste their own key on the Get data page; it stays in their session.

**US agency keys.** All free, all optional for the site as a whole, and pasted the same way:

| Secret | Needed for | Without it | Get one |
|---|---|---|---|
| `BLS_API_KEY` | more BLS downloads | 25 requests a day for everyone, 10 years and 25 series each; the stored copy covers the popular series | [BLS](https://data.bls.gov/registrationEngine/) |
| `BEA_API_KEY` | the BEA tab | the tab asks for a key | [BEA](https://apps.bea.gov/api/signup/) |
| `CENSUS_API_KEY` | the Census tab | the tab asks for a key | [Census](https://api.census.gov/data/key_signup.html) |

The OECD needs no key.

**Anthropic API key (optional).** The research-question assistant's *Ask Claude* tab and the
*Polish with Claude* tab of the methodology draft use Claude (`claude-opus-5-5`). Everything
else is rule-based and works without a key. Get a key at
[platform.claude.com](https://platform.claude.com) and add it under **App settings → Secrets**
(or as the `ANTHROPIC_API_KEY` environment variable when running locally):

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
```

Requests use the account that owns the key and are billed to it. Only variable names and
labels, the data structure, model settings, test results and the draft are sent, never the
data values.

## Publication outputs and replication

The **Publish** page turns results into material for a paper:

- **Regression tables**: click *Add to publication table* under any OLS, IV, quantile,
  panel, dynamic panel, panel ARDL, DiD, staggered DiD, RD, ARDL or ARIMA result, then
  combine the models side by side (like Stata's `esttab` or R's `stargazer`). Export LaTeX
  (booktabs), Word (.docx), PDF, Excel (.xlsx), HTML, Markdown or CSV.
- **Figures**: coefficient plots, event studies, impulse responses, forecasts, quantile
  processes, CUSUM and data plots, in journal sizes, as PDF/SVG (vector) or 300–600 dpi PNG.
- **Replication package**: a zip with the raw data, `analysis.py` (every preparation step
  and model, in the order they were done), pinned requirements, a codebook, a README and all
  outputs. Before download, the app runs the script from scratch and checks that it
  reproduces the results on screen. The package also has `analysis.do` (Stata) and
  `analysis.R` with the same models, using the standard community packages (`xtabond2`,
  `xtpmg`, `csdid`, `rdrobust`, `synth`, `ghansen`; R: `plm`, `fixest`, `did`,
  `rdrobust`, `Synth`, `urca`). The Stata code was run in Stata 18 and reproduces the app's
  estimates (pooled mean group can differ slightly, because `xtpmg` builds its sample
  differently); the R code has not yet been run.

The generated script installs this repository at the exact commit that produced the
results, so `econlab` (the engine in `econlab/`) is pip-installable:

```
pip install "econlab @ git+https://github.com/Joey2627/econ-data-lab"
```
