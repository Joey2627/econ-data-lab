import streamlit as st

from econlab import ui

ui.header("Methods guide", "What each tool does, when to use it, and how to read the output.",
          image="card_ols.png", eyebrow="Reference")

st.markdown(r"""
### Choosing a method

| Your question | Use |
|---|---|
| How is y related to x (cross-section, or levels)? | **OLS** |
| x is endogenous (reverse causality, omitted variables) and you have an instrument | **IV / 2SLS** |
| Does the effect differ for low vs high values of y? | **Quantile regression** |
| Many units over time, with unobserved unit differences | **Panel models** |
| y depends on its own past, many units, few periods | **Dynamic panel GMM** |
| Long-run relationship in a panel with many periods | **Panel ARDL (PMG / MG / DFE)** |
| What did a policy or shock do to the units it hit? | **Difference-in-differences** |
| ... and treatment starts in different years | **Staggered DiD (Callaway-Sant'Anna)** |
| Treatment depends on a score crossing a cutoff | **Regression discontinuity** |
| One (or a few) treated units, many untreated | **Synthetic control** |
| Long-run relationship, mix of I(0) and I(1) variables | **ARDL + bounds test** |
| Several series that drive each other | **VAR, Granger causality, Johansen** |
| Several I(1) series tied together in the long run | **Cointegration and VECM** |
| Forecast one series from its own past | **ARIMA** |

Not sure? The **Model advisor** (under Research) reads your data's structure and variables
and ranks these methods for your data and question, with the reasons. Every model page also
shows its verdict at the top, explains each diagnostic test next to its result, and suggests
robustness checks in the credibility card.

Before modelling, **describe the data** (Explore: summary statistics, distributions,
correlations) and **check it** (Clean data: missing values and outliers). Then run the
**unit-root tests**: they tell you whether ARDL is appropriate and whether a regression in
levels risks being spurious.

Every regression page shows the result twice: as a **standard table** (journal layout:
coefficients with stars, standard errors, t-statistics or 95% intervals in parentheses,
fixed-effect rows, N and fit; export to LaTeX, Word, PDF, Excel, HTML or CSV) and as a **detailed table**
(coefficient, standard error, t or z, p-value and 95% confidence interval).

---

### OLS regression
$y_i = \beta_0 + \beta_1 x_{1i} + \dots + \beta_k x_{ki} + \varepsilon_i$

- **Standard errors.** *Robust (HC1)* is a safe default for cross-sections. *HC3* is better in
  small samples. *Newey-West (HAC)* corrects for autocorrelation in time series. *Clustered*
  allows errors to be correlated within each unit, for panel data stacked in OLS.
- **Diagnostics.** Breusch-Pagan (H0: constant variance), Jarque-Bera (H0: normal errors),
  White (H0: constant variance, general form), Ramsey RESET (H0: no missing non-linear terms),
  Durbin-Watson (≈ 2 means no first-order autocorrelation), Breusch-Godfrey (H0: no serial
  correlation up to several lags; for a single time series) and VIF (above 10 signals
  multicollinearity).
- **Influential observations.** Cook's distance (above 4/n), leverage (above 2k/n) and
  studentized residuals (|r| > 3) find the rows that drive the estimates. Check them for data
  errors and re-run without them as a robustness check.
- **Standardized coefficients** (beta: effect of a 1-SD change in x, in SDs of y) compare
  variables in different units; **elasticities at the means** give the % change in y for a 1%
  change in x.

### Unit-root tests
- **ADF** (Augmented Dickey-Fuller). H0: unit root. Reject, i.e. a small p-value, means stationary.
- **KPSS.** H0: stationary. Reject means non-stationary. Using it next to ADF is a good cross-check.
- **Zivot-Andrews.** Like ADF, but allows one structural break (a crisis, a policy change)
  that can otherwise make a stationary series look like it has a unit root.
- **Order of integration.** A series is I(0) if it is stationary in levels and I(1) if it is
  stationary after one difference.
- **Panel unit root (Fisher-type).** Runs an ADF test for each unit and combines the p-values:
  Maddala-Wu $P = -2\sum \ln p_i \sim \chi^2_{2N}$, Choi $Z = \sum \Phi^{-1}(p_i)/\sqrt N$.
  H0: every unit has a unit root. Works with unbalanced panels; assumes the units are independent.
- **Deterministic terms.** Use *constant and trend* for trending series such as GDP, and
  *constant* for series that move around a level, such as growth rates or inflation.

### ARDL and the bounds test
ARDL($p, q_1, \dots, q_k$): $y_t = c + \sum_{i=1}^{p}\phi_i y_{t-i} + \sum_j \sum_{l=0}^{q_j}\beta_{j,l}\,x_{j,t-l} + \varepsilon_t$

Rewritten in error-correction form:
$\Delta y_t = c + \alpha\,(y_{t-1} - \theta' x_{t-1}) + \text{short-run terms} + \varepsilon_t$

- **Bounds test** (Pesaran, Shin & Smith 2001). H0: no long-run relationship. Compare the
  F statistic to two bounds: below the I(0) bound means no cointegration, above the I(1) bound
  means cointegration, and in between is inconclusive. It works whether the regressors are I(0),
  I(1) or a mix, but **not I(2)**.
- **Cases.** Case 3 (unrestricted constant, no trend) is the usual choice. Use case 5 when the
  variables trend. Cases 2 and 4 restrict the constant or the trend to the long-run relationship.
- **Long-run coefficients** $\theta$: the effect of a permanent change in x on y once all
  adjustment has happened.
- **Error-correction term** $\alpha$: the speed of adjustment. It should be negative and
  significant. For example, −0.4 means 40% of any gap from the long-run path closes each period.
- **Pre-test.** ADF tests on the first differences confirm that no variable is I(2).
- **Lag selection.** The page ranks the best lag structures by the information criterion;
  models within about 2 points of the best are about as good, so check that the long run
  does not depend on the choice.
- **Diagnostics.** Ljung-Box (autocorrelation), Jarque-Bera (normality), ARCH (changing
  variance), CUSUM (stable coefficients) and CUSUM of squares (stable variance): a line
  staying inside the bands means no structural break.

### Panel data
$y_{it} = \alpha_i + \lambda_t + \beta' x_{it} + \varepsilon_{it}$

- **Pooled OLS** ignores unit differences ($\alpha_i = \alpha$).
- **Fixed effects** give each unit its own intercept $\alpha_i$, which removes anything constant
  within a unit (geography, institutions). **Two-way** fixed effects add period effects
  $\lambda_t$ (global shocks).
- **Random effects** treat $\alpha_i$ as random and uncorrelated with x. This is more efficient,
  but biased if that assumption fails.
- **Between** regresses unit averages on each other; **first differences** removes $\alpha_i$
  by differencing.
- **Which model? (tests).**
  *F test of poolability* and *Breusch-Pagan LM* (H0: no unit effects): rejecting rules out
  pooled OLS. *Hausman* (H0: random effects is consistent): rejecting favors fixed effects.
  *Pesaran CD* (H0: no cross-sectional dependence): rejecting calls for Driscoll-Kraay
  errors or time effects. *Wooldridge* (H0: no serial correlation): rejecting makes
  clustering by unit essential.
- **Standard errors.** *Clustered by entity* is the standard choice. *Driscoll-Kraay* is robust
  to correlation across units, for example common shocks hitting all countries in the same year.

### IV / 2SLS, LIML and GMM
When a regressor is correlated with the error (reverse causality, omitted variables,
measurement error), OLS is biased. An **instrument** Z must (1) move the endogenous x
(*relevance*), and (2) affect y only through x (*exclusion*).
- **Estimators.** *2SLS* is the standard. *LIML* has less bias when instruments are weak or
  many. *Efficient GMM* weights the instruments optimally under heteroskedasticity (it only
  differs from 2SLS when there are more instruments than endogenous regressors).
- **First-stage F** below 10 signals weak instruments, and then 2SLS is unreliable. The page
  also shows each instrument's first-stage coefficient: check its sign makes sense.
- **Anderson-Rubin** H0: the endogenous regressors have no effect. Unlike the t-test, it stays
  valid with weak instruments.
- **Wu-Hausman** (C statistic for GMM) H0: x is exogenous. Rejecting means OLS is
  inconsistent, so use IV.
- **Sargan / Wooldridge / Hansen J** (only with more instruments than endogenous regressors).
  H0: all instruments are valid. Relevance can be tested; exclusion must be argued from
  economics.
- **Weak-instrument tests.** The Cragg-Donald Wald F (iid errors) and Kleibergen-Paap rk Wald
  F (robust or clustered errors) are compared with the **Stock-Yogo** critical values: above
  the 10% maximal-bias value, instruments are strong enough. The Kleibergen-Paap rk LM test
  (H0: the model is underidentified) should reject.
- **Fuller LIML** (α = 1 is nearly unbiased, α = 4 minimises mean squared error) is a good
  choice when instruments are weak.
- **Fixed-effects IV** removes everything constant about each unit before instrumenting (as
  Stata's `xtivreg, fe`), optionally with period dummies.

### Dynamic panel GMM (Arellano-Bond / Blundell-Bond)
$y_{it} = \rho\, y_{i,t-1} + \beta' x_{it} + \mu_i + \varepsilon_{it}$
With a lagged dependent variable and unit effects, fixed effects is biased when T is small
(Nickell 1981). **Difference GMM** (Arellano-Bond 1991) first-differences out $\mu_i$ and uses
lags 2 and deeper of y as instruments; **system GMM** (Blundell-Bond 1998) adds the levels
equation, which helps when y is persistent. Results match Stata's `xtabond2`.
- **Two-step** estimates use the Windmeijer (2005) corrected standard errors.
- **AR(2) test** in first differences should *not* reject (AR(1) usually does).
- **Hansen J** should not reject, but a p-value near 1 is a warning sign of too many
  instruments; keep the instrument count below the number of units (Roodman 2009).
  *Collapse* the instruments to keep the count down.
- **Bond's bounds**: the GMM coefficient on lagged y should lie between the fixed-effects
  (biased down) and OLS (biased up) estimates.

### Panel ARDL (PMG, MG and DFE)
For panels with many periods (T of 20 or more). Each unit has its own short-run dynamics and
speed of adjustment. **Pooled mean group** (Pesaran, Shin and Smith 1999) restricts the
long-run coefficients to be equal across units; **mean group** lets everything differ and
averages; **dynamic fixed effects** pools everything but the intercept. Hausman tests choose
between them (H0: the restriction is valid, so the more efficient estimator is preferred).
The **error-correction term** must be negative and significant for a long-run relationship;
its size gives the share of a gap closed each period, and the half-life. Matches Stata's `xtpmg`.

### Quantile regression
Estimates the effect of x on the q-th quantile of y (Koenker & Bassett 1978). If coefficients
differ across quantiles, x matters more for some parts of the distribution, for example
remittances helping the poorest households most. It is robust to outliers in y.

### Difference-in-differences
$\delta = (\bar y_{T,after} - \bar y_{T,before}) - (\bar y_{C,after} - \bar y_{C,before})$
- **Classic 2×2**: $y = a + b\,treated + c\,post + \delta\,(treated \times post)$.
- **Two-way fixed effects**: unit and period effects plus the treatment dummy $D_{it}$, which
  allows treatment to start at different times.
- **Key assumption: parallel trends.** Without treatment, both groups would have moved alike.
  Check the trends chart, and check that the event-study coefficients before treatment are near
  zero (their joint test should not reject).
- With staggered timing and effects that change over time, two-way FE can be biased (Goodman-Bacon 2021);
  use the event study to judge.
- Standard errors are clustered by unit.
- **Few clusters?** With under about 30 units, clustered standard errors are too small. The
  *Bootstrap* box on the OLS, panel and DiD pages runs the **wild cluster bootstrap**
  (restricted, Rademacher or Webb weights, as Stata's `boottest`), a pairs bootstrap, and
  **randomization inference**, which re-assigns treatment across units many times.

### Staggered difference-in-differences
When units are treated in different years, two-way FE compares newly treated units with
units treated earlier, which is biased if effects change over time. The **Goodman-Bacon
decomposition** shows how much weight those "forbidden" comparisons get.
**Callaway and Sant'Anna (2021)** estimate a separate effect for each group (by start year)
and period, using never-treated (or not-yet-treated) units as controls, then aggregate them
into an overall effect, an event study and effects by group and by period. **Sun and Abraham
(2021)** give an interaction-weighted event study. Matches Stata's `csdid` and R's `did`.

### Regression discontinuity
When treatment depends on a score crossing a cutoff, units just above and just below are
alike, so the jump in y at the cutoff is the effect. EconLab fits local polynomials with an
optimal bandwidth and robust bias-corrected inference (Calonico, Cattaneo and Titiunik 2014),
as Stata's `rdrobust`.
- **Density test** (Cattaneo, Jansson and Ma 2020): H0: no bunching at the cutoff. Rejecting
  suggests units manipulated the score.
- **Placebo cutoffs** and **covariate balance** at the cutoff should show no jumps.
- **Bandwidth sensitivity**: the estimate should not depend much on the bandwidth.
- **Fuzzy RD**: when crossing the cutoff only raises the chance of treatment.

### Synthetic control
For one treated unit (a country after a reform) and many untreated ones. A weighted average
of donor units that tracks the treated unit before treatment stands in for what would have
happened without it (Abadie, Diamond and Hainmueller 2010). The gap after treatment is the
effect.
- **Placebo tests** apply the method to every donor; the p-value is the treated unit's rank
  in post/pre RMSPE ratios.
- **Leave-one-out** drops each donor with positive weight; **in-time placebos** pretend
  treatment started earlier.
- A poor pre-treatment fit (large pre-RMSPE) makes the result unreliable.

### VAR, Granger causality and Johansen
A VAR models each variable on lags of itself and of every other variable.
- Use **stationary** series (differences or growth rates if they are I(1)), unless the
  Johansen test finds cointegration.
- **Granger causality**: x "Granger-causes" y if past x helps predict y beyond y's own past.
  That is predictive, not structural, causality.
- **Impulse responses** trace the effect of a one-standard-deviation shock over time. They use a
  Cholesky ordering, so variables picked first can affect later ones immediately, but not vice versa.
- **Variance decomposition**: the share of each variable's forecast uncertainty due to each shock.
- **Block exogeneity**: a Wald test that all other variables together help predict one.
- **Stability**: every root of the companion matrix must lie inside the unit circle, or
  shocks never die out.
- **Forecasts** with 95% intervals from the estimated VAR.
- **Johansen** (trace and max-eigenvalue): the number of cointegrating relationships among
  I(1) variables. Rank 0 means none, so use a VAR in differences.

### Cointegration and VECM
When I(1) series share a long-run relationship, a **vector error-correction model** keeps it:
$\Delta y_t = \alpha \beta' y_{t-1} + \sum \Gamma_j \Delta y_{t-j} + \varepsilon_t$.
- **β** holds the long-run (cointegrating) relationships, normalised on the first variable.
- **α** is the speed of adjustment: how fast each variable moves back toward equilibrium.
- **Weak exogeneity** (H0: α = 0 for a variable): that variable does not adjust, it drives
  the system.
- **Engle-Granger** tests cointegration from the residuals of a levels regression;
  **Gregory-Hansen** allows one structural break in the relationship.
- Rank, lags, impulse responses, forecasts and residual diagnostics match Stata's `vec`.

### ARIMA forecasting
ARIMA(p, d, q): p autoregressive lags, d differences, q moving-average terms. Automatic mode
picks d with ADF tests and (p, q) by lowest AIC. Good residuals look like white noise: the
Ljung-Box test should not reject. Forecast bands widen with the horizon. Forecasts assume the
past pattern continues, so they say nothing about structural breaks.

### Describing the data
- **Summary statistics**: N, mean, SD, percentiles, skewness, excess kurtosis, coefficient of
  variation and a Jarque-Bera normality test, on all available rows or on the common sample
  a regression would use; by group; exportable to LaTeX.
- **Panel variation** (like Stata's `xtsum`): overall, *between* (spread of unit means) and
  *within* (spread over time inside units) standard deviations. Fixed effects use only the
  within part.
- **Correlations**: Pearson, Spearman or Kendall, with p-values, stars and N; pairwise or
  listwise; optionally *within units* (demeaned), the variation fixed effects use.

### Data cleaning
- **Missing-value analysis**: how many rows a regression would keep (listwise deletion),
  where gaps fall over time, the most common missing patterns, and whether rows with a gap
  differ from complete rows (Welch t-tests). If they do, the data are not missing
  completely at random and dropping rows can bias results.
- **Missing values**: interpolation fills gaps between known values only; carry-forward and
  backward and mean or median fills are done within each unit, so countries never borrow from
  each other. Filling changes your data, so report it.
- **Outliers**: IQR rule (outside Q1 − k·IQR or Q3 + k·IQR, with k = 1.5 as standard),
  z-score (|z| > 3), modified z-score (median and MAD, |z| > 3.5; not distorted by the
  outliers themselves), percentiles, and a Hampel filter for sudden jumps within a series.
  *Mahalanobis distance* finds rows that are unusual as a combination of variables. Scan all
  variables at once, then flag, winsorize, set to missing or drop.
  Winsorizing clips extremes at chosen percentiles instead of deleting them.
- **Balancing** keeps only units observed in every period, which some estimators and tests need.
- **Dummies**: unit or year dummies, period dummies (e.g. a crisis), and threshold dummies.
  Leaving one category out avoids the dummy-variable trap.

### Data sources
- **World Bank**, *World Development Indicators* (CC BY 4.0), with each indicator's
  definition and original source in the data dictionary.
- **IMF DataMapper**: World Economic Outlook and other IMF datasets, including IMF
  projections (flagged in the dictionary).
- **FRED** (Federal Reserve Bank of St. Louis): US and global macro and financial series,
  aggregated to annual, quarterly or monthly data. A free API key adds search and descriptions.
- **OECD Data Explorer**: 22 ready-made annual series (real GDP per capita, GDP per hour
  worked, productivity and unit-labour-cost growth, hours, unemployment, employment and
  participation rates, average and minimum wages, Gini, poverty, P90/P10 and
  Palma ratios, tax revenue, social and health spending, inflation) for OECD members and
  partners, from a weekly copy or live; or any Data Explorer query, pasted as its Developer
  API URL (each combination of the filters that vary becomes a variable; sub-annual data are
  averaged to years). Where a dataset has several versions of a value (seasonally adjusted or
  not, two income definitions), one is chosen by a fixed preference and noted.
- **BLS** (US Bureau of Labor Statistics): national series (unemployment, payrolls, earnings,
  CPI, PPI, employment cost index, productivity, job openings) aggregated like FRED, and
  state panels (unemployment, participation, employment, payroll jobs, earnings) as annual
  averages of the monthly figures. A past year with a missing month is averaged over the
  months available (October 2025 was not collected during the federal shutdown); the current
  year appears once complete. A free key raises the daily allowance from 25 to 500 requests.
- **BEA** (US Bureau of Economic Analysis, free key): any NIPA table (pick the lines; annual,
  quarterly or monthly) and regional tables of personal income and GDP by state or county.
- **US Census Bureau** (free key): American Community Survey indicators by state or county
  (income, poverty, Gini, unemployment, education, foreign-born share, housing), computed from
  the underlying counts, plus any ACS variable by code. 5-year estimates overlap (2022 covers
  2018-2022), so consecutive years are not independent. County Business Patterns give
  establishments, employment and payroll for all industries.
- **Your files**: CSV, Excel (pick the sheet) or Stata (variable and value labels are kept).

Sources can be combined: new variables are matched by country (ISO3 code) and year, US
states and counties by FIPS code and year, and series without countries or states (such as
US interest rates or oil prices) by year. Please cite every
source you use. Uploaded files stay in your browser session and are not stored.

### Composite index builder
Combines several indicators into one index (financial development, governance, remittance
exposure...), following the OECD/JRC *Handbook on Constructing Composite Indicators* (Nardo et
al. 2008).
- **Direction.** Flip indicators where higher is worse, so higher always means more of the concept.
- **Checks.** Cronbach's alpha (0.7 or more: the indicators hang together), the
  Kaiser-Meyer-Olkin measure (0.6 or more: PCA is reasonable) and Bartlett's test of sphericity
  (should reject: the indicators are correlated). Same as Stata's `alpha, std`, `estat kmo`.
- **Normalization.** z-scores, min-max (0-100) or percentile ranks, pooled over all periods so
  the index is comparable over time.
- **Weights.** Equal; the first principal component; components with eigenvalue above 1 after
  varimax rotation (Nicoletti, Scarpetta and Boylaud 2000); principal-factor analysis; entropy;
  or your own. PCA results match Stata's `pca` and `factor, pf`.
- **Aggregation.** Arithmetic mean, or geometric mean, which limits how much a high score on one
  indicator can make up for a low score on another (as the Human Development Index).
- **Robustness.** The index is rebuilt under every combination of choices and without each
  indicator; the rank-uncertainty chart shows how far each unit's rank moves.
- **Use it.** *Add to dataset* saves the index as a new variable for any model, and the
  methodology draft describes how it was built.

### Data dictionary
One row per variable: label, description, unit, source, notes, type, coverage and range.
Edit labels and descriptions, then export a codebook (Excel, CSV, Markdown or printable HTML)
for a paper's data appendix.

### Software
Estimates come from [statsmodels](https://www.statsmodels.org) (OLS, unit-root tests, ARDL/UECM,
bounds test, VAR, VECM, ARIMA), [linearmodels](https://bashtage.github.io/linearmodels/) (panel
models, IV, LIML and GMM) and [rdrobust / rddensity](https://rdpackages.github.io) (regression
discontinuity). Dynamic panel GMM, panel ARDL, Callaway-Sant'Anna, synthetic control, the wild
cluster bootstrap and the Gregory-Hansen test are EconLab's own code, checked against Stata 18
(`xtabond2`, `xtpmg`, `csdid`, `synth`, `boottest`, `ghansen`) on published datasets.
""")
ui.footer()
