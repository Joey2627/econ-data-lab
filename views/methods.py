import streamlit as st

from econlab import ui

ui.header("Methods guide", "What each tool does, when to use it, and how to read the output.",
          image="card_ols.png", eyebrow="Reference")

st.markdown(r"""
### Choosing a method

| Your data | Your variables | Use |
|---|---|---|
| Cross-section, or a relationship in levels | any | **OLS** |
| One time series | mix of I(0) and I(1), none I(2) | **ARDL + bounds test** |
| One time series | all I(0) | OLS (with Newey-West errors) or ARDL |
| Many units over time | any | **Panel models** |

Run the **unit-root tests** first: they tell you whether ARDL is appropriate and whether a
regression in levels risks being spurious.

---

### OLS regression
$y_i = \beta_0 + \beta_1 x_{1i} + \dots + \beta_k x_{ki} + \varepsilon_i$

- **Standard errors.** *Robust (HC1)* is a safe default for cross-sections. *HC3* is better in
  small samples. *Newey-West (HAC)* corrects for autocorrelation in time series. *Clustered*
  allows errors to be correlated within each unit, for panel data stacked in OLS.
- **Diagnostics.** Breusch-Pagan (H0: constant variance), Jarque-Bera (H0: normal errors),
  Ramsey RESET (H0: no missing non-linear terms), Durbin-Watson (≈ 2 means no first-order
  autocorrelation) and VIF (above 10 signals multicollinearity).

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
- **Diagnostics.** Ljung-Box (autocorrelation), Jarque-Bera (normality), ARCH (changing
  variance), and CUSUM, where a line staying inside the bands means the coefficients are stable.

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
- **Hausman test.** H0: random effects is consistent. Rejecting favors fixed effects.
- **Standard errors.** *Clustered by entity* is the standard choice. *Driscoll-Kraay* is robust
  to correlation across units, for example common shocks hitting all countries in the same year.

### Data sources
World Bank, *World Development Indicators*, through the public API (CC BY 4.0). Please cite
the World Bank when you use the data. Uploaded files stay in your browser session and are not stored.

### Software
Estimates come from [statsmodels](https://www.statsmodels.org) (OLS, unit-root tests, ARDL/UECM,
bounds test) and [linearmodels](https://bashtage.github.io/linearmodels/) (panel models).
""")
ui.footer()
