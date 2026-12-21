"""What each diagnostic test checks, how to read it, and what to do when it fails.

`guide(name)` finds the entry for a test by its name as EconLab prints it.
`explain(table)` turns a test table (columns Test, Statistic, p-value) into a reading of
each result: what was tested, what the p-value says, and the next step. No Streamlit here.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from econlab.interpret import pval

# pattern (matched against the test name, case-insensitive) -> guide entry.
# reject_good: True when rejecting H0 is the outcome you want (e.g. a stationarity test's
# unit-root null, or instrument relevance).
TESTS: list[tuple[str, dict]] = [
    # --- composite indices ---
    (r"cronbach", {
        "name": "Cronbach's alpha",
        "tests": "Internal consistency: whether the indicators move together, as measures of one "
                 "concept should.",
        "h0": "No formal test; 0.7 or more is the usual standard, 0.6 acceptable for new scales.",
        "if_rejected": "", "if_not": "",
        "rule": "Above 0.7 the indicators hang together well. Below 0.6, check each indicator's "
                "direction and the 'alpha if dropped' column: an indicator that raises alpha "
                "when removed may measure something else.",
        "stat_only": True, "ref": "cronbach_1951"}),
    (r"kaiser-meyer-olkin|\bkmo\b", {
        "name": "Kaiser-Meyer-Olkin measure of sampling adequacy",
        "tests": "Whether the indicators share enough common variation for PCA or factor "
                 "analysis to be meaningful (compares correlations with partial correlations).",
        "h0": "No formal test; Kaiser's scale: 0.9 marvelous, 0.8 meritorious, 0.7 middling, "
              "0.6 mediocre, 0.5 miserable, below 0.5 unacceptable.",
        "if_rejected": "", "if_not": "",
        "rule": "At 0.6 or more PCA and factor weights are reasonable. Below 0.5, use equal "
                "weights, or drop the indicators with the lowest individual KMO.",
        "stat_only": True, "ref": "kaiser_1974"}),
    (r"sphericity", {
        "name": "Bartlett's test of sphericity",
        "tests": "Whether the indicators are correlated at all.",
        "h0": "The correlation matrix is an identity matrix: the indicators are unrelated.",
        "if_rejected": "The indicators are correlated, so combining them (and PCA) makes sense.",
        "if_not": "The indicators look unrelated; one index may not summarize them. Reconsider "
                  "the selection, or report the indicators separately.",
        "ref": "bartlett_1950", "reject_good": True}),
    # --- dynamic panel GMM (checked before the generic Hansen / Sargan entries) ---
    (r"ar\(1\)|arellano-bond.*1", {
        "name": "Arellano-Bond test for AR(1) in first differences",
        "tests": "First-order serial correlation in the differenced residuals.",
        "h0": "No first-order serial correlation in the differenced errors.",
        "if_rejected": "Expected: differencing creates AR(1) by construction. This result is "
                       "not a problem.",
        "if_not": "Unusual but not a problem in itself; the AR(2) test is the one that matters.",
        "rule": "Rejection is expected; read the AR(2) test.",
        "ref": "arellano_bond_1991", "reject_good": True}),
    (r"ar\(2\)|arellano-bond.*2", {
        "name": "Arellano-Bond test for AR(2) in first differences",
        "tests": "Second-order serial correlation in the differenced residuals, which would mean "
                 "the errors in levels are serially correlated.",
        "h0": "No second-order serial correlation: lags 2 and deeper are valid instruments.",
        "if_rejected": "Lag-2 instruments are invalid. Start the instruments at lag 3, or add "
                       "more lags of y to the model.",
        "if_not": "The instruments from lag 2 onwards are valid on this criterion.",
        "ref": "arellano_bond_1991"}),
    (r"difference-in-hansen|diff.*hansen|hansen.*differ|levels? (equation|instruments)", {
        "name": "Difference-in-Hansen test",
        "tests": "Whether the extra instruments of system GMM (lagged differences for the levels "
                 "equation) are valid.",
        "h0": "The additional (levels) instruments are valid.",
        "if_rejected": "The levels instruments look invalid: prefer difference GMM, or restrict "
                       "the levels instruments.",
        "if_not": "System GMM's extra moment conditions are supported.",
        "ref": "roodman_2009"}),
    (r"hansen j test of overid|hansen excluding", {
        "name": "Hansen J test of overidentifying restrictions (GMM)",
        "tests": "Whether the instruments, as a group, are uncorrelated with the errors.",
        "h0": "All instruments are valid.",
        "if_rejected": "Some instruments are invalid: reduce the lags used as instruments, "
                       "collapse them, or rethink which variables are exogenous.",
        "if_not": "No evidence against the instruments. Beware a p-value near 1: with many "
                  "instruments the test is weak (Roodman 2009). Keep instruments below the number "
                  "of units.",
        "ref": "roodman_2009"}),
    # --- panel ARDL ---
    (r"hausman.*(pmg|mg|dfe)|(pmg|mg|dfe).*hausman", {
        "name": "Hausman test (MG vs PMG / DFE)",
        "tests": "Whether the long-run coefficients can be treated as the same for every unit.",
        "h0": "The long-run coefficients are homogeneous: PMG (or DFE) is consistent and "
              "efficient.",
        "if_rejected": "Long-run effects differ across units: report mean group (MG).",
        "if_not": "Pooling the long run is supported: report PMG (or DFE), which is more precise.",
        "ref": "pss_1999"}),
    # --- weak instruments ---
    (r"kleibergen-paap.*lm|underidentif", {
        "name": "Kleibergen-Paap rk LM test (underidentification)",
        "tests": "Whether the instruments are correlated with the endogenous regressors at all "
                 "(the model is identified).",
        "h0": "The equation is underidentified (the instruments are irrelevant).",
        "if_rejected": "The instruments are relevant: the model is identified.",
        "if_not": "The instruments may not identify the model; IV estimates are not meaningful.",
        "ref": "kleibergen_paap_2006", "reject_good": True}),
    (r"kleibergen-paap|cragg-donald|stock-yogo", {
        "name": "Weak-instrument test (Cragg-Donald / Kleibergen-Paap F)",
        "tests": "Whether the instruments are strong enough for IV to be reliable.",
        "h0": "The instruments are weak.",
        "if_rejected": "",
        "if_not": "",
        "rule": "Compare the F statistic with the Stock-Yogo critical value: above it, the bias of "
                "IV relative to OLS (or the size distortion of its tests) is below the chosen "
                "level. Below it, use LIML or Fuller and the Anderson-Rubin test. With robust or "
                "clustered errors read the Kleibergen-Paap F (Stock-Yogo values are then a guide "
                "only).",
        "ref": "stock_yogo_2005", "stat_only": True}),
    # --- regression discontinuity ---
    (r"density|mccrary|manipulation", {
        "name": "Density (manipulation) test at the cutoff",
        "tests": "Whether units bunch just on one side of the cutoff, as if they could choose "
                 "their score.",
        "h0": "The density of the running variable is continuous at the cutoff (no "
              "manipulation).",
        "if_rejected": "Units seem to sort around the cutoff: the RD comparison may be biased. "
                       "Try a donut RD (dropping observations nearest the cutoff).",
        "if_not": "No sign of sorting at the cutoff.",
        "ref": "cattaneo_jansson_ma_2020"}),
    (r"placebo cutoff|balance|covariate.*cutoff", {
        "name": "Placebo / covariate balance test",
        "tests": "Whether there is a jump where none should be: at fake cutoffs, or in variables "
                 "decided before treatment.",
        "h0": "No jump.",
        "if_rejected": "A jump where none should be undermines the RD design (or signals a "
                       "chance result when many placebos are run).",
        "if_not": "As it should be: no jump.",
        "ref": "cattaneo_idrobo_titiunik_2020"}),
    # --- synthetic control ---
    (r"rmspe|permutation|placebo.*(rank|p)", {
        "name": "Permutation (placebo) test for synthetic control",
        "tests": "How unusual the treated unit's post/pre fit ratio is compared with placebo runs "
                 "on every untreated unit.",
        "h0": "The treatment had no effect (the treated unit is like any placebo).",
        "if_rejected": "The treated unit's post-treatment gap is unusually large: evidence of an "
                       "effect.",
        "if_not": "The gap is within what placebos show; the smallest attainable p-value is "
                  "1 / (number of units).",
        "ref": "abadie_2010"}),
    # --- cointegration ---
    (r"engle-granger", {
        "name": "Engle-Granger cointegration test",
        "tests": "Whether the residual of a levels regression of I(1) variables is stationary.",
        "h0": "No cointegration.",
        "if_rejected": "The variables are cointegrated: a long-run relationship exists.",
        "if_not": "No evidence of cointegration: model the variables in differences.",
        "ref": "engle_granger_1987", "reject_good": True}),
    (r"gregory-hansen", {
        "name": "Gregory-Hansen cointegration test with a structural break",
        "tests": "Cointegration allowing a one-time shift in the long-run relationship at an "
                 "unknown date.",
        "h0": "No cointegration.",
        "if_rejected": "Cointegration with a break: the long-run relationship shifted around the "
                       "estimated break date.",
        "if_not": "No cointegration even allowing for a break.",
        "rule": "Reject H0 if the statistic is more negative than the critical value.",
        "ref": "gregory_hansen_1996", "reject_good": True}),
    (r"weak exogeneity|alpha.*= 0|adjustment.*zero", {
        "name": "Weak exogeneity test",
        "tests": "Whether a variable adjusts to the long-run relationship (its adjustment "
                 "coefficient).",
        "h0": "The variable is weakly exogenous: it does not adjust to deviations from the long "
              "run.",
        "if_rejected": "The variable adjusts back towards the long-run relationship.",
        "if_not": "The variable drives the long run but does not respond to it.",
        "ref": "johansen_1991"}),
    # --- bootstrap ---
    (r"wild.*bootstrap|bootstrap", {
        "name": "Wild cluster bootstrap test",
        "tests": "Whether a coefficient is zero, with p-values that stay accurate when there are "
                 "few clusters.",
        "h0": "The coefficient is zero.",
        "if_rejected": "The coefficient is significant even with few-cluster-robust inference.",
        "if_not": "Once the small number of clusters is accounted for, the coefficient is not "
                  "significant.",
        "ref": "cgm_2008"}),
    (r"randomi[sz]ation", {
        "name": "Randomization inference",
        "tests": "How often a random reassignment of treatment gives an estimate as large as the "
                 "one found.",
        "h0": "Treatment had no effect on any unit (sharp null).",
        "if_rejected": "The estimated effect is larger than almost all placebo assignments.",
        "if_not": "Placebo assignments often give effects this large.",
        "ref": "young_2019"}),
    (r"breusch-pagan lm|random effects\)", {
        "name": "Breusch-Pagan LM test for random effects",
        "tests": "Whether there are unit-specific effects at all (the variance of the unit effect "
                 "is zero).",
        "h0": "No unit effects: pooled OLS is adequate.",
        "if_rejected": "Units differ systematically: use random or fixed effects, not pooled OLS.",
        "if_not": "Pooled OLS is acceptable on this criterion.",
        "ref": "breusch_pagan_1980"}),
    (r"breusch-pagan|heteroskedasticity\)$", {
        "name": "Breusch-Pagan test",
        "tests": "Whether the variance of the errors changes with the explanatory variables "
                 "(heteroskedasticity).",
        "h0": "The errors have constant variance (homoskedasticity).",
        "if_rejected": "Classical standard errors are wrong; use robust (HC1/HC3) or clustered "
                       "errors. The coefficients themselves are still unbiased.",
        "if_not": "No evidence of heteroskedasticity; robust errors are still a safe default.",
        "ref": "breusch_pagan_1979"}),
    (r"white", {
        "name": "White test",
        "tests": "Heteroskedasticity of any form, including non-linear and interaction terms.",
        "h0": "The errors have constant variance.",
        "if_rejected": "Use robust standard errors. A rejection can also signal a missing "
                       "non-linear term.",
        "if_not": "No evidence of heteroskedasticity.",
        "ref": "white_1980"}),
    (r"ramsey|reset", {
        "name": "Ramsey RESET test",
        "tests": "Whether powers of the fitted values add explanatory power, i.e. whether the "
                 "functional form is wrong.",
        "h0": "The linear functional form is adequate.",
        "if_rejected": "Try logs, squared terms or interactions; an omitted variable can also "
                       "cause a rejection.",
        "if_not": "No evidence of a misspecified functional form.",
        "ref": "ramsey_1969"}),
    (r"jarque", {
        "name": "Jarque-Bera test",
        "tests": "Whether the residuals are normally distributed (skewness and kurtosis).",
        "h0": "The residuals are normal.",
        "if_rejected": "In large samples this hardly matters, because inference relies on "
                       "large-sample theory. In small samples, treat p-values with care and look "
                       "for outliers.",
        "if_not": "No evidence against normality.",
        "ref": "jarque_bera_1980"}),
    (r"durbin-watson", {
        "name": "Durbin-Watson statistic",
        "tests": "First-order autocorrelation in the residuals. About 2 means none; well below 2 "
                 "means positive autocorrelation.",
        "h0": "No first-order autocorrelation.",
        "if_rejected": "Use Newey-West (HAC) errors, or add lags of y and x.",
        "if_not": "",
        "stat_only": True,
        "ref": "durbin_watson_1950"}),
    (r"breusch-godfrey", {
        "name": "Breusch-Godfrey LM test",
        "tests": "Autocorrelation in the residuals up to several lags (valid with lagged y, "
                 "unlike Durbin-Watson).",
        "h0": "No serial correlation up to the lag tested.",
        "if_rejected": "Standard errors are too small: use Newey-West (HAC) errors, or add lags "
                       "to model the dynamics.",
        "if_not": "No evidence of serial correlation.",
        "ref": "breusch_1978"}),
    (r"ljung-box|portmanteau", {
        "name": "Ljung-Box / portmanteau test",
        "tests": "Whether the residuals are white noise, jointly over several lags.",
        "h0": "The residuals are not autocorrelated (white noise).",
        "if_rejected": "The model leaves predictable dynamics in the residuals: add lags or "
                       "change the (p, q) order.",
        "if_not": "The residuals look like white noise, as a good time-series model requires.",
        "ref": "ljung_box_1978"}),
    (r"wooldridge \(serial", {
        "name": "Wooldridge test for serial correlation in panel data",
        "tests": "First-order serial correlation in the idiosyncratic errors of a panel model.",
        "h0": "No first-order serial correlation.",
        "if_rejected": "Cluster standard errors by unit (they allow any correlation within a "
                       "unit over time).",
        "if_not": "No evidence of serial correlation.",
        "ref": "wooldridge_2010"}),
    (r"pesaran cd", {
        "name": "Pesaran CD test",
        "tests": "Whether the errors of different units are correlated in the same period (common "
                 "shocks, spillovers).",
        "h0": "No cross-sectional dependence.",
        "if_rejected": "Use Driscoll-Kraay errors or time fixed effects; clustered errors by unit "
                       "do not fix cross-sectional dependence.",
        "if_not": "No evidence of cross-sectional dependence.",
        "ref": "pesaran_cd"}),
    (r"hausman \(fe|^hausman", {
        "name": "Hausman test",
        "tests": "Whether fixed and random effects estimates differ systematically, i.e. whether "
                 "the unit effects are correlated with the regressors.",
        "h0": "Random effects is consistent (and efficient).",
        "if_rejected": "Use fixed effects: random effects is biased here.",
        "if_not": "Random effects is acceptable and more efficient than fixed effects.",
        "ref": "hausman_1978"}),
    (r"poolability|unit effects = 0", {
        "name": "F test for unit effects (poolability)",
        "tests": "Whether the unit fixed effects are jointly zero.",
        "h0": "All unit effects are zero: pooled OLS is adequate.",
        "if_rejected": "Units differ: use fixed effects rather than pooled OLS.",
        "if_not": "Pooled OLS is acceptable on this criterion.",
        "ref": "baltagi_2021"}),
    (r"wu-hausman|c statistic", {
        "name": "Wu-Hausman / C test of endogeneity",
        "tests": "Whether the variables treated as endogenous really are, by comparing OLS and IV.",
        "h0": "The regressors are exogenous: OLS is consistent.",
        "if_rejected": "x is endogenous: OLS is biased and IV is needed.",
        "if_not": "No evidence of endogeneity: OLS is consistent and more precise than IV.",
        "ref": "hausman_1978"}),
    (r"anderson-rubin", {
        "name": "Anderson-Rubin test",
        "tests": "Whether the endogenous regressors affect y, in a way that stays valid even when "
                 "the instruments are weak.",
        "h0": "The endogenous regressors have no effect on y.",
        "if_rejected": "There is an effect, whatever the strength of the instruments.",
        "if_not": "The data do not show an effect once weak instruments are allowed for.",
        "ref": "anderson_rubin_1949", "reject_good": True}),
    (r"sargan|overid|hansen j", {
        "name": "Overidentification test (Sargan / Hansen J)",
        "tests": "With more instruments than endogenous variables: whether the instruments agree "
                 "with each other (all valid).",
        "h0": "All instruments are valid (exogenous).",
        "if_rejected": "At least one instrument is invalid: re-think the instruments. The test "
                       "cannot tell which one.",
        "if_not": "No evidence against the instruments, though the test has low power and "
                  "cannot prove validity.",
        "ref": "hansen_1982"}),
    (r"first-stage f|weak instrument", {
        "name": "First-stage F statistic",
        "tests": "Whether the instruments predict the endogenous variable strongly enough.",
        "h0": "The instruments are irrelevant.",
        "if_rejected": "",
        "if_not": "",
        "rule": "F above 10 is the usual rule of thumb (Stock and Yogo 2005); below it IV is "
                "biased towards OLS and its p-values are unreliable: rely on Anderson-Rubin.",
        "ref": "stock_yogo_2005", "reject_good": True}),
    (r"^adf|dickey", {
        "name": "Augmented Dickey-Fuller test",
        "tests": "Whether a series has a unit root (is non-stationary).",
        "h0": "The series has a unit root.",
        "if_rejected": "The series is stationary (I(0)): use it in levels.",
        "if_not": "Cannot reject a unit root: test the first difference; if that is stationary "
                  "the series is I(1).",
        "ref": "dickey_fuller_1979", "reject_good": True}),
    (r"kpss", {
        "name": "KPSS test",
        "tests": "Stationarity, with the null and alternative the other way round from ADF.",
        "h0": "The series is stationary.",
        "if_rejected": "The series is non-stationary. If ADF also cannot reject a unit root, the "
                       "evidence agrees.",
        "if_not": "No evidence against stationarity.",
        "ref": "kpss_1992"}),
    (r"zivot", {
        "name": "Zivot-Andrews test",
        "tests": "A unit root against stationarity with one structural break at an unknown date.",
        "h0": "Unit root (no break).",
        "if_rejected": "The series is stationary around a break: ADF may have mistaken the break "
                       "for a unit root.",
        "if_not": "A unit root even allowing for a break.",
        "ref": "zivot_andrews_1992", "reject_good": True}),
    (r"bounds", {
        "name": "Bounds test (Pesaran, Shin and Smith)",
        "tests": "Whether the variables have a long-run (cointegrating) relationship, valid for "
                 "any mix of I(0) and I(1) variables.",
        "h0": "No long-run relationship.",
        "if_rejected": "",
        "if_not": "",
        "rule": "F above the upper bound: a long-run relationship. Below the lower bound: none. "
                "In between: inconclusive, so check the orders of integration.",
        "ref": "pss_2001"}),
    (r"johansen|trace|max-eigen", {
        "name": "Johansen test",
        "tests": "How many cointegrating relationships link a set of I(1) variables.",
        "h0": "At most r cointegrating relationships (tested for r = 0, 1, …).",
        "if_rejected": "",
        "if_not": "",
        "rule": "Read from the top: the first row that is not rejected gives the number of "
                "relationships.",
        "ref": "johansen_1991"}),
    (r"granger", {
        "name": "Granger causality test",
        "tests": "Whether past values of x improve the prediction of y beyond y's own past.",
        "h0": "x does not Granger-cause y.",
        "if_rejected": "x helps predict y. This is predictive precedence, not proof of causation.",
        "if_not": "Past x adds no predictive information about y.",
        "ref": "granger_1969"}),
    (r"pre-trend|parallel|pre-treatment", {
        "name": "Joint pre-trend test",
        "tests": "Whether treated and control units already diverged before treatment.",
        "h0": "No differences before treatment (parallel pre-trends).",
        "if_rejected": "Parallel trends look violated: the DiD estimate may be biased. Consider "
                       "controls, unit-specific trends or another comparison group.",
        "if_not": "No evidence against parallel trends (which supports, but cannot prove, the "
                  "DiD assumption).",
        "ref": "roth_2023"}),
    (r"cusum", {
        "name": "CUSUM / CUSUM of squares",
        "tests": "Whether the coefficients (CUSUM) or the error variance (CUSUMSQ) stay stable.",
        "h0": "Stable parameters.",
        "if_rejected": "",
        "if_not": "",
        "rule": "A line leaving the 5% bands signals a structural break; estimate sub-periods "
                "or add a break dummy.",
        "ref": "brown_durbin_evans_1975"}),
]


def guide(name: str) -> dict | None:
    """The guide entry for a test name as EconLab prints it."""
    n = str(name).lower()
    for pat, g in TESTS:
        if re.search(pat, n):
            return g
    return None


def reading(name: str, stat: float, p: float, alpha: float = 0.05) -> str:
    """What this particular result says."""
    g = guide(name)
    if g is None:
        return ""
    if g.get("stat_only") or p is None or not np.isfinite(p):
        if "durbin" in str(name).lower() and stat is not None and np.isfinite(stat):
            if stat < 1.5:
                return f"DW = {stat:.2f}, well below 2: positive autocorrelation. {g['if_rejected']}"
            if stat > 2.5:
                return f"DW = {stat:.2f}, well above 2: negative autocorrelation. {g['if_rejected']}"
            return f"DW = {stat:.2f}, close to 2: no sign of first-order autocorrelation."
        if g.get("rule"):
            return g["rule"]
        return (f"If p < {alpha}, reject H0: {g['if_rejected']}"
                + (f" Otherwise: {g['if_not']}" if g["if_not"] else ""))
    if p < alpha:
        return f"**Rejected** ({pval(p)} < {alpha}). " + (g["if_rejected"] or g.get("rule", ""))
    return f"**Not rejected** ({pval(p)} ≥ {alpha}). " + (g["if_not"] or g.get("rule", ""))


def explain(table: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """One row per test in `table`: what it tests, H0, and what this result means."""
    rows = []
    if table is None or len(table) == 0 or "Test" not in table.columns:
        return pd.DataFrame(columns=["Test", "What it checks", "Null hypothesis (H0)",
                                     "Your result"])
    for _, r in table.iterrows():
        g = guide(r["Test"])
        if g is None:
            continue
        stat = r.get("Statistic", np.nan)
        p = r.get("p-value", np.nan)
        try:
            stat, p = float(stat), float(p)
        except (TypeError, ValueError):
            stat, p = np.nan, np.nan
        rows.append({"Test": r["Test"], "What it checks": g["tests"],
                     "Null hypothesis (H0)": g["h0"],
                     "Your result": reading(r["Test"], stat, p, alpha)})
    return pd.DataFrame(rows)
