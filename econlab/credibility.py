"""Research credibility checker.

Each model gets a list of checks, grouped by area:
  Transparency    stating the question first; how many specifications were tried
  Data            sample size, observations per parameter, clusters
  Identification  can the estimate be read as causal?
  Specification   functional form, stationarity, stability
  Inference       are the standard errors and p-values trustworthy?
  Robustness      does the key result survive reasonable changes?

Status: pass (1 point), warn (½), fail (0); info is shown but not scored.
Identification checks count double.
No Streamlit here.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from econlab import advanced as adv
from econlab import models
from econlab.interpret import _row, num, pval

ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️"}
POINTS = {"pass": 1.0, "warn": 0.5, "fail": 0.0}
AREAS = ["Transparency", "Data", "Identification", "Specification", "Inference", "Robustness"]


@dataclass
class Check:
    area: str
    name: str
    status: str          # pass / warn / fail / info
    detail: str
    fix: str = ""


WEIGHTS = {"Identification": 2.0}   # whether an estimate can be read causally matters most


def score(checks: list[Check]) -> tuple[int, str]:
    """0-100 (identification checks count double) and a grade."""
    scored = [(POINTS[c.status], WEIGHTS.get(c.area, 1.0)) for c in checks if c.status in POINTS]
    if not scored:
        return 0, "Not rated"
    s = int(round(100 * sum(p * w for p, w in scored) / sum(w for _, w in scored)))
    return s, "Strong" if s >= 80 else "Moderate" if s >= 60 else "Weak"


def to_frame(checks: list[Check]) -> pd.DataFrame:
    d = pd.DataFrame([asdict(c) for c in checks])
    if d.empty:
        return d
    d.insert(0, "", d.pop("status").map(ICON))
    return d.rename(columns={"area": "Area", "name": "Check", "detail": "Finding",
                             "fix": "What to do"})


# --- shared checks ---------------------------------------------------------------------

def transparency(rq: dict | None, runs: int, first_run: float | None) -> list[Check]:
    out = []
    if not rq or not rq.get("y"):
        out.append(Check("Transparency", "Research question stated", "warn",
                         "No research question or hypothesis was written down.",
                         "State the question and the expected effect on the Research question "
                         "page before estimating."))
    elif first_run is not None and rq.get("saved_at", 0) > first_run:
        out.append(Check("Transparency", "Hypothesis stated before seeing results", "warn",
                         "The research question was saved after this model was first estimated.",
                         "Write hypotheses before looking at results, and report that you "
                         "revised them."))
    else:
        out.append(Check("Transparency", "Hypothesis stated before seeing results", "pass",
                         "The research question and expected effect were set before estimating."))
    if runs <= 3:
        out.append(Check("Transparency", "Specification search", "pass",
                         f"{runs} specification(s) estimated on this page."))
    elif runs <= 10:
        out.append(Check("Transparency", "Specification search", "warn",
                         f"{runs} specifications estimated on this page: results picked from many "
                         "tries can look stronger than they are.",
                         "Report all specifications you tried, not only the best one."))
    else:
        out.append(Check("Transparency", "Specification search", "fail",
                         f"{runs} specifications estimated: a high risk of finding significance by "
                         "chance (p-hacking).",
                         "Fix the specification from theory, report every version, or use a "
                         "stricter significance level."))
    return out


def sample_size(nobs: int, k: int, minimum: int = 30) -> list[Check]:
    per = nobs / max(k, 1)
    if nobs < minimum or per < 10:
        st, fix = "fail", "Add observations (more countries or years) or use fewer variables."
    elif per < 20 or nobs < 2 * minimum:
        st, fix = "warn", "Estimates are workable but imprecise; avoid adding more variables."
    else:
        st, fix = "pass", ""
    return [Check("Data", "Sample size", st,
                  f"{nobs:,} observations for {k} parameters ({per:.0f} per parameter).", fix)]


def clusters(n: int, what: str = "units") -> Check:
    if n >= 30:
        return Check("Inference", "Number of clusters", "pass", f"{n} {what}: enough for clustered "
                     "standard errors.")
    if n >= 10:
        return Check("Inference", "Number of clusters", "warn",
                     f"Only {n} {what}: clustered standard errors tend to be too small.",
                     "Read borderline p-values with caution; a wild cluster bootstrap would help.")
    return Check("Inference", "Number of clusters", "fail",
                 f"Only {n} {what}: clustered standard errors are unreliable.",
                 "Add units, or treat the p-values as rough guides only.")


def stationarity(data: pd.DataFrame, cols: list[str], need: str = "I(0) or I(1)") -> Check:
    orders = {}
    for c in cols:
        try:
            orders[c] = adv.choose_d(data[c].dropna())
        except Exception:
            continue
    i2 = [c for c, d in orders.items() if d >= 2]
    i1 = [c for c, d in orders.items() if d == 1]
    if need == "I(0) or I(1)":
        if i2:
            return Check("Specification", "Order of integration", "fail",
                         "Looks I(2) (not stationary even in differences): " + ", ".join(i2) + ".",
                         "The bounds test assumes I(0) or I(1); use growth rates for these.")
        return Check("Specification", "Order of integration", "pass",
                     "No variable is I(2), as the bounds test requires (ADF, 5%).")
    if i1 or i2:
        return Check("Specification", "Stationarity", "warn",
                     "Not stationary in levels: " + ", ".join(i1 + i2) + ". Granger tests and "
                     "impulse responses then have non-standard distributions.",
                     "Use differences or growth rates, or test for cointegration (Johansen).")
    return Check("Specification", "Stationarity", "pass", "All series are stationary (ADF, 5%).")


# --- per model ------------------------------------------------------------------------

def ols(out, cov: str, panel_data: bool = False) -> list[Check]:
    k = len(out.table)
    c = sample_size(out.nobs, k)
    c.append(Check("Identification", "Causal identification", "warn",
                   "Plain OLS on observational data: the estimate is causal only if no omitted "
                   "variable affects both x and y.",
                   "Add key controls, or use panel fixed effects, IV or difference-in-differences."))
    if panel_data and cov != "cluster":
        c.append(Check("Inference", "Panel structure", "warn",
                       "The data are a panel, but errors are not clustered by unit, so repeated "
                       "observations of a unit are treated as independent.",
                       "Cluster standard errors by unit, or use the Panel data page."))
    d = out.diagnostics
    bp = _row(d, "Breusch")
    if bp is not None:
        if bp["p-value"] < 0.05 and cov == "nonrobust":
            c.append(Check("Inference", "Heteroskedasticity", "fail",
                           f"Present (Breusch-Pagan {pval(bp['p-value'])}) and classical standard "
                           "errors are used, so p-values are wrong.", "Use robust (HC1/HC3) errors."))
        else:
            c.append(Check("Inference", "Heteroskedasticity", "pass",
                           "Handled: " + ("robust errors are used." if cov != "nonrobust"
                                          else "no evidence of it.")))
    dw = _row(d, "Durbin")
    if dw is not None and np.isfinite(dw["Statistic"]) and not 1.5 <= dw["Statistic"] <= 2.5:
        ok = cov in ("HAC", "cluster")
        c.append(Check("Inference", "Autocorrelation", "pass" if ok else "fail",
                       f"Durbin-Watson = {dw['Statistic']:.2f}" + (", handled by the chosen "
                       "standard errors." if ok else ": errors are correlated over time, so "
                       "standard errors are too small."),
                       "" if ok else "Use Newey-West (HAC) or clustered errors, or add lags."))
    reset = _row(d, "RESET")
    if reset is not None:
        c.append(Check("Specification", "Functional form (RESET)",
                       "warn" if reset["p-value"] < 0.05 else "pass",
                       f"RESET {pval(reset['p-value'])}" + (": non-linear terms may be missing."
                                                            if reset["p-value"] < 0.05 else "."),
                       "Try logs, squares or interactions." if reset["p-value"] < 0.05 else ""))
    if out.vif is not None and not out.vif.empty:
        high = out.vif.loc[out.vif["VIF"] > 10, "Variable"].tolist()
        c.append(Check("Specification", "Multicollinearity", "warn" if high else "pass",
                       ("VIF above 10: " + ", ".join(high)) if high else "All VIFs below 10.",
                       "Drop or combine strongly related regressors." if high else ""))
    return c


def panel(out, model: str, cov: str) -> list[Check]:
    k = len(out.table)
    c = sample_size(out.nobs, k + (out.entities if model in ("fe", "twfe") else 0))
    if cov in ("clustered", "twoway"):
        c.append(clusters(out.entities))
    elif cov == "unadjusted":
        c.append(Check("Inference", "Standard errors", "fail",
                       "Classical errors assume no correlation within units over time, which "
                       "rarely holds in panels.", "Cluster by unit or use Driscoll-Kraay."))
    else:
        c.append(Check("Inference", "Standard errors", "pass", "Robust standard errors are used."))
    s = out.stats["Value"]
    pool = s.get("Prob (poolability F)", np.nan)
    if model == "pooled":
        c.append(Check("Identification", "Unobserved unit differences", "fail",
                       "Pooled OLS ignores lasting differences between units, which usually bias "
                       "the estimates.", "Use fixed effects (and the Hausman test)."))
    elif model == "re":
        c.append(Check("Identification", "Unobserved unit differences", "warn",
                       "Random effects assumes unit effects are unrelated to the regressors.",
                       "Run the Hausman test; if it rejects, use fixed effects."))
    elif model in ("fe", "twfe", "fd"):
        c.append(Check("Identification", "Unobserved unit differences", "pass",
                       "Fixed effects remove everything constant within a unit"
                       + (" and shocks common to all units in a period." if model == "twfe" else ".")))
        if model == "fe":
            c.append(Check("Identification", "Common shocks", "warn",
                           "Shocks that hit all units in the same year (crises, oil prices) are "
                           "not controlled for.", "Try two-way fixed effects."))
    else:
        c.append(Check("Identification", "Unobserved unit differences", "warn",
                       "This estimator does not remove unit-specific confounders."))
    if np.isfinite(pool) and model in ("fe", "twfe"):
        c.append(Check("Specification", "Fixed effects needed?", "info",
                       f"Poolability F {pval(pool)}: the unit effects "
                       f"{'are' if pool < 0.05 else 'are not'} jointly significant."))
    if out.periods < 5:
        c.append(Check("Data", "Time dimension", "warn",
                       f"Only {out.periods} periods: within-unit variation is limited.",
                       "Add years if possible."))
    return c


def iv(out, n_instr: int, n_endog: int) -> list[Check]:
    c = sample_size(out.nobs, len(out.table), minimum=100)
    f = float(out.first_stage["First-stage F"].min())
    c.append(Check("Identification", "Instrument strength", "pass" if f >= 10 else
                   "warn" if f >= 5 else "fail", f"Smallest first-stage F = {num(f)}.",
                   "" if f >= 10 else "Find instruments more strongly related to the endogenous "
                   "variable; weak instruments bias 2SLS towards OLS."))
    t = out.tests
    ov = None
    if len(t):
        ov = _row(t, "Wooldridge")
        ov = ov if ov is not None else _row(t, "Sargan")
    if n_instr > n_endog and ov is not None:
        c.append(Check("Identification", "Instrument validity (overidentification)",
                       "fail" if ov["p-value"] < 0.05 else "pass",
                       f"{ov['Test']}: {pval(ov['p-value'])}.",
                       "Drop the instrument(s) you trust least and re-test." if ov["p-value"] < 0.05
                       else ""))
    else:
        c.append(Check("Identification", "Instrument validity (exclusion restriction)", "warn",
                       "Exactly identified: whether the instrument affects y only through x "
                       "cannot be tested.", "Argue the exclusion restriction from theory and "
                       "prior evidence, or add a second instrument to test it."))
    if len(t):
        wh = _row(t, "Wu-Hausman")
        if wh is not None:
            c.append(Check("Identification", "Is IV needed? (Wu-Hausman)", "info",
                           f"{pval(wh['p-value'])}: " + ("OLS is inconsistent, IV is needed."
                                                         if wh["p-value"] < 0.05 else
                                                         "no evidence of endogeneity; OLS is "
                                                         "more precise.")))
    return c


def quantile(out) -> list[Check]:
    k = len(next(iter(out.tables.values())))
    c = sample_size(out.nobs, k, minimum=100)
    extreme = [q for q in out.tables if q <= 0.1 or q >= 0.9]
    if extreme and out.nobs < 300:
        c.append(Check("Data", "Extreme quantiles", "warn",
                       f"Estimating the {', '.join(f'{q:.0%}' for q in extreme)} quantile(s) with "
                       f"{out.nobs} observations: few points lie in the tails.",
                       "Interpret the extreme quantiles cautiously."))
    c.append(Check("Identification", "Causal identification", "warn",
                   "Quantile regression on observational data describes associations.",
                   "Combine with a causal design if you need causal effects."))
    return c


def did(out) -> list[Check]:
    s = out.stats["Value"]
    nt, nc = int(s.get("Treated units", 0)), int(s.get("Control units", 0))
    c = sample_size(out.nobs, len(out.table))
    c.append(clusters(nt + nc, "units"))
    c.append(Check("Data", "Treated units", "pass" if nt >= 5 else "warn",
                   f"{nt} treated and {nc} control units.",
                   "" if nt >= 5 else "With few treated units, one unusual unit can drive the "
                   "result; check each treated unit separately."))
    ev = out.event
    p = ev.attrs.get("pretrend_p") if ev is not None else None
    if p is None or not np.isfinite(p):
        c.append(Check("Identification", "Parallel trends", "warn",
                       "Not enough pre-treatment periods to test parallel trends.",
                       "Use data from more years before treatment."))
    else:
        c.append(Check("Identification", "Parallel trends", "pass" if p >= 0.05 else "fail",
                       f"Joint test of pre-treatment effects {pval(p)}: "
                       + ("the groups moved together before treatment." if p >= 0.05 else
                          "the groups were already diverging."),
                       "" if p >= 0.05 else "Pick a control group more similar to the treated "
                       "units, or add unit-specific trends."))
    d = out.data
    if d is not None and out.method == "twfe":
        starts = d.loc[d["treated"] == 1, "first_treat"].dropna().unique()
        if len(starts) > 1:
            c.append(Check("Specification", "Staggered timing", "warn",
                           f"Treatment starts in {len(starts)} different periods. Two-way fixed "
                           "effects can then be biased if effects change over time.",
                           "Compare with the event study; newer estimators (Callaway-Sant'Anna, "
                           "Sun-Abraham) avoid this."))
        pre = d[(d["treated"] == 1) & (d["D"] == 0)]
        if pre.empty:
            c.append(Check("Data", "Pre-treatment data", "fail",
                           "Treated units have no observations before treatment."))
    return c


def ardl(out) -> list[Check]:
    n = int(out.stats.loc["Observations", "Value"])
    c = sample_size(n, len(out.table), minimum=30)
    c.append(stationarity(out.data, list(out.data.columns)))
    b = out.bounds
    lo, hi = b["5% bounds"]
    F = b["F statistic"]
    if lo <= F <= hi:
        c.append(Check("Specification", "Bounds test", "warn",
                       f"Inconclusive (F = {num(F)} between {num(lo)} and {num(hi)}).",
                       "Establish whether the variables are I(0) or I(1) to settle it."))
    else:
        c.append(Check("Specification", "Bounds test", "pass",
                       f"Conclusive (F = {num(F)}; bounds {num(lo)}–{num(hi)})."))
    ect = out.ecm.iloc[0]
    if F > hi:
        ok = -1 < ect["Coefficient"] < 0 and ect["p-value"] < 0.05
        c.append(Check("Specification", "Error-correction term", "pass" if ok else "fail",
                       f"{num(ect['Coefficient'])} ({pval(ect['p-value'])})"
                       + ("." if ok else ": should be between −1 and 0 and significant."),
                       "" if ok else "The long-run relationship is doubtful; revisit lags and "
                       "variables."))
    d = out.diagnostics
    lb = _row(d, "Ljung")
    if lb is not None:
        c.append(Check("Inference", "Residual autocorrelation", "fail" if lb["p-value"] < 0.05
                       else "pass", f"Ljung-Box {pval(lb['p-value'])}.",
                       "Add lags." if lb["p-value"] < 0.05 else ""))
    arch = _row(d, "ARCH")
    if arch is not None:
        c.append(Check("Inference", "ARCH effects", "warn" if arch["p-value"] < 0.05 else "pass",
                       f"ARCH LM {pval(arch['p-value'])}."))
    try:
        cs = models.cusum(out.ardl)
        broke = ((cs["CUSUM"] > cs["upper"]) | (cs["CUSUM"] < cs["lower"])).any()
        c.append(Check("Specification", "Parameter stability (CUSUM)", "fail" if broke else "pass",
                       "CUSUM leaves the 5% bands: the coefficients changed during the sample."
                       if broke else "CUSUM stays inside the 5% bands.",
                       "Look for a structural break (Zivot-Andrews) and split the sample."
                       if broke else ""))
    except Exception:
        pass
    c.append(Check("Identification", "Causal identification", "info",
                   "ARDL estimates are dynamic associations; causality needs further argument."))
    return c


def var(out) -> list[Check]:
    k = len(out.data.columns)
    n = int(out.result.nobs)
    c = sample_size(n, k * out.lag + 1)
    c.append(Check("Specification", "Stability", "pass" if out.stable else "fail",
                   "All roots inside the unit circle." if out.stable else
                   "Unstable: shocks never die out.",
                   "" if out.stable else "Use differences or growth rates."))
    c.append(stationarity(out.data, list(out.data.columns), need="I(0)"))
    w = _row(out.diagnostics, "Portmanteau") if len(out.diagnostics) else None
    if w is not None:
        c.append(Check("Inference", "Residual autocorrelation", "warn" if w["p-value"] < 0.05
                       else "pass", f"Portmanteau {pval(w['p-value'])}.",
                       "Add lags." if w["p-value"] < 0.05 else ""))
    c.append(Check("Identification", "Shock identification", "info",
                   "Impulse responses use a recursive (Cholesky) ordering: the first variable is "
                   "assumed not to react to the others within a period. Granger causality is "
                   "predictive, not causal."))
    return c


def arima(out, series: pd.Series, steps: int) -> list[Check]:
    n = int(out.stats.loc["Observations", "Value"])
    c = []
    st = "pass" if n >= 50 else "warn" if n >= 30 else "fail"
    c.append(Check("Data", "Series length", st, f"{n} observations.",
                   "" if st == "pass" else "Short series give unreliable model choice and wide "
                   "intervals."))
    c.append(Check("Specification", "Forecast horizon", "pass" if steps <= n / 5 else "warn",
                   f"{steps} periods ahead from {n} observations.",
                   "" if steps <= n / 5 else "Long horizons from short samples are mostly guesswork."))
    lb = _row(out.diagnostics, "Ljung")
    if lb is not None:
        c.append(Check("Specification", "Residuals are white noise",
                       "pass" if lb["p-value"] >= 0.05 else "fail",
                       f"Ljung-Box {pval(lb['p-value'])}.",
                       "" if lb["p-value"] >= 0.05 else "Try other p and q values."))
    bt = backtest(series, out.order, steps)
    if bt is not None:
        better = bt["model"] <= bt["naive"]
        c.append(Check("Robustness", "Beats a naive forecast (holdout)", "pass" if better else "warn",
                       f"On the last {bt['h']} observations, held out: model error {num(bt['model'])} "
                       f"vs. {num(bt['naive'])} for 'same as last value'.",
                       "" if better else "A simple no-change forecast does as well; keep that in "
                       "mind when presenting the forecast."))
    return c


def backtest(series: pd.Series, order: tuple, steps: int) -> dict | None:
    """RMSE of the model vs. a no-change forecast on a held-out tail of the series."""
    from statsmodels.tsa.arima.model import ARIMA
    y = pd.Series(series, dtype=float).dropna().reset_index(drop=True)
    h = max(2, min(steps, len(y) // 5))
    if len(y) - h < 15:
        return None
    train, test = y[:-h], y[h * -1:]
    tr = "c" if order[1] == 0 else "t" if order[1] == 1 else "n"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = ARIMA(train, order=order, trend=tr).fit().forecast(h)
    except Exception:
        return None
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    return {"h": h, "model": rmse(test.values - np.asarray(f)),
            "naive": rmse(test.values - train.iloc[-1])}


# --- robustness -----------------------------------------------------------------------

def _holds(b0, p0, b, p) -> bool:
    if not (np.isfinite(b) and np.isfinite(p)):
        return False
    if p0 < 0.05:
        return np.sign(b) == np.sign(b0) and p < 0.10
    return p >= 0.05


def _winsor(d: pd.DataFrame, cols, q=0.01) -> pd.DataFrame:
    d = d.copy()
    for c in cols:
        lo, hi = d[c].quantile([q, 1 - q])
        d[c] = d[c].clip(lo, hi)
    return d


def _summary(rows: list[dict], key: str) -> tuple[pd.DataFrame, Check]:
    t = pd.DataFrame(rows)
    alt = t.iloc[1:]
    ok = int(alt["Result holds?"].eq("Yes").sum())
    share = ok / max(len(alt), 1)
    st = "pass" if share >= 0.8 else "warn" if share >= 0.5 else "fail"
    chk = Check("Robustness", "Key result survives alternative specifications", st,
                f"Holds in {ok} of {len(alt)} alternative specifications.",
                "" if st == "pass" else "Report the fragile cases and explain what drives them.")
    return t, chk


def robustness_ols(df: pd.DataFrame, y: str, xs: list[str], key: str, cov: str,
                   entity: str | None = None, time: str | None = None) -> tuple[pd.DataFrame, Check]:
    """Re-estimate with other errors, without outliers, winsorized, without controls, by period."""
    specs = []
    base = models.ols(df, y, xs, cov, groups=entity)
    specs.append(("Baseline", base))
    alt_cov = "HC3" if cov != "HC3" else "HC1"
    specs.append((f"Other standard errors ({models.COV_TYPES[alt_cov]})",
                  models.ols(df, y, xs, alt_cov, groups=entity)))
    if entity and cov != "cluster":
        specs.append(("Clustered by unit", models.ols(df, y, xs, "cluster", groups=entity)))
    elif time and not entity and cov != "HAC":
        specs.append(("Newey-West (HAC)", models.ols(df.sort_values(time), y, xs, "HAC")))
    res = base.result
    infl = res.get_influence().resid_studentized_internal
    keep = base.data.index[np.abs(infl) <= 3]
    if len(keep) < len(base.data):
        specs.append((f"Without outliers ({len(base.data) - len(keep)} dropped, |resid| > 3)",
                      models.ols(df.loc[keep], y, xs, cov, groups=entity)))
    specs.append(("Winsorized at 1% / 99%", models.ols(_winsor(df.loc[base.data.index], [y, *xs]),
                                                       y, xs, cov, groups=entity)))
    if len(xs) > 1:
        specs.append((f"{key} only (no controls)", models.ols(df, y, [key], cov, groups=entity)))
    if time and time in df.columns:
        t = df.loc[base.data.index, time]
        mid = t.median()
        for name, m in (("Earlier half of the period", t <= mid), ("Later half of the period", t > mid)):
            sub = df.loc[t[m].index]
            try:
                specs.append((name, models.ols(sub, y, xs, cov, groups=entity)))
            except Exception:
                pass
    rows = []
    b0, p0 = base.table.loc[key, "Coefficient"], base.table.loc[key, "p-value"]
    for name, o in specs:
        r = o.table.loc[key]
        rows.append({"Specification": name, "Coefficient": r["Coefficient"],
                     "Std. error": r["Std. error"], "p-value": r["p-value"], "N": o.nobs,
                     "Result holds?": "Yes" if name == "Baseline" or
                     _holds(b0, p0, r["Coefficient"], r["p-value"]) else "No"})
    return _summary(rows, key)


def robustness_panel(df: pd.DataFrame, entity: str, time: str, y: str, xs: list[str], key: str,
                     model: str, cov: str) -> tuple[pd.DataFrame, Check]:
    specs = [("Baseline", model, cov, df)]
    for m in ("fe", "twfe", "re", "pooled"):
        if m != model:
            specs.append((models.PANEL_MODELS[m], m, cov, df))
    if cov != "kernel":
        specs.append(("Driscoll-Kraay errors", model, "kernel", df))
    specs.append(("Winsorized at 1% / 99%", model, cov, _winsor(df, [y, *xs])))
    t = df[time]
    mid = t.median()
    specs.append(("Earlier half of the period", model, cov, df[t <= mid]))
    specs.append(("Later half of the period", model, cov, df[t > mid]))
    rows, b0, p0 = [], None, None
    for name, m, cv, d in specs:
        try:
            o = models.panel(d, entity, time, y, xs, m, cv)
            r = o.table.loc[key]
        except Exception:
            continue
        if b0 is None:
            b0, p0 = r["Coefficient"], r["p-value"]
        rows.append({"Specification": name, "Coefficient": r["Coefficient"],
                     "Std. error": r["Std. error"], "p-value": r["p-value"], "N": o.nobs,
                     "Result holds?": "Yes" if name == "Baseline" or
                     _holds(b0, p0, r["Coefficient"], r["p-value"]) else "No"})
    units = df[entity].dropna().unique()
    if 3 <= len(units) <= 60:
        coefs = []
        for u in units:
            try:
                coefs.append(models.panel(df[df[entity] != u], entity, time, y, xs, model,
                                          cov).table.loc[key, "Coefficient"])
            except Exception:
                pass
        if coefs:
            flips = sum(np.sign(c) != np.sign(b0) for c in coefs)
            rows.append({"Specification": f"Drop one {entity} at a time (range of {len(coefs)})",
                         "Coefficient": np.nan, "Std. error": np.nan, "p-value": np.nan,
                         "N": np.nan, "Range": f"{num(min(coefs))} to {num(max(coefs))}",
                         "Result holds?": "Yes" if flips == 0 else "No"})
    return _summary(rows, key)
