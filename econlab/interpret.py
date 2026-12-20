"""Plain-language interpretation of estimation results.

Every function takes an estimator's output and returns a list of short
points (Markdown, with **bold** for the key finding). No Streamlit here, so
the wording can be tested. `as_paragraph` turns the points into text for a
report.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


# --- wording helpers ---------------------------------------------------------------------

def num(v: float) -> str:
    """A number rounded for reading: 1,234 · 12.3 · 0.0456."""
    if v is None or not np.isfinite(v):
        return "n/a"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.3g}"


def pval(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def significance(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "significance not available"
    if p < 0.01:
        return f"statistically significant at 1% ({pval(p)})"
    if p < 0.05:
        return f"statistically significant at 5% ({pval(p)})"
    if p < 0.10:
        return f"only weakly significant, at 10% ({pval(p)})"
    return f"not statistically significant ({pval(p)})"


def plural(word: str) -> str:
    """country -> countries, unit -> units, firm -> firms."""
    w = str(word)
    if w.endswith("y") and w[-2:-1] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "x", "ch", "sh")):
        return w + "es"
    return w + "s"


def _name(v: str, labels: dict | None) -> str:
    return (labels or {}).get(v, v)


def _kind(v: str, labels: dict | None) -> str:
    """'log' for logged variables, 'pct' for variables measured in percent, else 'level'."""
    lab = _name(v, labels)
    if v.startswith(("log_", "ln_")) or lab.startswith("ln ") or lab.lower().startswith("log"):
        return "log"
    if "%" in lab or v.startswith(("pct_", "dlog_")) or lab.startswith("Δ ln"):
        return "pct"
    return "level"


def effect(b: float, x: str, y: str, labels: dict | None, verb: str = "is associated with",
           prefix: str = "") -> str:
    """'A one-unit increase in X is associated with a 0.42 rise in Y', reading logs and %
    correctly (elasticity, semi-elasticity, percentage points)."""
    kx, ky = _kind(x, labels), _kind(y, labels)
    X, Y = f"**{_name(x, labels)}**", _name(y, labels)
    up = b >= 0
    move = "rise" if up else "fall"
    if kx == "log":
        cause = "a 1% increase in"
    elif kx == "pct":
        cause = "a one-percentage-point increase in"
    else:
        cause = "a one-unit increase in"
    if kx == "log" and ky == "log":
        size = f"a **{num(abs(b))}% {move}**"
    elif ky == "log":
        size = f"a **{num(abs(100 * (np.exp(b) - 1)))}% {move}**"
    elif kx == "log":
        size = f"a **{num(abs(b) / 100)} {move}**"
    elif ky == "pct":
        size = f"a **{num(abs(b))} percentage-point {move}**"
    else:
        size = f"a **{num(abs(b))} {move}**"
    s = f"{prefix}{cause} {X} {verb} {size} in {Y}"
    return s[0].upper() + s[1:]


def _row(t: pd.DataFrame, contains: str):
    m = t[t["Test"].str.contains(contains, case=False, regex=False)]
    return None if m.empty else m.iloc[0]


def coefficient_points(table: pd.DataFrame, y: str, labels: dict | None,
                       verb: str = "is associated with", prefix: str = "",
                       skip=("const", "trend")) -> list[str]:
    """One point per significant coefficient (p < 0.10), one for all the rest."""
    pts, weak = [], []
    for v, r in table.iterrows():
        if v in skip or not np.isfinite(r["p-value"]):
            continue
        if r["p-value"] < 0.10:
            pts.append(effect(r["Coefficient"], v, y, labels, verb, prefix)
                       + f", {significance(r['p-value'])}.")
        else:
            weak.append(_name(v, labels))
    if weak:
        pts.append("**No clear effect** of " + _join(weak) + " (p > 0.10): the estimates cannot "
                   "be told apart from zero with this data.")
    return pts


def magnitude(table: pd.DataFrame, data: pd.DataFrame | None, y: str, labels: dict | None,
              entity: str | None = None, skip=("const", "trend")) -> list[str]:
    """Economic size of the significant effects, in standard deviations of y.

    entity: measure the spread within units (what fixed effects use)."""
    if data is None or y not in getattr(data, "columns", []):
        return []
    parts = []
    for v, r in table.iterrows():
        if v in skip or v not in data.columns or not np.isfinite(r["p-value"]) or r["p-value"] >= 0.10:
            continue
        d = data[[c for c in dict.fromkeys((entity, v, y)) if c and c in data.columns]] \
            .replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 3:
            continue
        binary = set(np.unique(d[v])) <= {0, 1}
        if entity and entity in d.columns:
            sx = (d[v] - d.groupby(entity)[v].transform("mean")).std()
            sy = (d[y] - d.groupby(entity)[y].transform("mean")).std()
        else:
            sx, sy = d[v].std(), d[y].std()
        if not (sy > 0 and (binary or sx > 0)):
            continue
        z = r["Coefficient"] * (1 if binary else sx) / sy
        size = ("large" if abs(z) >= 0.5 else "moderate" if abs(z) >= 0.3 else
                "small" if abs(z) >= 0.1 else "very small")
        what = "switching it from 0 to 1" if binary else "1 SD"
        parts.append(f"{_name(v, labels)} ({what}): **{num(z)} SD**, {size}")
    if not parts:
        return []
    return [f"**Economic size.** In standard deviations of {_name(y, labels)}"
            + (" within units" if entity else "") + ", the effect of each significant variable is: "
            + "; ".join(parts) + ". Rough guide: below 0.1 SD is very small, 0.3 moderate, 0.5 "
            "large. Statistical significance is not economic importance."]


def _join(items: list[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def as_paragraph(points: list[str]) -> str:
    """Points as plain prose for a report (no Markdown, no labels in bold)."""
    text = " ".join(points)
    text = re.sub(r"</?[A-Za-z][^<>]*>", "", text)  # HTML tags only, not "p < 0.05"
    return text.replace("**", "")


# --- OLS ---------------------------------------------------------------------------------

def ols(out, y: str, labels: dict | None = None, cov: str = "HC1") -> list[str]:
    s = out.stats["Value"]
    r2, fp = float(s["R-squared"]), float(s["Prob (F statistic)"])
    pts = [f"**Fit.** The model explains **{r2:.0%}** of the variation in {_name(y, labels)}"
           + (f" across {out.nobs:,} observations. " if out.nobs else ". ")
           + ("Together, the explanatory variables are significant "
              f"(F test, {pval(fp)})." if fp < 0.05 else
              f"Together, the explanatory variables are **not** significant (F test, {pval(fp)}).")]
    pts += coefficient_points(out.table, y, labels)
    pts += magnitude(out.table, getattr(out, "data", None), y, labels)
    pts += ols_diagnostics(out, cov)
    pts.append("These are **associations**, holding the other variables fixed. They are causal "
               "effects only if nothing left out of the model drives both x and y; IV/2SLS, panel "
               "fixed effects or difference-in-differences get closer to causality.")
    return pts


def ols_diagnostics(out, cov: str = "HC1") -> list[str]:
    d, pts = out.diagnostics, []
    bp = _row(d, "Breusch")
    if bp is not None and bp["p-value"] < 0.05:
        pts.append("**Heteroskedasticity** detected (Breusch-Pagan, " + pval(bp["p-value"]) + "): "
                   + ("switch to robust standard errors, because the classical ones are unreliable here."
                      if cov == "nonrobust" else
                      "the robust standard errors you chose already allow for it."))
    reset = _row(d, "RESET")
    if reset is not None and reset["p-value"] < 0.05:
        pts.append("**Functional form**: the RESET test suggests missing non-linear terms "
                   f"({pval(reset['p-value'])}); try logs, squared terms or interactions.")
    jb = _row(d, "Jarque")
    if jb is not None and jb["p-value"] < 0.05:
        pts.append("Residuals are not normally distributed"
                   + (", which matters in a sample this small: treat p-values with caution."
                      if out.nobs < 50 else
                      f"; with {out.nobs:,} observations the p-values rely on large-sample "
                      "theory, so this is usually not a concern."))
    dw = _row(d, "Durbin")
    if dw is not None and np.isfinite(dw["Statistic"]):
        v = dw["Statistic"]
        if v < 1.5 or v > 2.5:
            pts.append(f"**Autocorrelation**: Durbin-Watson is {v:.2f} (about 2 means none). With "
                       "time-series data, use Newey-West (HAC) standard errors or add lags.")
    if out.vif is not None and not out.vif.empty:
        high = out.vif.loc[out.vif["VIF"] > 10, "Variable"].tolist()
        if high:
            pts.append("**Multicollinearity**: " + _join(high) + " have VIF above 10, so they move "
                       "together and their separate effects are estimated imprecisely.")
    if not pts:
        pts.append("**Diagnostics** show no major problems: no sign of heteroskedasticity, "
                   "functional-form error or autocorrelation at 5%.")
    return pts


# --- Panel -------------------------------------------------------------------------------

def panel(out, model: str, y: str, labels: dict | None = None, entity: str = "unit") -> list[str]:
    s = out.stats["Value"]
    pts = []
    if model in ("fe", "twfe", "fd"):
        r2w = s.get("R-squared (within)", np.nan)
        pts.append(f"**Fit.** The model explains **{r2w:.0%}** of the changes in "
                   f"{_name(y, labels)} within each {entity} over time.")
        prefix = f"within the same {entity}, "
    else:
        r2 = s.get("R-squared (overall)", s.get("R-squared", np.nan))
        pts.append(f"**Fit.** Overall R² is **{r2:.0%}**.")
        prefix = ""
    if model == "between":
        prefix = f"across {entity} averages, "
    pts += coefficient_points(out.table, y, labels, prefix=prefix)
    if "Prob (poolability F)" in s.index:
        p = float(s["Prob (poolability F)"])
        pts.append(f"The {entity} effects are **jointly significant** ({pval(p)}), so units differ "
                   "in ways the regressors do not capture; pooled OLS would be biased."
                   if p < 0.05 else
                   f"The fixed effects are not jointly significant ({pval(p)}); pooled OLS may be "
                   "adequate.")
    if "Var. share of entity effect (rho)" in s.index:
        pts.append(f"About **{float(s['Var. share of entity effect (rho)']):.0%}** of the "
                   f"unexplained variation comes from lasting differences between {plural(entity)}.")
    if model in ("fe", "twfe"):
        pts.append(f"Fixed effects remove everything that never changes within a {entity} "
                   "(geography, history, institutions), which protects against those omitted "
                   "factors" + (", and the time effects remove shocks common to all units in a "
                                "period." if model == "twfe" else "."))
    if out.entities < 30:
        pts.append(f"Only {out.entities} {plural(entity)}: clustered standard errors can be too small with "
                   "fewer than about 30 clusters, so read borderline p-values with caution.")
    return pts


def hausman(h: dict) -> list[str]:
    p = h["p-value"]
    if p < 0.05:
        pts = [f"**Use fixed effects.** The fixed- and random-effects estimates differ "
               f"systematically ({pval(p)}): the unit effects are correlated with the regressors, "
               "so random effects would be biased."]
    else:
        pts = [f"**Random effects is acceptable.** The two estimators do not differ significantly "
               f"({pval(p)}), so random effects is consistent and more precise than fixed effects."]
    if h.get("note"):
        pts.append(h["note"])
    return pts


# --- IV / 2SLS ---------------------------------------------------------------------------

def iv(out, y: str, endog: list[str], instruments: list[str],
       labels: dict | None = None) -> list[str]:
    pts = []
    fs = out.first_stage
    fmin = float(fs["First-stage F"].min())
    if fmin >= 10:
        pts.append(f"**Instruments are strong**: the smallest first-stage F is {num(fmin)} "
                   "(above the rule-of-thumb 10).")
    else:
        pts.append(f"**Weak instruments**: the smallest first-stage F is only {num(fmin)} (below 10). "
                   "2SLS estimates are then biased towards OLS and their confidence intervals "
                   "are unreliable; look for instruments more strongly related to "
                   + _join([_name(e, labels) for e in endog]) + ".")
    for e in endog:
        if e not in out.table.index:
            continue
        r = out.table.loc[e]
        pts.append(effect(r["Coefficient"], e, y, labels, "leads to")
                   + f" (2SLS estimate), {significance(r['p-value'])}.")
        if e in out.ols_table.index:
            b_ols, b_iv = out.ols_table.loc[e, "Coefficient"], r["Coefficient"]
            if np.sign(b_ols) != np.sign(b_iv):
                pts.append(f"OLS gives the opposite sign ({num(b_ols)}), a sign of strong "
                           "endogeneity bias in OLS, or of weak instruments.")
            elif abs(b_iv) > 1.25 * abs(b_ols):
                pts.append(f"OLS gives a smaller effect ({num(b_ols)}): it appears to "
                           "understate the effect (for example through measurement error).")
            elif abs(b_iv) < 0.8 * abs(b_ols):
                pts.append(f"OLS gives a larger effect ({num(b_ols)}): it appears to overstate "
                           "it (for example through reverse causality or omitted factors).")
    others = out.table.drop(index=[i for i in [*endog, "const"] if i in out.table.index])
    if len(others):
        pts += coefficient_points(others, y, labels)
    t = out.tests
    if len(t):
        wh = _row(t, "Wu-Hausman")
        if wh is not None:
            pts.append(f"**Endogeneity test** (Wu-Hausman, {pval(wh['p-value'])}): "
                       + ("the regressor is endogenous, so OLS is biased and 2SLS is preferred."
                          if wh["p-value"] < 0.05 else
                          "no evidence of endogeneity, so OLS is consistent and more precise; "
                          "2SLS serves mainly as a robustness check."))
        ov = _row(t, "Wooldridge") if _row(t, "Wooldridge") is not None else _row(t, "Sargan")
        if ov is not None:
            pts.append(f"**Overidentification test** ({pval(ov['p-value'])}): "
                       + ("at least one instrument appears invalid (related to y other than "
                          "through the endogenous variable)." if ov["p-value"] < 0.05 else
                          "no evidence against the instruments' validity (a test cannot prove "
                          "validity, only fail to reject it)."))
    if len(instruments) == len(endog):
        pts.append("With exactly as many instruments as endogenous regressors, validity cannot be "
                   "tested: it rests on the argument that each instrument affects "
                   f"{_name(y, labels)} only through the endogenous variable.")
    return pts


# --- Quantile regression -----------------------------------------------------------------

def quantile(out, y: str, xs: list[str], labels: dict | None = None) -> list[str]:
    pts = []
    w = out.wide
    for x in xs:
        g = w[w["variable"] == x].sort_values("quantile")
        if g.empty:
            continue
        lo, hi = g.iloc[0], g.iloc[-1]
        X = f"**{_name(x, labels)}**"
        base = (f"The coefficient on {X} is {num(lo['coef'])} at the {lo['quantile']:.0%} quantile "
                f"of {_name(y, labels)} and {num(hi['coef'])} at the {hi['quantile']:.0%} quantile")
        if lo["high"] < hi["low"]:
            base += (": it **rises clearly across the distribution**, so it matters more where "
                     f"{_name(y, labels)} is high.")
        elif hi["high"] < lo["low"]:
            base += (": it **falls clearly across the distribution**, so it matters more where "
                     f"{_name(y, labels)} is low.")
        else:
            base += ("; the differences lie within the margin of error, so the effect is "
                     "roughly the same across the distribution.")
        pts.append(base)
        sig = [q for q, t in out.tables.items() if x in t.index and t.loc[x, "p-value"] < 0.05]
        if sig and len(sig) < len(out.tables):
            pts.append(f"{X} is significant at 5% only at the " + _join([f"{q:.0%}" for q in sig])
                       + " quantile(s).")
        elif not sig:
            pts.append(f"{X} is not significant at 5% at any quantile.")
        if x in out.ols.index:
            mid = g.iloc[(g["quantile"] - 0.5).abs().argmin()]
            b = out.ols.loc[x, "Coefficient"]
            if not (mid["low"] <= b <= mid["high"]):
                pts.append(f"The OLS (mean) effect of {X}, {num(b)}, lies outside the median's "
                           "interval: outliers or skewness pull the mean away from typical units.")
    pts.append("Quantile regression shows how the relationship differs between units with low "
               "and high values of y; like OLS, it describes associations, not causal effects.")
    return pts


# --- Difference-in-differences ----------------------------------------------------------

def did(out, y: str, time: str, labels: dict | None = None, entity: str = "unit") -> list[str]:
    e = out.estimate.iloc[0]
    b, p = e["Coefficient"], e["p-value"]
    Y = _name(y, labels)
    s = out.stats["Value"]
    pts = [f"**Estimated effect**: after treatment, {Y} in treated {plural(entity)} changed by "
           f"**{num(abs(b))} {'more' if b >= 0 else 'less'}** than in control {plural(entity)}"
           + (f" (95% interval {num(e['CI low (95%)'])} to {num(e['CI high (95%)'])})"
              if "CI low (95%)" in e.index else "") + f", {significance(p)}."]
    d = out.data
    if d is not None:
        pre = d[(d["treated"] == 1) & (d[time] < d["first_treat"])][y]
        if len(pre) and abs(pre.mean()) > 1e-12 and _kind(y, labels) == "level":
            pts.append(f"That is about **{100 * b / abs(pre.mean()):+.1f}%** of the treated group's "
                       f"average before treatment ({num(pre.mean())}).")
    ev = out.event
    if ev is not None:
        pre_p = ev.attrs.get("pretrend_p")
        if pre_p is not None and np.isfinite(pre_p):
            pts.append(f"**Parallel trends**: before treatment the groups moved together "
                       f"(joint test of pre-period effects, {pval(pre_p)}), which supports reading "
                       "the estimate as causal." if pre_p >= 0.05 else
                       f"**Parallel trends are doubtful**: the groups were already drifting apart "
                       f"before treatment ({pval(pre_p)}), so part of the estimate may reflect "
                       "pre-existing differences rather than the treatment.")
        post = ev[ev["k"] >= 0]
        if len(post) >= 2:
            first, last = post.iloc[0], post.iloc[-1]
            if abs(last["coef"]) > 1.5 * abs(first["coef"]) and np.sign(last["coef"]) == np.sign(first["coef"]):
                pts.append(f"The point estimates **build up over time**: {num(first['coef'])} in the first "
                           f"period, {num(last['coef'])} by period {int(last['k'])}.")
            elif abs(last["coef"]) < 0.5 * abs(first["coef"]):
                pts.append(f"The point estimates **fade over time**: {num(first['coef'])} in the first "
                           f"period, {num(last['coef'])} by period {int(last['k'])}.")
    nt = int(s.get("Treated units", 0))
    nc = int(s.get("Control units", 0))
    if nt + nc < 30 or nt < 5:
        pts.append(f"With {nt} treated and {nc} control {plural(entity)}, clustered standard errors can be "
                   "unreliable (they work best with many units); treat the p-value with caution.")
    return pts


# --- Unit roots --------------------------------------------------------------------------

ORDER_MEANING = {
    "I(0)": "stationary in levels: shocks die out and it returns to a stable mean or trend",
    "I(1)": "non-stationary in levels but stationary after one difference: shocks have "
            "lasting effects (a unit root)",
}


def unit_root(summary: pd.DataFrame, tests: list[str]) -> list[str]:
    pts, orders = [], []
    for _, r in summary.iterrows():
        res = {t: r[t] for t in tests if t in r.index and r[t] != "n/a"}
        if not res:
            continue
        vals = list(res.values())
        main = max(set(vals), key=vals.count)
        orders.append(main)
        name = f"**{r['Variable']}**"
        if len(set(vals)) == 1:
            pts.append(f"{name} is **{main}**: " + ORDER_MEANING.get(main, "still non-stationary "
                       "after one difference; check the data or difference again") + ".")
        else:
            pts.append(f"{name}: the tests disagree (" + ", ".join(f"{k}: {v}" for k, v in res.items())
                       + "), so it is borderline; the majority says " + main + ".")
    if any(o.startswith("I(2)") for o in orders):
        pts.append("**Some series look I(2).** The ARDL bounds test is not valid for I(2) "
                   "variables; transform them (e.g. growth rates) before modelling.")
    elif orders and all(o == "I(0)" for o in orders):
        pts.append("**All series are stationary**, so OLS, VAR and ARIMA can be run in levels.")
    elif orders and all(o == "I(1)" for o in orders):
        pts.append("**All series are I(1).** Regressing them on each other in levels risks a "
                   "spurious regression unless they are cointegrated: test with ARDL bounds or "
                   "Johansen, or work in first differences.")
    elif orders:
        pts.append("**A mix of I(0) and I(1)**: this is the case the ARDL bounds test is built for.")
    if "KPSS" in tests and len(tests) > 1:
        pts.append("ADF and Zivot-Andrews take a unit root as the null; KPSS takes stationarity. "
                   "When they agree the conclusion is firm.")
    return pts


def panel_unit_root(res: dict, diff: bool) -> list[str]:
    p = res["p-value (χ²)"]
    what = "first difference" if diff else "series"
    if p < 0.05:
        return [f"**At least some units are stationary** (Fisher test, {pval(p)}). This does not "
                f"mean every unit is: check the unit-by-unit table for exceptions."]
    return [f"**The {what} has a unit root in every unit** as far as the test can tell "
            f"({pval(p)})." + ("" if diff else " Difference it (or use growth rates) before "
                               "regressions, or test for cointegration.")]


# --- ARDL --------------------------------------------------------------------------------

def ardl(out, y: str, labels: dict | None = None) -> list[str]:
    b = out.bounds
    F, (lo, hi) = b["F statistic"], b["5% bounds"]
    pts = []
    if F > hi:
        pts.append(f"**Long-run relationship found.** The bounds F ({num(F)}) is above the 5% "
                   f"upper bound ({num(hi)}): the variables are cointegrated whether they are "
                   "I(0) or I(1).")
        for v, r in out.long_run.iterrows():
            if v in ("const", "trend") or not np.isfinite(r["p-value"]):
                continue
            pts.append(effect(r["Coefficient"], v, y, labels, prefix="in the long run, ")
                       + f", {significance(r['p-value'])}.")
    elif F < lo:
        pts.append(f"**No long-run relationship.** The bounds F ({num(F)}) is below the 5% lower "
                   f"bound ({num(lo)}). Do not interpret the long-run coefficients; model the "
                   "variables in differences (short-run effects only).")
    else:
        pts.append(f"**Inconclusive.** The bounds F ({num(F)}) lies between the 5% bounds "
                   f"({num(lo)}–{num(hi)}). The answer depends on whether the variables are I(0) "
                   "or I(1): check them on the unit-root page.")
    ect = out.ecm.iloc[0]
    c, p = ect["Coefficient"], ect["p-value"]
    if c < 0 and p < 0.05:
        if c > -1:
            hl = np.log(0.5) / np.log(1 + c)
            pts.append(f"**Adjustment**: about **{-100 * c:.0f}%** of any gap from the long-run path "
                       f"closes each period (half-life about {hl:.1f} periods).")
        else:
            pts.append(f"The adjustment coefficient ({num(c)}) is below −1: y overshoots its "
                       "long-run path and converges in oscillations.")
    elif F > hi:
        pts.append(f"The error-correction term ({num(c)}, {pval(p)}) is not negative and "
                   "significant, which weakens the case for a stable long-run relationship.")
    d = out.diagnostics
    lb = _row(d, "Ljung")
    if lb is not None and lb["p-value"] < 0.05:
        pts.append("**Residual autocorrelation** (Ljung-Box, " + pval(lb["p-value"]) + "): add "
                   "lags or variables, because the standard errors are unreliable as it stands.")
    arch = _row(d, "ARCH")
    if arch is not None and arch["p-value"] < 0.05:
        pts.append("The error variance changes over time (ARCH effects); be careful with "
                   "p-values near the cut-off.")
    if all(_row(d, k) is None or _row(d, k)["p-value"] >= 0.05 for k in ("Ljung", "ARCH")):
        pts.append("Residual checks pass: no autocorrelation or ARCH effects at 5%.")
    return pts


# --- VAR ---------------------------------------------------------------------------------

def var(out, labels: dict | None = None) -> list[str]:
    pts = []
    cols = list(out.data.columns)
    pts.append(f"**VAR with {out.lag} lag(s)**, each variable explained by its own past and the "
               "others' past. " + ("The system is **stable**: the effects of shocks die out."
                                   if out.stable else
                                   "The system is **not stable**: shocks never die out, so "
                                   "impulse responses are not meaningful. Use differences or "
                                   "growth rates."))
    g = out.granger
    sig = g[g["p-value"] < 0.05]
    pairs = {(r["Cause (x)"], r["Effect (y)"]) for _, r in sig.iterrows()}
    done = set()
    for x, y in sorted(pairs):
        if (x, y) in done:
            continue
        p = float(sig[(sig["Cause (x)"] == x) & (sig["Effect (y)"] == y)]["p-value"].iloc[0])
        if (y, x) in pairs:
            pts.append(f"**Two-way feedback** between {_name(x, labels)} and {_name(y, labels)}: "
                       "each helps predict the other.")
            done |= {(x, y), (y, x)}
        else:
            pts.append(f"**{_name(x, labels)} Granger-causes {_name(y, labels)}** ({pval(p)}): "
                       f"its past values help predict {_name(y, labels)} beyond "
                       f"{_name(y, labels)}'s own past.")
            done.add((x, y))
    if not pairs:
        pts.append("**No Granger causality at 5%**: no variable helps predict another beyond "
                   "that variable's own past.")
    fe = out.fevd
    if len(fe):
        last = fe[fe["step"] == fe["step"].max()]
        h = int(fe["step"].max())
        for v in cols:
            r = last[last["variable"] == v].set_index("shock")["share"]
            own = float(r.get(v, np.nan))
            other = r.drop(v, errors="ignore")
            if len(other):
                top = other.idxmax()
                pts.append(f"After {h} periods, **{own:.0%}** of the forecast uncertainty in "
                           f"{_name(v, labels)} comes from its own shocks and {other[top]:.0%} "
                           f"from {_name(top, labels)}.")
    w = _row(out.diagnostics, "Portmanteau") if len(out.diagnostics) else None
    if w is not None and w["p-value"] < 0.05:
        pts.append("Residuals are still autocorrelated (portmanteau test): try more lags.")
    pts.append("Granger causality means predictive power, not cause and effect. Impulse "
               "responses depend on the order of the variables (the first one is assumed to "
               "react to no other variable within the same period).")
    return pts


def johansen(rank: int, n: int) -> list[str]:
    if rank == 0:
        return ["**No cointegration**: the variables share no long-run relationship. If they are "
                "I(1), model them as a VAR in first differences."]
    if rank >= n:
        return [f"The test finds rank {n}, the number of variables, which means each series is "
                "itself stationary: a VAR in levels is appropriate."]
    return [f"**{rank} cointegrating relationship(s)** among {n} variables: they move together in "
            "the long run, even if each one wanders. A vector error-correction model (VECM) is "
            "the natural next step, and a VAR in differences alone would discard that link."]


# --- ARIMA -------------------------------------------------------------------------------

def arima(out, y: str, labels: dict | None = None, level: float = 0.95) -> list[str]:
    p, d, q = out.order
    parts = []
    if d:
        parts.append(f"differenced {'once' if d == 1 else 'twice'} because the series trends "
                     "(non-stationary)")
    if p:
        parts.append(f"{p} autoregressive term(s): the series depends on its own last {p} value(s)")
    if q:
        parts.append(f"{q} moving-average term(s): past surprises carry into the next {q} period(s)")
    pts = [f"**{out.stats.loc['Model', 'Value']}**: " + ("; ".join(parts) if parts else
           "the series behaves like random noise around a constant") + "."]
    fc, f = out.forecast, out.fitted
    last, end = float(f["actual"].iloc[-1]), fc.iloc[-1]
    chg = (end["forecast"] / last - 1) * 100 if last else np.nan
    pts.append(f"**Forecast**: {_name(y, labels)} goes from {num(last)} in {f['period'].iloc[-1]} "
               f"to **{num(end['forecast'])}** in {end['period']}"
               + (f" ({chg:+.1f}%)" if np.isfinite(chg) else "")
               + f"; the {level:.0%} interval for {end['period']} is {num(end['low'])} to "
               f"{num(end['high'])}.")
    lb = _row(out.diagnostics, "Ljung")
    if lb is not None:
        pts.append("Residuals look like white noise (Ljung-Box, " + pval(lb["p-value"]) + "): the "
                   "model has captured the series' dynamics." if lb["p-value"] >= 0.05 else
                   "**Patterns remain in the residuals** (Ljung-Box, " + pval(lb["p-value"]) + "): "
                   "try other p and q values.")
    pts.append("ARIMA extrapolates past patterns, so it cannot foresee new shocks or policy "
               "changes, and the interval widens the further ahead you look.")
    return pts
