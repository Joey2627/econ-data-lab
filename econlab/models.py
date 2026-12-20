"""Econometric models: OLS, unit-root tests, ARDL with bounds test, panel models.

Every function takes plain DataFrames and returns plain results (DataFrames,
dicts, statsmodels/linearmodels result objects), so the same code is used by
the website and by the tests.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews


def stars(p: float) -> str:
    if p is None or np.isnan(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def coef_table(params, se, stat, p, ci: pd.DataFrame | None = None, stat_name="t") -> pd.DataFrame:
    t = pd.DataFrame({"Coefficient": params, "Std. error": se, stat_name: stat, "p-value": p})
    if ci is not None:
        t["CI low (95%)"] = ci.iloc[:, 0]
        t["CI high (95%)"] = ci.iloc[:, 1]
    t[""] = [stars(v) for v in t["p-value"]]
    t.index.name = "Variable"
    return t


def complete_rows(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Rows with every column present; explains which variable is to blame if none are."""
    d = df[cols].replace([np.inf, -np.inf], np.nan)
    out = d.dropna()
    if out.empty:
        counts = d.notna().sum()
        empty = [c for c in cols if counts[c] == 0]
        if empty:
            raise ValueError("No data at all for: " + ", ".join(empty) + ". Drop it or pick "
                             "another country, period or indicator.")
        raise ValueError("No row has all of these variables at once (they cover different "
                         "periods). Values per variable: "
                         + ", ".join(f"{c}: {counts[c]}" for c in cols))
    return out


def _check_obs(n: int, k: int, what: str = "this model"):
    if n <= k:
        raise ValueError(f"Not enough observations for {what}: {n} complete rows "
                         f"for {k} parameters. Pick fewer variables or more data.")


# --- OLS --------------------------------------------------------------------------

COV_TYPES = {
    "HC1": "Robust (HC1, White)",
    "HC3": "Robust (HC3, small samples)",
    "nonrobust": "Classical (homoskedastic)",
    "HAC": "Newey-West (HAC, for time series)",
    "cluster": "Clustered by entity",
}


@dataclass
class OLSOutput:
    result: object
    table: pd.DataFrame
    stats: pd.DataFrame
    diagnostics: pd.DataFrame
    vif: pd.DataFrame
    nobs: int
    data: pd.DataFrame = field(repr=False)


def ols(df: pd.DataFrame, y: str, xs: list[str], cov: str = "HC1",
        hac_lags: int | None = None, groups: str | None = None,
        constant: bool = True, time_series: bool = False) -> OLSOutput:
    if not xs:
        raise ValueError("Pick at least one explanatory variable.")
    if y in xs:
        raise ValueError("The dependent variable cannot also be a regressor.")
    cols = [y, *xs] + ([groups] if cov == "cluster" and groups else [])
    d = complete_rows(df, cols)
    X = sm.add_constant(d[xs], has_constant="add") if constant else d[xs]
    _check_obs(len(d), X.shape[1], "OLS")
    model = sm.OLS(d[y].astype(float), X.astype(float))

    if cov == "HAC":
        lags = hac_lags if hac_lags is not None else int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
        res = model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    elif cov == "cluster":
        if not groups:
            raise ValueError("Clustered errors need an entity column (panel data).")
        res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[groups])[0]})
    else:
        res = model.fit(cov_type=cov)

    table = coef_table(res.params, res.bse, res.tvalues, res.pvalues, res.conf_int(),
                       "z" if cov != "nonrobust" else "t")
    model_stats = pd.DataFrame({"Value": {
        "Observations": int(res.nobs),
        "R-squared": res.rsquared,
        "Adjusted R-squared": res.rsquared_adj,
        "F statistic": float(np.squeeze(res.fvalue)) if res.fvalue is not None else np.nan,
        "Prob (F statistic)": float(np.squeeze(res.f_pvalue)) if res.f_pvalue is not None else np.nan,
        "Root MSE": np.sqrt(res.mse_resid),
        "AIC": res.aic,
        "BIC": res.bic,
        "Log-likelihood": res.llf,
    }})
    return OLSOutput(res, table, model_stats, ols_diagnostics(res, constant, time_series),
                     vif_table(X) if constant else pd.DataFrame(), len(d), d)


def ols_diagnostics(res, constant: bool = True, time_series: bool = False) -> pd.DataFrame:
    """Standard residual tests for an OLS fit (computed on classical residuals).
    `time_series` adds the Breusch-Godfrey test (rows must be in time order)."""
    rows = []
    resid, exog = res.resid, res.model.exog
    if constant and exog.shape[1] > 1:
        lm, lm_p, _, _ = het_breuschpagan(resid, exog)
        rows.append(("Breusch-Pagan (heteroskedasticity)", lm, lm_p,
                     "H0: constant error variance"))
    if constant and 1 < exog.shape[1] <= 12 and len(resid) > exog.shape[1] ** 2:
        try:
            from statsmodels.stats.diagnostic import het_white
            w, w_p, _, _ = het_white(resid, exog)
            rows.append(("White (heteroskedasticity, general form)", w, w_p,
                         "H0: constant error variance"))
        except Exception:
            pass
    jb, jb_p, _, _ = jarque_bera(resid)
    rows.append(("Jarque-Bera (normality)", jb, jb_p, "H0: errors are normal"))
    if time_series:
        try:
            from statsmodels.stats.diagnostic import acorr_breusch_godfrey
            lags = min(4, max(1, int(res.nobs) // 10))
            bg, bg_p, _, _ = acorr_breusch_godfrey(res, nlags=lags)
            rows.append((f"Breusch-Godfrey LM({lags}) (serial correlation)", bg, bg_p,
                         "H0: no serial correlation"))
        except Exception:
            pass
    try:
        reset = linear_reset(res, power=2, use_f=True)
        rows.append(("Ramsey RESET (functional form)", float(reset.statistic), float(reset.pvalue),
                     "H0: no omitted non-linear terms"))
    except Exception:
        pass
    out = pd.DataFrame(rows, columns=["Test", "Statistic", "p-value", "Null hypothesis"])
    out["Reject H0 at 5%?"] = np.where(out["p-value"] < 0.05, "Yes", "No")
    dw = pd.DataFrame([("Durbin-Watson (autocorrelation)", durbin_watson(resid), np.nan,
                        "≈2: none; <2: positive; >2: negative", "")], columns=out.columns)
    return pd.concat([out, dw], ignore_index=True)


def influence(out: OLSOutput, top: int = 15) -> tuple[pd.DataFrame, dict]:
    """The observations that move the estimates most (Cook's distance, leverage,
    studentized residuals), with the usual cut-offs: Cook's D > 4/n, leverage > 2k/n,
    |studentized residual| > 3."""
    res = out.result
    inf = res.get_influence()
    n, k = int(res.nobs), int(res.df_model + (1 if "const" in res.params.index else 0))
    t = pd.DataFrame({"Cook's distance": inf.cooks_distance[0],
                      "Leverage": inf.hat_matrix_diag,
                      "Studentized residual": inf.resid_studentized_external},
                     index=out.data.index)
    cut = {"Cook's distance": 4 / n, "Leverage": 2 * k / n, "Studentized residual": 3.0}
    t["Influential?"] = np.where((t["Cook's distance"] > cut["Cook's distance"])
                                 | (t["Studentized residual"].abs() > 3), "Yes", "No")
    return t.sort_values("Cook's distance", ascending=False).head(top), cut


def standardized_coefs(out: OLSOutput, y: str) -> pd.DataFrame:
    """Beta coefficients (effect of a 1-SD change in x, in SDs of y) and elasticities
    at the means (% change in y for a 1% change in x)."""
    d = out.data
    rows = []
    for x in out.table.index:
        if x == "const" or x not in d.columns:
            continue
        b = out.table.loc[x, "Coefficient"]
        sx, sy = d[x].std(), d[y].std()
        mx, my = d[x].mean(), d[y].mean()
        rows.append({"Variable": x, "Coefficient": b,
                     "Standardized (beta)": b * sx / sy if sy else np.nan,
                     "Elasticity at means": b * mx / my if my else np.nan})
    return pd.DataFrame(rows).set_index("Variable") if rows else pd.DataFrame()


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factors (multicollinearity). Above 10 is a common warning sign."""
    cols = [c for c in X.columns if c != "const"]
    if len(cols) < 2:
        return pd.DataFrame()
    vals = [variance_inflation_factor(X.values.astype(float), X.columns.get_loc(c)) for c in cols]
    return pd.DataFrame({"Variable": cols, "VIF": vals})


# --- Unit-root tests ----------------------------------------------------------

DETERMINISTIC = {"c": "Constant", "ct": "Constant and trend", "n": "None"}


def _clean(series: pd.Series) -> pd.Series:
    s = pd.Series(series, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 8:
        raise ValueError(f"Too few observations ({len(s)}) for a unit-root test; need at least 8.")
    return s


def adf_test(series, regression="c", autolag="AIC", maxlag=None) -> dict:
    """Augmented Dickey-Fuller. H0: unit root (non-stationary)."""
    s = _clean(series)
    r = adfuller(s, maxlag=maxlag, regression=regression, autolag=autolag, result_object=True)
    stat, p, lags, nobs, crit = r.statistic, r.pvalue, r.lags, r.nobs, r.critical_values
    return {"Test": "ADF", "Statistic": stat, "p-value": p, "Lags": lags, "Obs": nobs,
            "1% cv": crit["1%"], "5% cv": crit["5%"], "10% cv": crit["10%"],
            "H0": "unit root", "Stationary at 5%?": "Yes" if p < 0.05 else "No"}


def kpss_test(series, regression="c", nlags="auto") -> dict:
    """KPSS. H0: stationary. (Has no 'no constant' version; uses constant instead.)"""
    s = _clean(series)
    reg = "ct" if regression == "ct" else "c"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stat, p, lags, crit = kpss(s, regression=reg, nlags=nlags)
    bounded = any("p-value" in str(w.message) for w in caught)
    note = ""
    if bounded:
        note = "p ≤ 0.01" if p <= 0.01 else "p ≥ 0.10"
    return {"Test": "KPSS", "Statistic": stat, "p-value": p, "Lags": lags, "Obs": len(s),
            "1% cv": crit["1%"], "5% cv": crit["5%"], "10% cv": crit["10%"],
            "H0": "stationary", "Stationary at 5%?": "No" if p < 0.05 else "Yes", "Note": note}


def za_test(series, regression="c", autolag="AIC", maxlag=None) -> dict:
    """Zivot-Andrews: unit root against stationarity with one structural break."""
    s = _clean(series)
    reg = regression if regression in ("c", "t", "ct") else "c"
    stat, p, crit, lags, bp = zivot_andrews(s.values, maxlag=maxlag, regression=reg,
                                         autolag=autolag)
    idx = s.index[bp] if 0 <= bp < len(s) else bp
    return {"Test": "Zivot-Andrews", "Statistic": stat, "p-value": p, "Lags": lags, "Obs": len(s),
            "1% cv": crit["1%"], "5% cv": crit["5%"], "10% cv": crit["10%"],
            "H0": "unit root (no break)", "Stationary at 5%?": "Yes" if p < 0.05 else "No",
            "Note": f"break at {idx}"}


TESTS = {"ADF": adf_test, "KPSS": kpss_test, "Zivot-Andrews": za_test}


def unit_root_table(d: pd.DataFrame, cols: list[str], tests: list[str], regression="c",
                    autolag="AIC", labels: dict | None = None, maxlag: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run each test on each variable in levels and first differences.

    Returns (all test results, order-of-integration summary).
    """
    labels = labels or {}
    rows, summary = [], []
    for c in cols:
        verdicts = {}
        for form, s in (("Level", d[c]), ("1st difference", d[c].diff())):
            for name in tests:
                try:
                    r = TESTS[name](s, regression=regression, autolag=autolag) if name != "KPSS" \
                        else TESTS[name](s, regression=regression)
                except Exception as err:  # too short, singular matrix, etc.
                    r = {"Test": name, "Note": f"could not run: {err}"}
                rows.append({"Variable": labels.get(c, c), "Form": form, **r})
                verdicts[(form, name)] = r.get("Stationary at 5%?")
        summary.append({"Variable": labels.get(c, c),
                        **{f"{name}": _order(verdicts, name) for name in tests}})
    table = pd.DataFrame(rows)
    order = ["Variable", "Form", "Test", "Statistic", "p-value", "Lags", "Obs",
             "1% cv", "5% cv", "10% cv", "H0", "Stationary at 5%?", "Note"]
    return table[[c for c in order if c in table.columns]], pd.DataFrame(summary)


def _order(verdicts: dict, test: str) -> str:
    lvl, dif = verdicts.get(("Level", test)), verdicts.get(("1st difference", test))
    if lvl == "Yes":
        return "I(0)"
    if dif == "Yes":
        return "I(1)"
    if lvl is None and dif is None:
        return "n/a"
    return "I(2)? (not stationary in differences)"


def panel_unit_root(df: pd.DataFrame, entity: str, time: str, col: str, regression="c",
                    autolag="AIC", difference: bool = False,
                    maxlag: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Fisher-type panel unit-root tests from unit-by-unit ADF p-values.

    Maddala-Wu (1999):  P = -2 Σ ln p_i  ~  χ²(2N)
    Choi (2001):        Z = Σ Φ⁻¹(p_i) / √N  ~  N(0,1)  (reject for large negative Z)
    H0: every unit has a unit root. H1: at least some units are stationary.
    Works with unbalanced panels.
    """
    rows = []
    for unit, g in df.sort_values(time).groupby(entity):
        s = g[col].diff() if difference else g[col]
        try:
            r = adf_test(s, regression=regression, autolag=autolag, maxlag=maxlag)
            rows.append({entity: unit, "ADF statistic": r["Statistic"], "p-value": r["p-value"],
                         "Lags": r["Lags"], "Obs": r["Obs"]})
        except Exception as err:
            rows.append({entity: unit, "Note": f"skipped: {err}"})
    units = pd.DataFrame(rows)
    p = units["p-value"].dropna().clip(1e-12, 1 - 1e-12) if "p-value" in units else pd.Series(dtype=float)
    n = len(p)
    if n < 2:
        raise ValueError("Need at least two units with 8+ observations each for a panel test.")
    P = -2 * np.log(p).sum()
    Z = stats.norm.ppf(p).sum() / np.sqrt(n)
    res = {
        "Units used": n,
        "Fisher ADF (Maddala-Wu) χ²": P, "df": 2 * n,
        "p-value (χ²)": stats.chi2.sf(P, 2 * n),
        "Choi Z (inverse normal)": Z,
        "p-value (Z)": stats.norm.cdf(Z),
    }
    return res, units


# --- ARDL and bounds test ---------------------------------------------------------

TRENDS = {"c": "Constant", "ct": "Constant and trend", "n": "None"}
# Pesaran, Shin & Smith (2001) cases.
BOUNDS_CASES = {
    1: "Case 1: no constant, no trend",
    2: "Case 2: restricted constant, no trend",
    3: "Case 3: unrestricted constant, no trend",
    4: "Case 4: unrestricted constant, restricted trend",
    5: "Case 5: unrestricted constant and trend",
}


@dataclass
class ARDLOutput:
    ardl: object
    uecm: object
    order: dict
    table: pd.DataFrame
    long_run: pd.DataFrame
    ecm: pd.DataFrame
    bounds: dict
    stats: pd.DataFrame
    diagnostics: pd.DataFrame
    data: pd.DataFrame = field(repr=False)


def ardl(d: pd.DataFrame, y: str, xs: list[str], maxlag: int = 4, maxorder: int = 4,
         ic: str = "aic", trend: str = "c", case: int | None = None,
         fixed: dict | None = None) -> ARDLOutput:
    """Fit an ARDL(p, q1, ..., qk), test for cointegration, recover the long run.

    `d` must be one time series in time order without gaps. Lags are chosen by
    `ic` unless `fixed` = {"p": p, x1: q1, ...} gives them.
    """
    from statsmodels.tsa.ardl import ARDL, UECM, ardl_select_order

    if not xs:
        raise ValueError("Pick at least one explanatory variable.")
    data = complete_rows(d.astype({c: float for c in [y, *xs]}), [y, *xs]).reset_index(drop=True)
    need = 1 + max(maxlag, maxorder) * (len(xs) + 1) + 2
    if len(data) < max(15, need):
        raise ValueError(f"Only {len(data)} usable observations; ARDL with these lags needs "
                         f"about {max(15, need)}. Lower the maximum lags or add data.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fixed:
            p = int(fixed["p"])
            order = {x: int(fixed[x]) for x in xs}
            model = ARDL(data[y], p, data[xs], order, trend=trend)
        else:
            sel = ardl_select_order(data[y], maxlag, data[xs], maxorder, trend=trend, ic=ic)
            # The selector can drop a regressor entirely; keep every chosen x
            # in the model with at least lag 0 (as EViews and Stata's ardl do).
            p = max(sel.model.ar_lags or [0])
            dl = sel.model.dl_lags or {}
            order = {x: max(dl[x]) if dl.get(x) else 0 for x in xs}
            model = ARDL(data[y], p, data[xs], order, trend=trend)
        res = model.fit()

        # The UECM needs at least one lag of everything; bump zeros to one.
        p_u = max(p, 1)
        order_u = {x: max(int(q), 1) for x, q in order.items()}
        uecm = UECM(data[y], p_u, data[xs], order_u, trend=trend).fit()

    case = case or {"n": 1, "c": 3, "ct": 5}[trend]
    bt = uecm.bounds_test(case=case)
    cv = bt.critical_values
    bounds = {
        "F statistic": float(bt.statistic), "case": BOUNDS_CASES[case],
        "crit": cv, "p lower (all I(0))": float(bt.pvalue.get("lower", np.nan)),
        "p upper (all I(1))": float(bt.pvalue.get("upper", np.nan)),
    }
    lo5, hi5 = _crit_at(cv, 95)
    bounds["5% bounds"] = (lo5, hi5)
    if bounds["F statistic"] > hi5:
        bounds["verdict"] = "Cointegration: F is above the upper bound at 5%. There is a long-run relationship."
    elif bounds["F statistic"] < lo5:
        bounds["verdict"] = "No cointegration: F is below the lower bound at 5%."
    else:
        bounds["verdict"] = "Inconclusive: F lies between the bounds at 5%. Check the variables' orders of integration."

    table = coef_table(res.params, res.bse, res.tvalues, res.pvalues, res.conf_int())
    long_run = _long_run(uecm, y, xs)
    ecm = _ecm_term(uecm, y)
    nobs = int(res.nobs)
    model_stats = pd.DataFrame({"Value": {
        "Model": f"ARDL({p}, {', '.join(str(order[x]) for x in xs)})",
        "Observations": nobs, "AIC": res.aic, "BIC": res.bic, "HQIC": res.hqic,
        "Log-likelihood": res.llf, "Residual std. dev.": float(np.sqrt(res.sigma2)),
    }})
    return ARDLOutput(res, uecm, {"p": p, **order}, table, long_run, ecm, bounds,
                      model_stats, _ardl_diagnostics(res), data)


def _crit_at(cv: pd.DataFrame, pct) -> tuple[float, float]:
    """Lower/upper critical values at a significance level (cv indexed by percentile)."""
    idx = [i for i in cv.index if abs(float(i) - pct) < 1e-6 or abs(float(i) - (100 - pct)) < 1e-6]
    row = cv.loc[idx[0]] if idx else cv.iloc[len(cv) // 2]
    return float(row["lower"]), float(row["upper"])


def _long_run(uecm, y: str, xs: list[str]) -> pd.DataFrame:
    """Long-run multipliers θ_j = -β_j / φ with delta-method standard errors."""
    names = list(uecm.params.index)
    yl = f"{y}.L1"
    phi = uecm.params[yl]
    cov = uecm.cov_params()
    rows = []
    det = [n for n in names if n in ("const", "trend")]
    for n in [*det, *[f"{x}.L1" for x in xs]]:
        if n not in names:
            continue
        b = uecm.params[n]
        theta = -b / phi
        g = np.zeros(len(names))
        g[names.index(n)] = -1 / phi
        g[names.index(yl)] = b / phi ** 2
        se = float(np.sqrt(g @ cov.values @ g))
        t = theta / se if se > 0 else np.nan
        pv = 2 * stats.t.sf(abs(t), uecm.df_resid) if np.isfinite(t) else np.nan
        rows.append({"Variable": n.replace(".L1", ""), "Coefficient": theta, "Std. error": se,
                     "t": t, "p-value": pv, "": stars(pv)})
    return pd.DataFrame(rows).set_index("Variable")


def _ecm_term(uecm, y: str) -> pd.DataFrame:
    n = f"{y}.L1"
    t = coef_table(uecm.params[[n]], uecm.bse[[n]], uecm.tvalues[[n]], uecm.pvalues[[n]])
    t.index = ["Error-correction term (speed of adjustment)"]
    return t


def _ardl_diagnostics(res) -> pd.DataFrame:
    rows = []
    resid = pd.Series(res.resid).dropna()
    lags = min(4, max(1, len(resid) // 5))
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        lb = acorr_ljungbox(resid, lags=[lags], return_df=True)
        rows.append((f"Ljung-Box Q({lags}) (autocorrelation)", float(lb["lb_stat"].iloc[0]),
                     float(lb["lb_pvalue"].iloc[0]), "H0: no autocorrelation"))
    except Exception:
        pass
    jb, jb_p, _, _ = jarque_bera(resid)
    rows.append(("Jarque-Bera (normality)", jb, jb_p, "H0: errors are normal"))
    try:
        from statsmodels.stats.diagnostic import het_arch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lm, lm_p, _, _ = het_arch(resid, nlags=lags)
        rows.append((f"ARCH LM({lags}) (heteroskedasticity)", lm, lm_p, "H0: no ARCH effects"))
    except Exception:
        pass
    out = pd.DataFrame(rows, columns=["Test", "Statistic", "p-value", "Null hypothesis"])
    out["Reject H0 at 5%?"] = np.where(out["p-value"] < 0.05, "Yes", "No")
    return out


def integration_check(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """ARDL pre-test: the bounds test is valid for I(0) and I(1) regressors, not I(2).

    ADF on the first difference of each variable: if even the difference has a unit
    root, the variable is I(2) and the bounds test's critical values do not apply."""
    rows = []
    for c in cols:
        s = _clean(d[c])
        try:
            lv = adf_test(s)
            df1 = adf_test(s.diff().dropna())
        except Exception:
            continue
        i2 = df1["p-value"] >= 0.05
        rows.append({"Variable": c, "ADF p-value (level)": lv["p-value"],
                     "ADF p-value (difference)": df1["p-value"],
                     "Order": "I(0)" if lv["p-value"] < 0.05 else ("I(2)?" if i2 else "I(1)"),
                     "OK for ARDL?": "No: may be I(2)" if i2 and lv["p-value"] >= 0.05 else "Yes"})
    return pd.DataFrame(rows)


def ardl_ranking(d: pd.DataFrame, y: str, xs: list[str], maxlag: int, maxorder: int,
                 trend: str = "c", ic: str = "aic", top: int = 10) -> pd.DataFrame:
    """The best lag structures by information criterion (lower is better)."""
    from statsmodels.tsa.ardl import ardl_select_order
    data = complete_rows(d.astype({c: float for c in [y, *xs]}), [y, *xs]).reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = ardl_select_order(data[y], maxlag, data[xs], maxorder, trend=trend, ic=ic)
    crit = getattr(sel, ic)   # index: criterion value; values: (p, {x: q or None}), best first
    rows = []
    for val, spec in crit.head(top).items():
        p, dl = spec if isinstance(spec, tuple) and len(spec) == 2 else (spec, {})
        qs = [("–" if (dl or {}).get(x) is None else str((dl or {})[x])) for x in xs]
        rows.append({"Model": f"ARDL({p or 0}, {', '.join(qs)})", ic.upper(): float(val)})
    out = pd.DataFrame(rows).drop_duplicates("Model")
    if len(out):
        out[f"Δ{ic.upper()} vs best"] = out[ic.upper()] - out[ic.upper()].min()
    return out.reset_index(drop=True)


def cusumsq(res) -> pd.DataFrame:
    """CUSUM of squares with approximate 5% bands (variance stability)."""
    from statsmodels.stats.diagnostic import recursive_olsresiduals
    y, X = getattr(res.model, "_y", None), getattr(res.model, "_x", None)
    if y is None or X is None:
        raise ValueError("CUSUM of squares is not available for this model.")
    ols_res = sm.OLS(np.asarray(y), np.asarray(X)).fit()
    rr = np.asarray(recursive_olsresiduals(ols_res)[0])
    k = X.shape[1]
    w = rr[k:]
    w = w[np.isfinite(w)]
    m = len(w)
    if m < 5:
        raise ValueError("Too few observations for CUSUM of squares.")
    s = np.cumsum(w ** 2) / np.sum(w ** 2)
    t = np.arange(1, m + 1)
    c0 = 1.358 / np.sqrt(m / 2)   # Edgerton-Wells / Durbin approx. 5% band
    start = int(res.model.hold_back) if hasattr(res.model, "hold_back") else 0
    nobs = len(y)
    return pd.DataFrame({"row": start + np.arange(nobs - m, nobs), "CUSUMSQ": s,
                         "expected": t / m, "lower": t / m - c0, "upper": t / m + c0})


def cusum(res) -> pd.DataFrame:
    """CUSUM of recursive residuals with 5% bands (Brown, Durbin & Evans 1975)."""
    from statsmodels.stats.diagnostic import recursive_olsresiduals
    y, X = getattr(res.model, "_y", None), getattr(res.model, "_x", None)
    if y is None or X is None:
        raise ValueError("CUSUM is not available for this model.")
    ols_res = sm.OLS(np.asarray(y), np.asarray(X)).fit()
    _, _, _, _, _, cs, ci = recursive_olsresiduals(ols_res)
    ci = np.asarray(ci)
    m = ci.shape[1]
    nobs = len(y)
    # Position in the full data: the estimation sample starts after the lags used up.
    start = int(res.model.hold_back) if hasattr(res.model, "hold_back") else 0
    return pd.DataFrame({"row": start + np.arange(nobs - m, nobs), "CUSUM": np.asarray(cs)[-m:],
                         "lower": ci[0], "upper": ci[1]})


# --- Panel data -------------------------------------------------------------------

PANEL_MODELS = {
    "fe": "Fixed effects (entity)",
    "twfe": "Two-way fixed effects (entity + time)",
    "re": "Random effects",
    "pooled": "Pooled OLS",
    "te": "Time fixed effects",
    "between": "Between estimator",
    "fd": "First differences",
}
PANEL_COV = {
    "clustered": "Clustered by entity",
    "twoway": "Clustered by entity and time",
    "robust": "Robust (White)",
    "kernel": "Driscoll-Kraay (cross-sectional dependence)",
    "unadjusted": "Classical",
}


@dataclass
class PanelOutput:
    result: object
    table: pd.DataFrame
    stats: pd.DataFrame
    nobs: int
    entities: int
    periods: int


def _panel_frame(df, entity, time, y, xs):
    if not xs:
        raise ValueError("Pick at least one explanatory variable.")
    d = complete_rows(df, [entity, time, y, *xs])
    if d.duplicated([entity, time]).any():
        raise ValueError(f"Some {entity}-{time} pairs appear more than once; each unit "
                         "needs one row per period.")
    d = d.set_index([entity, time]).sort_index()
    return d[y].astype(float), d[xs].astype(float)


def _fit_kwargs(cov: str, index: pd.MultiIndex, model: str) -> dict:
    if cov == "clustered":
        return {"cov_type": "clustered", "cluster_entity": True}
    if cov == "twoway":
        if model == "fd":
            raise ValueError("Clustering by time is not available for first differences. "
                             "Use entity clustering or Driscoll-Kraay instead.")
        if model == "re":  # RandomEffects takes explicit cluster codes instead of cluster_time
            clusters = pd.DataFrame({"entity": pd.factorize(index.get_level_values(0))[0],
                                     "time": pd.factorize(index.get_level_values(1))[0]},
                                    index=index)
            return {"cov_type": "clustered", "clusters": clusters}
        return {"cov_type": "clustered", "cluster_entity": True, "cluster_time": True}
    return {"cov_type": cov}


def panel(df: pd.DataFrame, entity: str, time: str, y: str, xs: list[str],
          model: str = "fe", cov: str = "clustered") -> PanelOutput:
    from linearmodels.panel import (BetweenOLS, FirstDifferenceOLS, PanelOLS, PooledOLS,
                                    RandomEffects)

    dep, exog = _panel_frame(df, entity, time, y, xs)
    _check_obs(len(dep), len(xs) + 1, "this panel model")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        const = sm.add_constant(exog, has_constant="add")
        kw = _fit_kwargs(cov, dep.index, model)
        if model == "pooled":
            res = PooledOLS(dep, const).fit(**kw)
        elif model in ("fe", "twfe", "te"):
            res = PanelOLS(dep, const, entity_effects=model in ("fe", "twfe"),
                           time_effects=model in ("twfe", "te"),
                           drop_absorbed=True, check_rank=False).fit(**kw)
        elif model == "re":
            res = RandomEffects(dep, const).fit(**kw)
        elif model == "between":
            res = BetweenOLS(dep, const).fit(cov_type="robust" if cov != "unadjusted" else "unadjusted")
        elif model == "fd":
            res = FirstDifferenceOLS(dep, exog).fit(**kw)
        else:
            raise ValueError(model)

    table = coef_table(res.params, res.std_errors, res.tstats, res.pvalues, res.conf_int())
    if "const" in table.index and pd.isna(table.loc["const", "Std. error"]):
        table = table.drop(index="const")  # an absorbed grand mean has no usable s.e.
    s = {
        "Observations": int(res.nobs),
        "Entities": int(res.entity_info["total"]) if hasattr(res, "entity_info") else np.nan,
        "Periods": int(res.time_info["total"]) if hasattr(res, "time_info") else np.nan,
        "R-squared": res.rsquared,
        "R-squared (within)": res.rsquared_within,
        "R-squared (between)": res.rsquared_between,
        "R-squared (overall)": res.rsquared_overall,
        "F statistic": res.f_statistic.stat,
        "Prob (F statistic)": res.f_statistic.pval,
    }
    if hasattr(res, "f_pooled") and res.f_pooled is not None:
        s["F test: effects = 0 (poolability)"] = res.f_pooled.stat
        s["Prob (poolability F)"] = res.f_pooled.pval
    if model == "re":
        s["Theta (avg.)"] = float(np.asarray(res.theta).mean())
        vd = res.variance_decomposition
        s["Var. share of entity effect (rho)"] = float(vd["Effects"] / (vd["Effects"] + vd["Residual"]))
    n_ent = dep.index.get_level_values(0).nunique()
    n_t = dep.index.get_level_values(1).nunique()
    return PanelOutput(res, table, pd.DataFrame({"Value": s}), int(res.nobs), n_ent, n_t)


def hausman(df: pd.DataFrame, entity: str, time: str, y: str, xs: list[str]) -> dict:
    """Hausman test of fixed vs random effects (classical covariances).

    H0: the entity effects are uncorrelated with the regressors, so random
    effects is consistent and efficient. Rejecting favours fixed effects.
    """
    fe = panel(df, entity, time, y, xs, "fe", "unadjusted").result
    re = panel(df, entity, time, y, xs, "re", "unadjusted").result
    common = [x for x in xs if x in fe.params.index and x in re.params.index]
    b = fe.params[common] - re.params[common]
    V = fe.cov.loc[common, common] - re.cov.loc[common, common]
    stat = float(b.values @ np.linalg.pinv(V.values) @ b.values)
    k = len(common)
    eig = np.linalg.eigvalsh(V.values)
    note = "" if (eig > 0).all() else ("The variance difference is not positive definite, "
                                       "so treat the result with caution.")
    p = stats.chi2.sf(stat, k) if stat >= 0 else np.nan
    comp = pd.DataFrame({"Fixed effects": fe.params[common], "Random effects": re.params[common],
                         "Difference": b, "S.E. of difference": np.sqrt(np.clip(np.diag(V), 0, None))})
    verdict = ("Reject H0 at 5%: use fixed effects." if p < 0.05
               else "Do not reject H0 at 5%: random effects is consistent and more efficient.")
    return {"statistic": stat, "df": k, "p-value": p, "note": note, "comparison": comp,
            "verdict": verdict}


def panel_tests(df: pd.DataFrame, entity: str, time: str, y: str, xs: list[str]) -> pd.DataFrame:
    """Specification tests that decide which panel model and standard errors to use.

    - Breusch-Pagan LM (unbalanced form, Baltagi-Li): are there unit effects at all?
      Rejecting means pooled OLS is inappropriate (use RE or FE).
    - Pesaran CD: are the residuals of different units correlated (common shocks)?
      Rejecting means using Driscoll-Kraay standard errors.
    - Wooldridge test for AR(1) errors: rejecting means clustering by unit is essential.
    """
    from linearmodels.panel import FirstDifferenceOLS, PooledOLS
    dep, exog = _panel_frame(df, entity, time, y, xs)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pooled = PooledOLS(dep, sm.add_constant(exog, has_constant="add")).fit()
    e = pooled.resids
    g = e.groupby(level=0)
    Ti = g.size()
    sum_e = g.sum()
    lm = (Ti.sum() ** 2 / (2 * (Ti * (Ti - 1)).sum())) * ((sum_e ** 2).sum() / (e ** 2).sum() - 1) ** 2
    rows.append({"Test": "Breusch-Pagan LM (random effects)", "Statistic": float(lm),
                 "p-value": float(stats.chi2.sf(lm, 1)), "Null hypothesis": "no unit effects "
                 "(pooled OLS is fine)", "If rejected": "Use random or fixed effects, not pooled OLS."})

    fe = panel(df, entity, time, y, xs, "fe", "unadjusted").result
    r = fe.resids.unstack(level=0)          # periods × units
    units = list(r.columns)
    total, pairs = 0.0, 0
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            ab = r[[units[i], units[j]]].dropna()
            if len(ab) < 3 or ab.iloc[:, 0].std() == 0 or ab.iloc[:, 1].std() == 0:
                continue
            rho = np.corrcoef(ab.iloc[:, 0], ab.iloc[:, 1])[0, 1]
            total += np.sqrt(len(ab)) * rho
            pairs += 1
    if pairs:
        n = len(units)
        cd = np.sqrt(2 / (n * (n - 1))) * total
        rows.append({"Test": "Pesaran CD (cross-sectional dependence)", "Statistic": float(cd),
                     "p-value": float(2 * stats.norm.sf(abs(cd))),
                     "Null hypothesis": "residuals of different units are uncorrelated",
                     "If rejected": "Common shocks hit all units: use Driscoll-Kraay standard errors "
                                    "or time fixed effects."})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fd = FirstDifferenceOLS(dep, exog).fit()
        u = fd.resids
        ul = u.groupby(level=0).shift(1)
        d2 = pd.DataFrame({"u": u, "ul": ul}).dropna()
        clusters = pd.factorize(d2.index.get_level_values(0))[0]
        w = sm.OLS(d2["u"], d2[["ul"]]).fit(cov_type="cluster", cov_kwds={"groups": clusters})
        f = float(((w.params["ul"] + 0.5) / w.bse["ul"]) ** 2)
        n_g = len(set(clusters))
        rows.append({"Test": "Wooldridge (serial correlation in panel)", "Statistic": f,
                     "p-value": float(stats.f.sf(f, 1, max(n_g - 1, 1))),
                     "Null hypothesis": "no first-order autocorrelation",
                     "If rejected": "Errors are serially correlated: cluster by unit (or use "
                                    "Driscoll-Kraay)."})
    except Exception:
        pass
    out = pd.DataFrame(rows)
    out.insert(3, "Reject H0 at 5%?", np.where(out["p-value"] < 0.05, "Yes", "No"))
    return out


def compare_panel(df, entity, time, y, xs, models: list[str], cov: str) -> pd.DataFrame:
    """Side-by-side coefficients (standard errors in parentheses) for several models."""
    cols = {}
    for m in models:
        out = panel(df, entity, time, y, xs, m, cov)
        t = out.table
        cells = {}
        for v in t.index:
            cells[v] = f"{t.loc[v, 'Coefficient']:.4f}{t.loc[v, '']}"
            cells[f"{v} (se)"] = f"({t.loc[v, 'Std. error']:.4f})"
        cells["Observations"] = f"{out.nobs:,}"
        cells["R-squared (within)"] = f"{out.result.rsquared_within:.3f}"
        cols[PANEL_MODELS[m]] = pd.Series(cells)
    table = pd.DataFrame(cols)
    order = []
    for v in ["const", *xs]:
        order += [v, f"{v} (se)"]
    order += ["Observations", "R-squared (within)"]
    table = table.reindex([r for r in order if r in table.index]).fillna("")
    table.index = [i if not i.endswith(" (se)") else "" for i in table.index]
    return table
