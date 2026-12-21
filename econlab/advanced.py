"""More estimators: IV/2SLS, quantile regression, difference-in-differences,
VAR (Granger, impulse responses, variance decomposition), Johansen, ARIMA.

Like models.py: plain DataFrames in, plain results out, no Streamlit.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from econlab.models import _check_obs, coef_table, complete_rows, stars


def _test_row(name, stat, p, null, df=None):
    return {"Test": name, "Statistic": float(stat), "p-value": float(p),
            "df": "" if df is None else str(df), "Null hypothesis": null,
            "Reject H0 at 5%?": "Yes" if p < 0.05 else "No"}


# --- IV / 2SLS ------------------------------------------------------------------------

IV_COV = {"robust": "Robust (heteroskedasticity)", "unadjusted": "Classical",
          "clustered": "Clustered by entity", "kernel": "HAC (Newey-West)"}
IV_ESTIMATORS = {
    "2sls": "2SLS (two-stage least squares)",
    "liml": "LIML (less biased with weak or many instruments)",
    "gmm": "Efficient GMM (heteroskedasticity-efficient, overidentified models)",
}


@dataclass
class IVOutput:
    result: object
    ols: object
    table: pd.DataFrame
    ols_table: pd.DataFrame
    first_stage: pd.DataFrame
    tests: pd.DataFrame
    stats: pd.DataFrame
    nobs: int
    first_coefs: pd.DataFrame = field(default_factory=pd.DataFrame)
    estimator: str = "2sls"


def iv2sls(df: pd.DataFrame, y: str, endog: list[str], instruments: list[str],
           exog: list[str] | None = None, cov: str = "robust",
           groups: str | None = None, estimator: str = "2sls") -> IVOutput:
    """IV regression by 2SLS, LIML or efficient GMM. Needs at least as many instruments
    as endogenous regressors."""
    from linearmodels.iv import IV2SLS, IVGMM, IVLIML

    exog = exog or []
    if not endog:
        raise ValueError("Pick at least one endogenous regressor.")
    if len(instruments) < len(endog):
        raise ValueError(f"Need at least {len(endog)} instrument(s) for {len(endog)} endogenous "
                         f"regressor(s) (order condition); you gave {len(instruments)}.")
    overlap = set(instruments) & set([y, *endog, *exog])
    if overlap:
        raise ValueError("A variable cannot be both an instrument and in the model: "
                         + ", ".join(sorted(overlap)))
    cols = [y, *endog, *exog, *instruments] + ([groups] if cov == "clustered" and groups else [])
    d = complete_rows(df, list(dict.fromkeys(cols)))
    _check_obs(len(d), 1 + len(endog) + len(exog) + 1, "IV/2SLS")
    X = sm.add_constant(d[exog].astype(float), has_constant="add") if exog else \
        pd.DataFrame({"const": 1.0}, index=d.index)
    kw = {"cov_type": cov}
    if cov == "clustered":
        if not groups:
            raise ValueError("Clustered errors need an entity column (panel data).")
        kw["clusters"] = pd.Series(pd.factorize(d[groups])[0], index=d.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = {"2sls": IV2SLS, "liml": IVLIML, "gmm": IVGMM}[estimator]
        gkw = {}
        if estimator == "gmm":
            gkw = {"weight_type": {"clustered": "clustered", "kernel": "kernel"}.get(cov, "robust")}
            if cov == "clustered":
                gkw["clusters"] = kw["clusters"]
        res = est(d[y].astype(float), X, d[endog].astype(float),
                  d[instruments].astype(float), **gkw).fit(**kw)
        ols = IV2SLS(d[y].astype(float), pd.concat([X, d[endog].astype(float)], axis=1),
                     None, None).fit(**kw)

    fs = res.first_stage.diagnostics.rename(columns={
        "rsquared": "R-squared", "partial.rsquared": "Partial R-squared",
        "shea.rsquared": "Shea R-squared", "f.stat": "First-stage F", "f.pval": "p-value (F)"})
    fs = fs.drop(columns=[c for c in fs.columns if c == "f.dist"])
    fs["Weak instrument?"] = np.where(fs["First-stage F"] < 10, "Yes (F < 10)", "No")

    tests = []
    try:
        wh = res.wu_hausman() if estimator != "gmm" else res.c_stat()
        tests.append(_test_row("Wu-Hausman (endogeneity)" if estimator != "gmm" else
                               "C statistic (endogeneity, GMM)", wh.stat, wh.pval,
                               "the regressors are exogenous (OLS is consistent)", wh.df))
    except Exception:
        pass
    try:  # weak-instrument-robust test (Anderson-Rubin): reduced form y on Z and controls
        Z = pd.concat([X, d[instruments].astype(float)], axis=1)
        rf = sm.OLS(d[y].astype(float), Z)
        if cov == "clustered":
            rf = rf.fit(cov_type="cluster", cov_kwds={"groups": kw["clusters"].values})
        elif cov == "kernel":
            rf = rf.fit(cov_type="HAC", cov_kwds={"maxlags": int(np.floor(4 * (len(d) / 100) ** (2 / 9)))})
        else:
            rf = rf.fit(cov_type="HC1" if cov != "unadjusted" else "nonrobust")
        w = rf.wald_test(" = 0, ".join(instruments) + " = 0", scalar=True, use_f=True)
        tests.append(_test_row("Anderson-Rubin (weak-IV robust)", float(w.statistic), float(w.pvalue),
                               "the endogenous regressors have no effect on y",
                               f"F({len(instruments)}, {int(w.df_denom)})"))
    except Exception:
        pass
    if len(instruments) > len(endog):
        for name, fn in (("Sargan (overidentification)", "sargan"),
                         ("Wooldridge score (robust overid.)", "wooldridge_overid"),
                         ("Hansen J (GMM overidentification)", "j_stat")):
            try:
                if not hasattr(res, fn):
                    continue
                t = getattr(res, fn)
                tests.append(_test_row(name, t.stat, t.pval, "all instruments are valid", t.df))
            except Exception:
                pass
    s = {"Observations": int(res.nobs), "R-squared": res.rsquared,
         "Adjusted R-squared": res.rsquared_adj, "Wald F statistic": res.f_statistic.stat,
         "Prob (Wald)": res.f_statistic.pval}
    if estimator == "liml":
        s["Kappa (LIML)"] = float(res.kappa)
    # First-stage regressions: the instruments' coefficients for each endogenous regressor.
    fcols = {}
    for name, r in res.first_stage.individual.items():
        keep = [v for v in r.params.index if v in instruments]
        fcols[name] = coef_table(r.params[keep], r.std_errors[keep], r.tstats[keep],
                                 r.pvalues[keep], r.conf_int().loc[keep], "z")
    first = pd.concat(fcols, names=["Endogenous regressor", "Instrument"]) if fcols else pd.DataFrame()
    return IVOutput(
        res, ols,
        coef_table(res.params, res.std_errors, res.tstats, res.pvalues, res.conf_int(), "z"),
        coef_table(ols.params, ols.std_errors, ols.tstats, ols.pvalues, ols.conf_int(), "z"),
        fs, pd.DataFrame(tests), pd.DataFrame({"Value": s}), int(res.nobs), first, estimator)


# --- Quantile regression ---------------------------------------------------------------

@dataclass
class QuantOutput:
    tables: dict           # quantile -> coefficient table
    wide: pd.DataFrame     # long table of coef, CI by quantile, for plotting
    ols: pd.DataFrame
    nobs: int
    pseudo_r2: dict


def quantile_reg(df: pd.DataFrame, y: str, xs: list[str],
                 quantiles=(0.1, 0.25, 0.5, 0.75, 0.9)) -> QuantOutput:
    if not xs:
        raise ValueError("Pick at least one explanatory variable.")
    d = complete_rows(df, [y, *xs])
    X = sm.add_constant(d[xs].astype(float), has_constant="add")
    Y = d[y].astype(float)
    _check_obs(len(d), X.shape[1] + 5, "quantile regression")
    tables, rows, pr2 = {}, [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for q in quantiles:
            r = sm.QuantReg(Y, X).fit(q=q, max_iter=5000)
            tables[q] = coef_table(r.params, r.bse, r.tvalues, r.pvalues, r.conf_int())
            pr2[q] = float(r.prsquared)
            ci = r.conf_int()
            for v in r.params.index:
                rows.append({"quantile": q, "variable": v, "coef": r.params[v],
                             "low": ci.loc[v, 0], "high": ci.loc[v, 1]})
        o = sm.OLS(Y, X).fit(cov_type="HC1")
    ols = coef_table(o.params, o.bse, o.tvalues, o.pvalues, o.conf_int())
    return QuantOutput(tables, pd.DataFrame(rows), ols, len(d), pr2)


# --- Difference-in-differences ----------------------------------------------------------

@dataclass
class DiDOutput:
    estimate: pd.DataFrame      # the DiD coefficient(s)
    table: pd.DataFrame         # full coefficient table
    stats: pd.DataFrame
    trends: pd.DataFrame        # mean outcome by group and period
    event: pd.DataFrame | None  # event-study coefficients
    means: pd.DataFrame | None  # 2x2 table of means
    method: str
    nobs: int
    data: pd.DataFrame = field(repr=False, default=None)


def did_setup(df: pd.DataFrame, entity: str, time: str, treated_units=None, start=None,
              treat_col: str | None = None) -> pd.DataFrame:
    """Add `treated` (ever treated), `post` and `D` (treated now) columns.

    Either give treated units plus a common start period, or a 0/1 column that
    switches on when treatment starts (timing may differ across units).
    """
    d = df.copy()
    if treat_col:
        on = pd.to_numeric(d[treat_col], errors="coerce").fillna(0) > 0
        first = d[on].groupby(entity)[time].min()
        d["first_treat"] = d[entity].map(first)
        d["treated"] = d["first_treat"].notna().astype(int)
        d["D"] = ((d["treated"] == 1) & (d[time] >= d["first_treat"])).astype(int)
        starts = first.dropna().unique()
        # One common start: 'post' is calendar time after it for everyone (the classic 2×2).
        # Staggered starts have no common 'post' period; only D is defined.
        d["post"] = (d[time] >= starts[0]).astype(int) if len(starts) == 1 else d["D"]
    else:
        if not treated_units or start is None:
            raise ValueError("Pick the treated units and the period treatment starts.")
        d["treated"] = d[entity].isin(treated_units).astype(int)
        d["first_treat"] = np.where(d["treated"] == 1, start, np.nan)
        d["post"] = (d[time] >= start).astype(int)
        d["D"] = d["treated"] * d["post"]
    if d["treated"].nunique() < 2:
        raise ValueError("Need both treated and untreated (control) units.")
    if d["D"].sum() == 0:
        raise ValueError("No treated observations after the start period.")
    return d


def did(df: pd.DataFrame, entity: str, time: str, y: str, controls: list[str] | None = None,
        treated_units=None, start=None, treat_col: str | None = None,
        method: str = "twfe", window: int = 5) -> DiDOutput:
    """Difference-in-differences.

    method="classic": y = a + b·treated + c·post + δ·treated×post (+ controls), clustered by unit.
    method="twfe":    y = unit FE + time FE + δ·D (+ controls), clustered by unit.
    Both also return mean outcomes by group (parallel-trends check) and an
    event study with leads and lags relative to treatment (reference: one period before).
    """
    from linearmodels.panel import PanelOLS

    controls = controls or []
    base = did_setup(df, entity, time, treated_units, start, treat_col)
    need = [entity, time, y, "treated", "post", "D", "first_treat", *controls]
    d = base[need].copy()
    d = d.dropna(subset=[y, *controls])
    if d.empty:
        raise ValueError("No rows with the outcome and controls all present.")
    if not pd.api.types.is_numeric_dtype(d[time]):
        raise ValueError("Difference-in-differences needs a numeric time column (e.g. year).")

    trends = (d.groupby([time, "treated"])[y].mean().unstack("treated")
                .rename(columns={0: "Control", 1: "Treated"}).reset_index())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "classic":
            if d.loc[d.treated == 1, "first_treat"].nunique() > 1:
                raise ValueError("The classic 2×2 needs one common start period, but treatment "
                                 "starts in different periods here. Use two-way fixed effects, or "
                                 "the Staggered DiD page (Callaway-Sant'Anna).")
            X = d[["treated", "post"]].assign(**{"treated × post": d["treated"] * d["post"]})
            X = sm.add_constant(pd.concat([X, d[controls]], axis=1).astype(float))
            r = sm.OLS(d[y].astype(float), X).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d[entity])[0]})
            table = coef_table(r.params, r.bse, r.tvalues, r.pvalues, r.conf_int(), "z")
            key = "treated × post"
            s = {"Observations": int(r.nobs), "R-squared": r.rsquared,
                 "Treated units": int(d.loc[d.treated == 1, entity].nunique()),
                 "Control units": int(d.loc[d.treated == 0, entity].nunique())}
            m = d.groupby(["treated", "post"])[y].mean().unstack("post")
            means = pd.DataFrame({"Before": m[0], "After": m[1]})
            means.index = ["Control", "Treated"]
            means["Change"] = means["After"] - means["Before"]
            means.loc["Difference (T − C)"] = means.loc["Treated"] - means.loc["Control"]
        else:
            p = d.set_index([entity, time])
            X = p[["D", *controls]].astype(float)
            r = PanelOLS(p[y].astype(float), X, entity_effects=True, time_effects=True,
                         drop_absorbed=True, check_rank=False).fit(cov_type="clustered",
                                                                   cluster_entity=True)
            table = coef_table(r.params, r.std_errors, r.tstats, r.pvalues, r.conf_int())
            key = "D"
            s = {"Observations": int(r.nobs), "R-squared (within)": r.rsquared_within,
                 "Treated units": int(d.loc[d.treated == 1, entity].nunique()),
                 "Control units": int(d.loc[d.treated == 0, entity].nunique())}
            means = None
    est = table.loc[[key]].copy()
    est.index = ["DiD effect (δ)"]
    event = event_study(d, entity, time, y, controls, window)
    return DiDOutput(est, table, pd.DataFrame({"Value": s}), trends, event, means,
                     method, int(s["Observations"]), d)


def event_study(d: pd.DataFrame, entity: str, time: str, y: str, controls: list[str],
                window: int = 5) -> pd.DataFrame | None:
    """Two-way FE regression on leads/lags of treatment; period −1 is the reference.
    Periods beyond ±window are binned into the end points."""
    from linearmodels.panel import PanelOLS

    rel = (d[time] - d["first_treat"]).where(d["treated"] == 1)
    rel = rel.clip(-window, window)
    ks = [int(k) for k in sorted(rel.dropna().unique()) if k != -1]
    if len(ks) < 2:
        return None
    X = pd.DataFrame({f"k={k}": (rel == k).astype(float) for k in ks}, index=d.index)
    X = pd.concat([X, d[controls].astype(float)], axis=1)
    p = pd.concat([d[[entity, time, y]], X], axis=1).set_index([entity, time])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = PanelOLS(p[y].astype(float), p[X.columns], entity_effects=True, time_effects=True,
                         drop_absorbed=True, check_rank=False).fit(cov_type="clustered",
                                                                   cluster_entity=True)
    except Exception:
        return None
    rows = [{"k": -1, "coef": 0.0, "low": 0.0, "high": 0.0, "p-value": np.nan}]
    ci = r.conf_int()
    for k in ks:
        n = f"k={k}"
        if n in r.params.index:
            rows.append({"k": k, "coef": r.params[n], "low": ci.loc[n, "lower"],
                         "high": ci.loc[n, "upper"], "p-value": r.pvalues[n]})
    out = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    pre = out[(out["k"] < -1) & out["p-value"].notna()]
    out.attrs["pretrend_p"] = _joint_pre(r, [f"k={k}" for k in pre["k"]], d[entity].nunique())
    return out


def _joint_pre(res, names: list[str], clusters: int | None = None) -> float:
    """Wald test that all pre-treatment coefficients are zero (parallel pre-trends).

    With clustered errors the statistic is compared with F(q, G-1), as Stata does,
    because the chi-squared version rejects too often when there are few clusters.
    """
    names = [n for n in names if n in res.params.index]
    if not names:
        return np.nan
    b = res.params[names].values
    V = res.cov.loc[names, names].values
    stat = float(b @ np.linalg.pinv(V) @ b)
    q = len(names)
    if clusters and clusters > 1:
        return float(stats.f.sf(stat / q, q, clusters - 1))
    return float(stats.chi2.sf(stat, q))


# --- VAR, Granger, impulse responses, Johansen ------------------------------------------

@dataclass
class VAROutput:
    result: object
    lag: int
    selection: pd.DataFrame
    granger: pd.DataFrame
    irf: pd.DataFrame        # response, impulse, step, value, low, high
    fevd: pd.DataFrame       # variable, step, shock, share
    stable: bool
    diagnostics: pd.DataFrame
    data: pd.DataFrame = field(repr=False)
    roots: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast: pd.DataFrame = field(default_factory=pd.DataFrame)   # step, variable, mean, low, high
    block: pd.DataFrame = field(default_factory=pd.DataFrame)


def var_model(d: pd.DataFrame, cols: list[str], maxlags: int = 4, ic: str = "aic",
              lag: int | None = None, trend: str = "c", steps: int = 10) -> VAROutput:
    from statsmodels.tsa.api import VAR

    if len(cols) < 2:
        raise ValueError("A VAR needs at least two variables.")
    data = complete_rows(d, cols).astype(float).reset_index(drop=True)
    if len(data) < 3 * len(cols) * max(maxlags, lag or 1) + 5:
        raise ValueError(f"Only {len(data)} observations: too few for a VAR with "
                         f"{len(cols)} variables and up to {max(maxlags, lag or 1)} lags. "
                         "Use fewer variables or lags.")
    model = VAR(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = model.select_order(maxlags, trend=trend)
        table = pd.DataFrame({k.upper(): v for k, v in {
            "aic": sel.ics["aic"], "bic": sel.ics["bic"], "hqic": sel.ics["hqic"],
            "fpe": sel.ics["fpe"]}.items()})
        table.index.name = "Lags"
        p = lag if lag else max(1, int(sel.selected_orders[ic]))
        res = model.fit(p, trend=trend)

        rows = []
        for caused, causing in itertools.permutations(cols, 2):
            t = res.test_causality(caused, [causing], kind="f")
            rows.append({"Cause (x)": causing, "Effect (y)": caused, "F statistic": t.test_statistic,
                         "p-value": t.pvalue, "": stars(t.pvalue),
                         "x Granger-causes y at 5%?": "Yes" if t.pvalue < 0.05 else "No"})
        granger = pd.DataFrame(rows)

        ir = res.irf(steps)
        orth, se = ir.orth_irfs, ir.stderr(orth=True)
        irows = []
        for i, resp in enumerate(cols):
            for j, imp in enumerate(cols):
                for h in range(steps + 1):
                    v, s = orth[h, i, j], se[h, i, j]
                    irows.append({"response": resp, "impulse": imp, "step": h, "value": v,
                                  "low": v - 1.96 * s, "high": v + 1.96 * s})
        dec = res.fevd(steps).decomp  # (variable, step, shock)
        frows = [{"variable": cols[i], "step": h + 1, "shock": cols[j], "share": dec[i, h, j]}
                 for i in range(len(cols)) for h in range(dec.shape[1]) for j in range(len(cols))]

    diag = []
    try:
        w = res.test_whiteness(nlags=max(p + 2, 5))
        diag.append({"Test": f"Portmanteau ({max(p + 2, 5)} lags): residual autocorrelation",
                     "Statistic": w.test_statistic, "p-value": w.pvalue,
                     "Null hypothesis": "no residual autocorrelation",
                     "Reject H0 at 5%?": "Yes" if w.pvalue < 0.05 else "No"})
    except Exception:
        pass
    try:
        nt = res.test_normality()
        diag.append({"Test": "Jarque-Bera (joint normality)", "Statistic": nt.test_statistic,
                     "p-value": nt.pvalue, "Null hypothesis": "residuals are normal",
                     "Reject H0 at 5%?": "Yes" if nt.pvalue < 0.05 else "No"})
    except Exception:
        pass
    # Stability: moduli of the companion-matrix eigenvalues (all < 1 means stable).
    eig = np.linalg.eigvals(_companion(res.coefs))
    roots = pd.DataFrame({"Real": eig.real, "Imaginary": eig.imag, "Modulus": np.abs(eig)}
                         ).sort_values("Modulus", ascending=False).reset_index(drop=True)
    roots["Inside unit circle?"] = np.where(roots["Modulus"] < 1, "Yes", "No")
    # Forecasts with 95% intervals.
    fc_rows = []
    try:
        mean, low, high = res.forecast_interval(data.values[-p:], steps, alpha=0.05)
        for h in range(steps):
            for j, c in enumerate(cols):
                fc_rows.append({"step": h + 1, "variable": c, "mean": mean[h, j],
                                "low": low[h, j], "high": high[h, j]})
    except Exception:
        pass
    # Block exogeneity: do all the other variables jointly Granger-cause each one?
    brows = []
    for c in cols:
        others = [o for o in cols if o != c]
        try:
            t = res.test_causality(c, others, kind="wald")
            brows.append({"Equation": c, "Excluded": "all other variables",
                          "χ² statistic": float(t.test_statistic), "df": int(t.df),
                          "p-value": float(t.pvalue), "": stars(t.pvalue)})
        except Exception:
            pass
    return VAROutput(res, p, table, granger, pd.DataFrame(irows), pd.DataFrame(frows),
                     bool(res.is_stable()), pd.DataFrame(diag), data, roots,
                     pd.DataFrame(fc_rows), pd.DataFrame(brows))


def _companion(coefs: np.ndarray) -> np.ndarray:
    """Companion matrix of a VAR(p) from its (p, k, k) coefficient array."""
    p, k, _ = coefs.shape
    top = np.hstack(list(coefs))
    if p == 1:
        return top
    bottom = np.hstack([np.eye(k * (p - 1)), np.zeros((k * (p - 1), k))])
    return np.vstack([top, bottom])


def johansen(d: pd.DataFrame, cols: list[str], det_order: int = 0, k_ar_diff: int = 1):
    """Johansen cointegration test: trace and maximum-eigenvalue statistics by rank."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    if len(cols) < 2:
        raise ValueError("Johansen needs at least two variables.")
    if len(cols) > 12:
        raise ValueError("Johansen critical values are available for up to 12 variables.")
    data = complete_rows(d, cols).astype(float)
    if len(data) < 20:
        raise ValueError(f"Only {len(data)} observations; Johansen needs at least about 20.")
    r = coint_johansen(data.values, det_order, k_ar_diff)
    rows = []
    for i in range(len(cols)):
        rows.append({"H0: rank ≤": i, "Trace": r.lr1[i], "Trace 5% cv": r.cvt[i, 1],
                     "Reject (trace)?": "Yes" if r.lr1[i] > r.cvt[i, 1] else "No",
                     "Max-eigen": r.lr2[i], "Max-eigen 5% cv": r.cvm[i, 1],
                     "Reject (max-eigen)?": "Yes" if r.lr2[i] > r.cvm[i, 1] else "No"})
    table = pd.DataFrame(rows)
    rank = next((i for i in range(len(cols)) if r.lr1[i] <= r.cvt[i, 1]), len(cols))
    return table, rank


# --- ARIMA ----------------------------------------------------------------------------------

@dataclass
class ARIMAOutput:
    result: object
    order: tuple
    table: pd.DataFrame
    stats: pd.DataFrame
    forecast: pd.DataFrame
    fitted: pd.DataFrame
    search: pd.DataFrame
    acf: pd.DataFrame
    diagnostics: pd.DataFrame


def choose_d(y: pd.Series, max_d: int = 2) -> int:
    """Smallest number of differences that makes ADF reject a unit root at 5%."""
    from statsmodels.tsa.stattools import adfuller
    s = y.dropna()
    for dd in range(max_d + 1):
        try:
            if adfuller(s, autolag="AIC", result_object=True).pvalue < 0.05:
                return dd
        except Exception:
            return dd
        s = s.diff().dropna()
    return max_d


def arima(series: pd.Series, order: tuple | None = None, max_p: int = 3, max_q: int = 3,
          d: int | None = None, trend: str | None = None, steps: int = 5,
          alpha: float = 0.05) -> ARIMAOutput:
    """ARIMA(p,d,q). With order=None, d comes from ADF tests and (p,q) from a grid search on AIC.

    `series` should be indexed by period (e.g. year), in order, without gaps.
    """
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import acf, pacf

    y = pd.Series(series, dtype=float).dropna()
    if len(y) < 15:
        raise ValueError(f"Only {len(y)} observations; ARIMA needs at least 15.")
    idx = y.index
    yv = y.reset_index(drop=True)
    search = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if order is None:
            dd = choose_d(yv) if d is None else d
            best = None
            for p_, q_ in itertools.product(range(max_p + 1), range(max_q + 1)):
                tr = trend or ("c" if dd == 0 else "t" if dd == 1 else "n")
                try:
                    r = ARIMA(yv, order=(p_, dd, q_), trend=tr).fit()
                    search.append({"p": p_, "d": dd, "q": q_, "AIC": r.aic, "BIC": r.bic})
                    if best is None or r.aic < best[0]:
                        best = (r.aic, (p_, dd, q_), tr)
                except Exception:
                    continue
            if best is None:
                raise ValueError("No ARIMA model could be estimated for this series.")
            order, tr = best[1], best[2]
        else:
            tr = trend or ("c" if order[1] == 0 else "t" if order[1] == 1 else "n")
        res = ARIMA(yv, order=order, trend=tr).fit()

    table = coef_table(res.params, res.bse, res.tvalues, res.pvalues, res.conf_int(), "z")
    fc = res.get_forecast(steps).summary_frame(alpha=alpha)
    if pd.api.types.is_integer_dtype(idx) or pd.api.types.is_float_dtype(idx):
        step = (idx[-1] - idx[-2]) if len(idx) > 1 else 1
        future = [idx[-1] + step * (i + 1) for i in range(steps)]
    elif isinstance(idx, pd.DatetimeIndex):
        freq = pd.infer_freq(idx) or "YS"
        future = list(pd.date_range(idx[-1], periods=steps + 1, freq=freq)[1:])
    else:
        future = list(range(len(idx), len(idx) + steps))
    forecast = pd.DataFrame({"period": future, "forecast": fc["mean"].values,
                             "low": fc["mean_ci_lower"].values, "high": fc["mean_ci_upper"].values})
    fitted = pd.DataFrame({"period": list(idx), "actual": yv.values,
                           "fitted": res.fittedvalues.values})
    if order[1] > 0:
        fitted.loc[: order[1] - 1, "fitted"] = np.nan  # first fitted values are not meaningful
    nl = min(20, len(yv) // 2 - 1)
    a, aci = acf(yv.diff(order[1]).dropna() if order[1] else yv, nlags=nl, alpha=0.05)
    pa, pci = pacf(yv.diff(order[1]).dropna() if order[1] else yv, nlags=nl, alpha=0.05)
    acf_df = pd.DataFrame({"lag": range(nl + 1), "ACF": a, "PACF": pa,
                           "band": 1.96 / np.sqrt(len(yv))})
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.stats.stattools import jarque_bera
    lags = min(10, len(yv) // 5)
    lb = acorr_ljungbox(res.resid, lags=[lags], model_df=order[0] + order[2], return_df=True)
    jb = jarque_bera(res.resid)
    diag = pd.DataFrame([
        _test_row(f"Ljung-Box Q({lags}) (residual autocorrelation)", lb["lb_stat"].iloc[0],
                  lb["lb_pvalue"].iloc[0], "residuals are white noise"),
        _test_row("Jarque-Bera (normality)", jb[0], jb[1], "residuals are normal"),
    ]).drop(columns="df")
    s = {"Model": f"ARIMA{order}" + ("" if tr == "n" else f" with {'constant' if tr == 'c' else 'drift'}"),
         "Observations": int(res.nobs), "AIC": res.aic, "BIC": res.bic, "Log-likelihood": res.llf,
         "Residual std. dev.": float(np.sqrt(res.params.get("sigma2", np.nan)))}
    return ARIMAOutput(res, order, table, pd.DataFrame({"Value": s}), forecast, fitted,
                       pd.DataFrame(search).sort_values("AIC").reset_index(drop=True)
                       if search else pd.DataFrame(), acf_df, diag)
