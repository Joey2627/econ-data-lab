"""Cointegration and VECM, bootstrap and robust inference, advanced IV.

* Cointegration: VECM (Johansen ML) with weak-exogeneity LR tests, lag and rank
  selection, Engle-Granger and Gregory-Hansen (structural break) tests.
* Bootstrap: wild cluster bootstrap (restricted, WCR), pairs/cluster bootstrap,
  randomization inference for a treatment coefficient.
* IV: weak-instrument diagnostics (Cragg-Donald, Kleibergen-Paap, Stock-Yogo
  critical values) and fixed-effects panel IV.

Like models.py and advanced.py: plain DataFrames in, plain results out, no Streamlit.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg, stats

from econlab.advanced import IVOutput, _companion, _test_row, iv2sls
from econlab.models import _check_obs, coef_table, complete_rows


# =====================================================================================
# 1. Cointegration and VECM
# =====================================================================================

DETERMINISTIC = {
    "n": "No constant or trend (Stata trend(none))",
    "ci": "Constant only inside the cointegrating relation (Stata trend(rconstant))",
    "co": "Unrestricted constant: trends in the levels (Stata trend(constant), the default)",
    "coli": "Unrestricted constant, trend inside the cointegrating relation (Stata trend(rtrend))",
    "colo": "Unrestricted constant and trend: quadratic trends in levels (Stata trend(trend))",
}


def _check_det(deterministic: str) -> str:
    det = (deterministic or "n").lower()
    rest = det
    for tok in ("ci", "co", "li", "lo", "n"):
        rest = rest.replace(tok, "")
    if rest or ("ci" in det and "co" in det) or ("li" in det and "lo" in det):
        raise ValueError(f"Unknown deterministic terms '{deterministic}'. Use one of: "
                         + ", ".join(DETERMINISTIC) + ".")
    return det


def _series(d: pd.DataFrame, cols: list[str], what: str, min_vars: int = 2) -> pd.DataFrame:
    if len(cols) < min_vars:
        raise ValueError(f"{what} needs at least {min_vars} variables.")
    if len(set(cols)) != len(cols):
        raise ValueError("Each variable can be picked only once.")
    return complete_rows(d, list(cols)).astype(float)


@dataclass
class VECMOutput:
    result: object
    rank: int
    k_ar_diff: int
    deterministic: str
    beta: pd.DataFrame        # normalised cointegrating vectors (Relation, Variable)
    alpha: pd.DataFrame       # adjustment coefficients (Equation, Relation)
    short_run: pd.DataFrame   # every equation: alpha, Gamma, deterministic terms
    weak_exog: pd.DataFrame   # LR (restricted Johansen) and Wald tests of alpha_i = 0
    diagnostics: pd.DataFrame
    roots: pd.DataFrame       # companion-matrix eigenvalues
    stable: bool
    irf: pd.DataFrame         # horizon, impulse, response, value (orthogonalised)
    long_run: pd.DataFrame    # impulse, response, value: long-run orthogonalised impact
    forecast: pd.DataFrame    # step, variable, mean, low, high
    stats: pd.DataFrame
    data: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)


def _johansen_moments(Y: np.ndarray, p: int, det: str):
    """R0, R1 of the Johansen reduced-rank regression (Johansen 1995, ch. 6).
    Z0 = dy_t, Z1 = [y_{t-1}, restricted terms], Z2 = [dy_{t-1..t-p}, unrestricted terms]."""
    T_all, K = Y.shape
    dY = np.diff(Y, axis=0)
    T = T_all - 1 - p
    Z0 = dY[p:]
    Z1 = Y[p:-1]
    trend = np.arange(p + 1, T_all, dtype=float)[:, None]
    ones = np.ones((T, 1))
    if "ci" in det:
        Z1 = np.hstack([Z1, ones])
    if "li" in det:
        Z1 = np.hstack([Z1, trend])
    Z2 = [dY[p - i:-i] for i in range(1, p + 1)]
    if "co" in det:
        Z2.append(ones)
    if "lo" in det:
        Z2.append(trend)
    if Z2:
        Z2 = np.hstack(Z2)
        proj = Z2 @ np.linalg.lstsq(Z2, np.hstack([Z0, Z1]), rcond=None)[0]
        R = np.hstack([Z0, Z1]) - proj
        return R[:, :K], R[:, K:], T
    return Z0, Z1, T


def _rrr_eigen(R0: np.ndarray, R1: np.ndarray) -> np.ndarray:
    """Eigenvalues of |lambda S11 - S10 S00^-1 S01| = 0, largest first."""
    T = R0.shape[0]
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    C = np.linalg.cholesky(S11)
    Ci = np.linalg.inv(C)
    M = Ci @ S01.T @ np.linalg.solve(S00, S01) @ Ci.T
    return np.sort(np.linalg.eigvalsh((M + M.T) / 2))[::-1]


def weak_exogeneity_lr(Y: np.ndarray, p: int, det: str, rank: int, i: int) -> tuple[float, int]:
    """LR test of alpha_i = 0 (variable i weakly exogenous for the long-run parameters):
    restricted Johansen estimation with alpha = A psi, A = I without column i
    (Johansen 1995, ch. 8: reduced-rank regression conditional on b = e_i' R0)."""
    R0, R1, T = _johansen_moments(Y, p, det)
    lam = _rrr_eigen(R0, R1)[:rank]
    others = [j for j in range(R0.shape[1]) if j != i]
    b = R0[:, [i]]
    coef = np.linalg.lstsq(b, np.hstack([R0[:, others], R1]), rcond=None)[0]
    Rr = np.hstack([R0[:, others], R1]) - b @ coef
    lam_r = _rrr_eigen(Rr[:, :len(others)], Rr[:, len(others):])[:rank]
    stat = T * float(np.sum(np.log((1 - lam_r) / (1 - lam))))
    return max(stat, 0.0), rank


def vecm(d: pd.DataFrame, cols: list[str], rank: int = 1, k_ar_diff: int = 1,
         deterministic: str = "co", steps: int = 12, whiteness_lags: int | None = None,
         small: bool = True) -> VECMOutput:
    """Vector error-correction model by Johansen maximum likelihood (statsmodels VECM).

    `k_ar_diff` is the number of lagged differences (Stata `vec, lags(p)` uses
    p = k_ar_diff + 1). `deterministic`: "co" = Stata's default trend(constant),
    "ci" = trend(rconstant), "n" = trend(none), "coli" = trend(rtrend), "colo" = trend(trend).
    beta is normalised with the Johansen (Phillips) restriction: the first `rank`
    variables form an identity block. Rows must be in time order.

    `small=True` (Stata's convention) estimates Sigma with divisor T - m, m = parameters
    per equation, for standard errors, Wald tests, impulse responses and forecast
    intervals; the LR tests and the log-likelihood always use the ML Sigma. The
    constant reported in each short-run equation is the full unrestricted intercept
    (nu); Stata splits it into alpha*mu + gamma0 (mu is shown in the beta table as
    "const (implied)", without a standard error, as Stata does)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.vector_ar.vecm import VECM

    det = _check_det(deterministic)
    data = _series(d, cols, "A VECM").reset_index(drop=True)
    K = len(cols)
    if not 1 <= int(rank) < K:
        raise ValueError(f"The cointegrating rank must be between 1 and {K - 1} for {K} "
                         "variables (rank 0 means no cointegration: use a VAR in differences; "
                         f"rank {K} means the variables are stationary: use a VAR in levels).")
    if k_ar_diff < 0:
        raise ValueError("The number of lagged differences cannot be negative.")
    rank, p = int(rank), int(k_ar_diff)
    n_par = K * (K * p + rank + det.count("o")) + rank * (K - rank + det.count("i"))
    if len(data) - p - 1 < n_par / K + 10:
        raise ValueError(f"Only {len(data)} observations: too few for a VECM with {K} variables, "
                         f"{p} lagged differences and rank {rank}. Use fewer lags or variables.")
    z = stats.norm.ppf(0.975)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = VECM(data, k_ar_diff=p, coint_rank=rank, deterministic=det).fit()

    T = res.resid.shape[0]
    m_eq = rank + K * p + len(det.replace("n", "")) // 2
    if T - m_eq < 5:
        raise ValueError(f"Only {T} usable observations for {m_eq} parameters per equation. "
                         "Use fewer lags or variables.")
    sf = np.sqrt(T / (T - m_eq)) if small else 1.0
    ce = [f"_ce{j + 1}" for j in range(rank)]
    if "co" in det:
        nu = res.det_coef[:, 0]
        mu = np.linalg.lstsq(res.alpha, nu, rcond=None)[0]
    # --- beta: identity block for the first `rank` variables has no standard error.
    brows = []
    for j in range(rank):
        for i, v in enumerate(cols):
            b, s = float(res.beta[i, j]), float(res.stderr_beta[i, j]) * sf
            if i < rank:
                s = np.nan
            brows.append((ce[j], v, b, s))
        if "ci" in det or "li" in det:
            names = (["const"] if "ci" in det else []) + (["trend"] if "li" in det else [])
            for m, nm in enumerate(names):
                brows.append((ce[j], nm, float(res.det_coef_coint[m, j]),
                              float(res.stderr_det_coef_coint[m, j]) * sf))
        if "co" in det and "ci" not in det:
            brows.append((ce[j], "const (implied)", float(mu[j]), np.nan))
    bt = pd.DataFrame(brows, columns=["Relation", "Variable", "Coefficient", "Std. error"])
    bt = _ztable(bt.set_index(["Relation", "Variable"]), z)

    # --- alpha and the short-run equations.
    arows, srows = [], []
    gnames = [f"L{lag}.D.{v}" for lag in range(1, p + 1) for v in cols]
    dnames = (["const"] if "co" in det else []) + (["trend"] if "lo" in det else [])
    for i, v in enumerate(cols):
        eq = f"D.{v}"
        for j in range(rank):
            row = (eq, ce[j], float(res.alpha[i, j]), float(res.stderr_alpha[i, j]) * sf)
            arows.append(row)
            srows.append(row)
        for g, nm in enumerate(gnames):
            srows.append((eq, nm, float(res.gamma[i, g]), float(res.stderr_gamma[i, g]) * sf))
        for m, nm in enumerate(dnames):
            srows.append((eq, nm, float(res.det_coef[i, m]), float(res.stderr_det_coef[i, m]) * sf))
    at = _ztable(pd.DataFrame(arows, columns=["Equation", "Relation", "Coefficient", "Std. error"]
                              ).set_index(["Equation", "Relation"]), z)
    sr = _ztable(pd.DataFrame(srows, columns=["Equation", "Variable", "Coefficient", "Std. error"]
                              ).set_index(["Equation", "Variable"]), z)

    # --- weak exogeneity: LR (restricted Johansen ML) and Wald on alpha's row.
    Y = data.values
    wrows = []
    cov_a = _alpha_cov(res, K, rank, p, det)
    for i, v in enumerate(cols):
        lr, df_ = weak_exogeneity_lr(Y, p, det, rank, i)
        wrows.append(_test_row(f"Weak exogeneity of {v} (LR)", lr, stats.chi2.sf(lr, df_),
                               f"{v} does not adjust to the long-run relation(s): alpha({v}) = 0",
                               df_))
    for i, v in enumerate(cols):
        a = res.alpha[i, :]
        if cov_a is not None:
            idx = [i * rank + j for j in range(rank)]
            V = cov_a[np.ix_(idx, idx)]
        else:
            V = np.diag(res.stderr_alpha[i, :] ** 2)
        w = float(a @ np.linalg.solve(V * sf ** 2, a))
        wrows.append(_test_row(f"Weak exogeneity of {v} (Wald)", w, stats.chi2.sf(w, rank),
                               f"{v} does not adjust to the long-run relation(s): alpha({v}) = 0",
                               rank))
    weak = pd.DataFrame(wrows)

    # --- residual diagnostics.
    h = whiteness_lags or max(10, p + 5)
    diag = []
    try:
        wt = res.test_whiteness(nlags=h)
        diag.append(_test_row(f"Portmanteau ({h} lags): residual autocorrelation",
                              wt.test_statistic, wt.pvalue, "no residual autocorrelation", wt.df))
    except Exception:
        pass
    try:
        wt = res.test_whiteness(nlags=h, adjusted=True)
        diag.append(_test_row(f"Adjusted portmanteau ({h} lags)", wt.test_statistic, wt.pvalue,
                              "no residual autocorrelation", wt.df))
    except Exception:
        pass
    for i, v in enumerate(cols):
        lb = acorr_ljungbox(res.resid[:, i], lags=[h])
        diag.append(_test_row(f"Ljung-Box ({h} lags): equation D.{v}",
                              lb["lb_stat"].iloc[0], lb["lb_pvalue"].iloc[0],
                              "no autocorrelation in this equation's residuals", h))
    U = res.resid - res.resid.mean(axis=0)
    W = U @ np.linalg.inv(np.linalg.cholesky(U.T @ U / T)).T     # Lutkepohl standardisation
    for i, v in enumerate(cols):
        sk, ku = np.mean(W[:, i] ** 3), np.mean(W[:, i] ** 4)
        jb = T * (sk ** 2 / 6 + (ku - 3) ** 2 / 24)
        diag.append(_test_row(f"Jarque-Bera: equation D.{v} (orthogonalised)", jb,
                              stats.chi2.sf(jb, 2), "residuals are normal", 2))
    try:
        nt = res.test_normality()
        diag.append(_test_row("Jarque-Bera (joint normality)", nt.test_statistic, nt.pvalue,
                              "residuals are normal", nt.df))
    except Exception:
        pass

    # --- stability: K - rank unit roots are imposed; the rest should be inside.
    eig = np.linalg.eigvals(_companion(res.var_rep))
    roots = pd.DataFrame({"Real": eig.real, "Imaginary": eig.imag, "Modulus": np.abs(eig)}
                         ).sort_values("Modulus", ascending=False).reset_index(drop=True)
    roots["Imposed unit root?"] = ["Yes" if i < K - rank else "No" for i in range(len(roots))]
    free = roots["Modulus"].iloc[K - rank:]
    roots["Inside unit circle?"] = np.where(roots["Modulus"] < 1 - 1e-8, "Yes", "No")
    stable = bool((free < 1 - 1e-6).all())

    # --- orthogonalised impulse responses (Cholesky, variable order = cols).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orth = res.irf(steps).orth_irfs * sf     # (h, response, impulse)
    irows = [{"horizon": hh, "impulse": imp, "response": resp, "value": float(orth[hh, i, j])}
             for hh in range(steps + 1) for j, imp in enumerate(cols)
             for i, resp in enumerate(cols)]
    lr = _long_run_impact(res, K, p) * sf
    lrows = [{"impulse": imp, "response": resp, "value": float(lr[i, j])}
             for j, imp in enumerate(cols) for i, resp in enumerate(cols)]

    fc_rows = []
    try:   # intervals from the MA representation (parameter uncertainty ignored, as Stata)
        mean = res.predict(steps=steps)
        phi = res.ma_rep(steps)
        sig_s = np.asarray(res.sigma_u) * sf ** 2
        mse = np.cumsum([ph @ sig_s @ ph.T for ph in phi[:steps]], axis=0)
        for hh in range(steps):
            for j, c in enumerate(cols):
                se = float(np.sqrt(mse[hh, j, j]))
                fc_rows.append({"step": hh + 1, "variable": c, "mean": float(mean[hh, j]),
                                "se": se, "low": float(mean[hh, j]) - z * se,
                                "high": float(mean[hh, j]) + z * se})
    except Exception:
        pass

    sig = np.asarray(res.sigma_u)
    s = {"Observations (effective)": T, "Variables": K, "Cointegrating rank": rank,
         "Lagged differences (k_ar_diff)": p, "VAR lags in levels (Stata lags())": p + 1,
         "Deterministic terms": DETERMINISTIC.get(det, det),
         "Log-likelihood": float(np.real(res.llf)),
         "Det(Sigma) (ML)": float(np.linalg.det(np.asarray(sig))),
         "Parameters": int(n_par),
         "Sigma divisor": f"T - m = {T - m_eq}" if small else f"T = {T}"}
    return VECMOutput(res, rank, p, det, bt, at, sr, weak, pd.DataFrame(diag), roots, stable,
                      pd.DataFrame(irows), pd.DataFrame(lrows), pd.DataFrame(fc_rows),
                      pd.DataFrame({"Value": s}), data)


def _ztable(t: pd.DataFrame, z: float) -> pd.DataFrame:
    """Add z, p-value, 95% CI and stars to a (Coefficient, Std. error) frame."""
    b, s = t["Coefficient"], t["Std. error"]
    zs = b / s
    p = 2 * stats.norm.sf(np.abs(zs))
    ci = pd.DataFrame({"lo": b - z * s, "hi": b + z * s}, index=t.index)
    out = coef_table(b, s, zs, p, ci, "z")
    out.index.names = t.index.names
    return out


def _alpha_cov(res, K, rank, p, det):
    """Covariance of vec(alpha) row-major (equation i, relation j) from statsmodels'
    covariance of the short-run parameters, if it can be located; else None."""
    try:
        cov = np.asarray(res.cov_params_default)
        n_det = det.count("o")
        # statsmodels orders params equation by equation: [det, alpha, gamma] per equation.
        per = n_det + rank + K * p
        if cov.shape[0] != K * per:
            return None
        idx = [i * per + n_det + j for i in range(K) for j in range(rank)]
        V = cov[np.ix_(idx, idx)]
        se = np.sqrt(np.diag(V)).reshape(K, rank)
        return V if np.allclose(se, res.stderr_alpha, rtol=1e-6) else None
    except Exception:
        return None


def _long_run_impact(res, K, p):
    """Long-run orthogonalised impact, C P with C = beta_perp (alpha_perp' Gamma beta_perp)^-1
    alpha_perp' (Granger representation) and P the Cholesky factor of Sigma_u."""
    a, b = res.alpha, res.beta
    G = np.eye(K)
    for lag in range(p):
        G -= res.gamma[:, lag * K:(lag + 1) * K]
    ap, bp = linalg.null_space(a.T), linalg.null_space(b.T)
    C = bp @ np.linalg.solve(ap.T @ G @ bp, ap.T)
    return C @ np.linalg.cholesky(res.sigma_u)


def vecm_lag_order(d: pd.DataFrame, cols: list[str], maxlags: int = 8,
                   deterministic: str = "co") -> tuple[pd.DataFrame, dict]:
    """Information criteria for the VECM lag length. Returns (table indexed by lagged
    differences, {criterion: chosen k_ar_diff})."""
    from statsmodels.tsa.vector_ar.vecm import select_order

    det = _check_det(deterministic)
    data = _series(d, cols, "Lag selection")
    if len(data) < len(cols) * (maxlags + 1) + 10:
        raise ValueError(f"Only {len(data)} observations: too few to compare up to "
                         f"{maxlags} lags for {len(cols)} variables. Lower the maximum lag.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = select_order(data.values, maxlags, deterministic=det)
    t = pd.DataFrame({k.upper(): v for k, v in sel.ics.items()})
    t.index.name = "Lagged differences"
    chosen = {k.upper(): int(v) for k, v in sel.selected_orders.items()}
    for k, v in chosen.items():
        t[k + " best"] = np.where(t.index == v, "*", "")
    return t, chosen


def coint_rank(d: pd.DataFrame, cols: list[str], k_ar_diff: int = 1, det_order: int = 0,
               signif: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """Johansen rank selection: trace and maximum-eigenvalue statistics with
    critical values (Osterwald-Lenum / MacKinnon-Haug-Michelis via statsmodels).
    det_order: -1 none, 0 constant (Stata trend(constant)), 1 linear trend.
    Returns (table, {"Trace": rank, "Max-eigenvalue": rank})."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    if signif not in (0.10, 0.05, 0.01):
        raise ValueError("The significance level must be 0.10, 0.05 or 0.01.")
    data = _series(d, cols, "Johansen's rank test")
    if len(cols) > 12:
        raise ValueError("Johansen critical values are available for up to 12 variables.")
    if len(data) < 20 + len(cols) * k_ar_diff:
        raise ValueError(f"Only {len(data)} observations; too few for Johansen's test.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = coint_johansen(data.values, det_order, k_ar_diff)
    c = {0.10: 0, 0.05: 1, 0.01: 2}[signif]
    pct = f"{int(signif * 100)}%"
    rows = []
    for i in range(len(cols)):
        rows.append({"H0: rank ≤": i, "Eigenvalue": float(np.real(r.eig[i])),
                     "Trace": float(np.real(r.lr1[i])), f"Trace {pct} cv": float(r.cvt[i, c]),
                     "Reject (trace)?": "Yes" if r.lr1[i] > r.cvt[i, c] else "No",
                     "Max-eigen": float(np.real(r.lr2[i])), f"Max-eigen {pct} cv": float(r.cvm[i, c]),
                     "Reject (max-eigen)?": "Yes" if r.lr2[i] > r.cvm[i, c] else "No"})
    t = pd.DataFrame(rows)
    K = len(cols)
    chosen = {"Trace": next((i for i in range(K) if r.lr1[i] <= r.cvt[i, c]), K),
              "Max-eigenvalue": next((i for i in range(K) if r.lr2[i] <= r.cvm[i, c]), K)}
    return t, chosen


# --- Engle-Granger and Gregory-Hansen ------------------------------------------------------

@dataclass
class CointOutput:
    tests: pd.DataFrame       # test rows with critical values
    table: pd.DataFrame       # long-run (cointegrating) regression
    residuals: pd.Series
    path: pd.DataFrame = field(default_factory=pd.DataFrame)   # GH: statistics by break date
    break_index: object = None


def engle_granger(d: pd.DataFrame, y: str, xs: list[str], trend: str = "c",
                  autolag: str | None = "aic", maxlag: int | None = None) -> CointOutput:
    """Engle-Granger two-step test: ADF on the residuals of the levels regression,
    with MacKinnon (2010) p-values and critical values. trend: "n", "c", "ct", "ctt".
    The levels-regression standard errors are not valid for inference (shown only as a
    description of the long-run relation)."""
    from statsmodels.tsa.stattools import coint

    if not xs:
        raise ValueError("Pick at least one regressor for the cointegrating regression.")
    if y in xs:
        raise ValueError("The dependent variable cannot also be a regressor.")
    if len(xs) > 11:
        raise ValueError("MacKinnon critical values cover at most 12 variables in total.")
    if trend not in ("n", "c", "ct", "ctt"):
        raise ValueError("trend must be 'n', 'c', 'ct' or 'ctt'.")
    data = _series(d, [y, *xs], "Engle-Granger").reset_index(drop=True)
    _check_obs(len(data), len(xs) + 10, "the Engle-Granger test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, cv = coint(data[y], data[xs], trend=trend, autolag=autolag, maxlag=maxlag)
    X = data[xs]
    if trend != "n":
        X = sm.tsa.add_trend(X, trend=trend, prepend=True)
    ols = sm.OLS(data[y], X).fit()
    tests = pd.DataFrame([{**_test_row("Engle-Granger (ADF on residuals)", stat, pval,
                                       "no cointegration (residuals have a unit root)"),
                           "1% cv": float(cv[0]), "5% cv": float(cv[1]), "10% cv": float(cv[2])}])
    return CointOutput(tests, coef_table(ols.params, ols.bse, ols.tvalues, ols.pvalues,
                                         ols.conf_int()), ols.resid)


# Gregory & Hansen (1996, J. Econometrics 70, Table 1): asymptotic critical values
# (1%, 2.5%, 5%, 10%, 97.5%) by number of regressors m and model.
_GH_CV = {
    ("C", 1): ([-5.13, -4.83, -4.61, -4.34, -2.25], [-50.07, -45.01, -40.48, -36.19, -10.63]),
    ("C/T", 1): ([-5.45, -5.21, -4.99, -4.72, -2.72], [-57.28, -52.09, -47.96, -43.22, -15.90]),
    ("C/S", 1): ([-5.47, -5.19, -4.95, -4.68, -2.55], [-57.17, -51.32, -47.04, -41.85, -13.15]),
    ("C", 2): ([-5.44, -5.16, -4.92, -4.69, -2.61], [-57.01, -51.41, -46.98, -42.49, -14.27]),
    ("C/T", 2): ([-5.80, -5.51, -5.29, -5.03, -3.01], [-64.77, -58.57, -53.92, -48.94, -19.19]),
    ("C/S", 2): ([-5.97, -5.73, -5.50, -5.23, -3.12], [-68.21, -63.28, -58.33, -52.85, -19.72]),
    ("C", 3): ([-5.77, -5.50, -5.28, -5.02, -2.96], [-63.64, -57.96, -53.58, -48.65, -18.20]),
    ("C/T", 3): ([-6.05, -5.79, -5.57, -5.33, -3.33], [-70.27, -64.26, -59.76, -54.94, -22.72]),
    ("C/S", 3): ([-6.51, -6.23, -6.00, -5.75, -3.65], [-80.15, -73.53, -68.94, -63.42, -26.64]),
    ("C", 4): ([-6.05, -5.80, -5.56, -5.31, -3.26], [-70.18, -63.92, -59.40, -54.38, -22.04]),
    ("C/T", 4): ([-6.36, -6.07, -5.83, -5.59, -3.59], [-76.95, -70.56, -65.44, -60.12, -26.46]),
    ("C/S", 4): ([-6.92, -6.64, -6.41, -6.17, -4.12], [-90.35, -84.00, -78.52, -72.56, -33.69]),
}
GH_MODELS = {"C": "Level shift", "C/T": "Level shift with trend", "C/S": "Regime shift"}


def _ols_t(y: np.ndarray, X: np.ndarray):
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    df = len(y) - X.shape[1]
    se = np.sqrt(np.diag(XtXi) * (u @ u) / df)
    return b, se, u, df


def _adf_resid(e: np.ndarray, kmax: int, lags: str) -> tuple[float, int]:
    """ADF t statistic (no constant) on cointegrating residuals, following Hansen's own
    code (as in Stata's ghansen): each lag k uses observations k+1..n; AIC/BIC are
    log(SSR/n1) + (k+2) * penalty / n1; "tstat" drops lags from kmax until the last lag
    is significant at 5% (two-sided t); "fixed" uses kmax."""
    n = len(e)
    de = e[1:] - e[:-1]
    best, out = np.inf, (np.nan, 0)
    for k in range(kmax, -1, -1):
        yde = de[k:]
        n1 = len(yde)
        X = np.column_stack([e[k:n - 1]] + [de[k - j:n - 1 - j] for j in range(1, k + 1)])
        b, se, u, df = _ols_t(yde, X)
        t0 = float(b[0] / se[0])
        if lags == "fixed":
            return t0, k
        if lags == "tstat":
            if k == 0 or 2 * stats.t.sf(abs(b[k] / se[k]), df) < 0.05:
                return t0, k
            continue
        pen = 2.0 if lags == "aic" else np.log(n1)
        ic = np.log(u @ u / n1) + (k + 2) * pen / n1
        if ic <= best:
            best, out = ic, (t0, k)
    return out


def _pp_stats(e: np.ndarray) -> tuple[float, float]:
    """Phillips Z_alpha and Z_t on residuals as in Gregory and Hansen's code: quadratic
    spectral kernel, Andrews (1991) AR(1) plug-in bandwidth."""
    n = len(e)
    be = (e[:-1] @ e[1:]) / (e[:-1] @ e[:-1])
    ue = e[1:] - e[:-1] * be
    nu = len(ue)
    bu = (ue[:-1] @ ue[1:]) / (ue[:-1] @ ue[:-1])
    uu = ue[1:] - ue[:-1] * bu
    su = np.mean(uu ** 2)
    a2 = (4 * bu ** 2 * su / (1 - bu) ** 8) / (su / (1 - bu) ** 4)
    bw = 1.3221 * (a2 * nu) ** 0.2
    lam, j = 0.0, 1
    while j <= bw:
        gamma = (ue[:nu - j] @ ue[j:]) / nu
        c = j / bw
        w = (75 / (6 * np.pi * c) ** 2) * (np.sin(1.2 * np.pi * c) / (1.2 * np.pi * c)
                                           - np.cos(1.2 * np.pi * c))
        lam += w * gamma
        j += 1
    s00 = e[:-1] @ e[:-1]
    p = np.sum(e[:-1] * e[1:] - lam) / s00
    sigma2 = (2 * lam + ue @ ue) / nu
    return float(n * (p - 1)), float((p - 1) / np.sqrt(sigma2 / s00))


def gregory_hansen(d: pd.DataFrame, y: str, xs: list[str], model: str = "C",
                   trim: float = 0.15, lags: str = "aic", maxlag: int | None = None,
                   index: str | None = None) -> CointOutput:
    """Gregory-Hansen (1996) residual-based cointegration test allowing one structural
    break at an unknown date. model: "C" (level shift), "C/T" (level shift with trend),
    "C/S" (regime shift: intercept and slopes change). Reports ADF*, Zt* and Za*
    (minimum over break dates in the trimmed range) with the paper's critical values.
    `lags` for the ADF regression: "aic", "bic", "tstat" (general-to-specific, 5%) or
    "fixed" (= maxlag); default maxlag = floor(12 (n/100)^0.25). Zt and Za use a quadratic
    spectral kernel with Andrews' bandwidth. Same algorithm as Hansen's code and Stata's
    `ghansen`. `index`: column with dates to label the break (rows in time order)."""
    model = model.upper()
    if model not in GH_MODELS:
        raise ValueError("model must be 'C' (level shift), 'C/T' (level shift with trend) or "
                         "'C/S' (regime shift).")
    if not xs:
        raise ValueError("Pick at least one regressor for the cointegrating regression.")
    if len(xs) > 4:
        raise ValueError("Gregory-Hansen critical values are tabulated for 1 to 4 regressors.")
    if y in xs:
        raise ValueError("The dependent variable cannot also be a regressor.")
    if not 0.05 <= trim < 0.5:
        raise ValueError("Trimming must be between 0.05 and 0.5 (0.15 is standard).")
    if lags not in ("aic", "bic", "tstat", "fixed"):
        raise ValueError("lags must be 'aic', 'bic', 'tstat' or 'fixed'.")
    data = complete_rows(d, [y, *xs] + ([index] if index else [])).reset_index(drop=True)
    n = len(data)
    if n < 30:
        raise ValueError(f"Only {n} observations; the Gregory-Hansen test needs at least 30.")
    Y = data[y].astype(float).values
    X = data[xs].astype(float).values
    maxlag = int(maxlag) if maxlag is not None else int(np.floor(12 * (n / 100) ** 0.25))
    maxlag = min(maxlag, n // 4)
    tt = np.arange(1, n + 1, dtype=float)
    lo, hi = int(np.floor(trim * n + 0.5)), int(np.floor((1 - trim) * n + 0.5))
    rows = []
    for tb in range(lo, hi + 1):
        phi = (np.arange(1, n + 1) > tb).astype(float)
        parts = [np.ones(n), phi]
        if model == "C/T":
            parts.append(tt)
        parts.append(X)
        if model == "C/S":
            parts.append(X * phi[:, None])
        Z = np.column_stack(parts)
        e = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
        za, zt = _pp_stats(e)
        adf, k = _adf_resid(e, maxlag, lags)
        rows.append({"break": tb, "ADF": adf, "ADF lags": k, "Zt": zt, "Za": za})
    path = pd.DataFrame(rows)
    if index:
        path["date"] = data[index].iloc[path["break"] - 1].values
    cv_t, cv_a = _GH_CV[(model, len(xs))]
    out = []
    for name, col, cv in (("ADF*", "ADF", cv_t), ("Zt*", "Zt", cv_t), ("Za*", "Za", cv_a)):
        k = int(path[col].idxmin())
        stat = float(path[col].iloc[k])
        when = path["date"].iloc[k] if index else int(path["break"].iloc[k])
        out.append({"Test": f"Gregory-Hansen {name} ({GH_MODELS[model]})", "Statistic": stat,
                    "p-value": np.nan, "df": "", "Null hypothesis":
                    "no cointegration (against cointegration with one break)",
                    "Reject H0 at 5%?": "Yes" if stat < cv[2] else "No",
                    "Break (last obs. of regime 1)": when,
                    "1% cv": cv[0], "5% cv": cv[2], "10% cv": cv[3]})
    tests = pd.DataFrame(out)
    # Regression at the ADF* break.
    tb = int(path.loc[path["ADF"].idxmin(), "break"])
    phi = (np.arange(1, n + 1) > tb).astype(float)
    Z = pd.DataFrame({"const": 1.0, "shift (after break)": phi})
    if model == "C/T":
        Z["trend"] = tt
    for i, v in enumerate(xs):
        Z[v] = X[:, i]
    if model == "C/S":
        for i, v in enumerate(xs):
            Z[f"{v} x shift"] = X[:, i] * phi
    ols = sm.OLS(Y, Z).fit()
    return CointOutput(tests, coef_table(ols.params, ols.bse, ols.tvalues, ols.pvalues,
                                         ols.conf_int()), pd.Series(ols.resid), path, tb)


# =====================================================================================
# 2. Bootstrap and robust inference
# =====================================================================================

BOOT_WEIGHTS = {
    "rademacher": "Rademacher (+1/-1 with equal probability)",
    "webb": "Webb six-point (better with fewer than about 12 clusters)",
    "mammen": "Mammen two-point (skewness-matching)",
    "normal": "Standard normal",
}


def _weights(kind: str, G: int, B: int, rng) -> tuple[np.ndarray, bool]:
    """G x B matrix of cluster weights; Rademacher with G <= 12 enumerates all 2^G
    sign patterns (the exact bootstrap distribution)."""
    if kind == "rademacher":
        if G <= 12:
            grid = np.array(list(itertools.product([1.0, -1.0], repeat=G))).T
            return grid, True
        return rng.choice([-1.0, 1.0], size=(G, B)), False
    if kind == "webb":
        pts = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
        return rng.choice(pts, size=(G, B)), False
    if kind == "mammen":
        s5 = np.sqrt(5)
        pts = np.array([-(s5 - 1) / 2, (s5 + 1) / 2])
        return rng.choice(pts, size=(G, B), p=[(s5 + 1) / (2 * s5), (s5 - 1) / (2 * s5)]), False
    if kind == "normal":
        return rng.standard_normal((G, B)), False
    raise ValueError("weights must be one of: " + ", ".join(BOOT_WEIGHTS) + ".")


def _demean(M: np.ndarray, codes: list[np.ndarray], tol: float = 1e-10,
            maxit: int = 10000) -> np.ndarray:
    """Sweep out one or more sets of fixed effects (alternating projections)."""
    M = np.array(M, dtype=float, copy=True)
    one_d = M.ndim == 1
    if one_d:
        M = M[:, None]
    for _ in range(maxit if len(codes) > 1 else 1):
        biggest = 0.0
        for c in codes:
            n = c.max() + 1
            cnt = np.bincount(c, minlength=n)
            means = np.vstack([np.bincount(c, weights=M[:, j], minlength=n)
                               for j in range(M.shape[1])]).T / cnt[:, None]
            M -= means[c]
            biggest = max(biggest, float(np.abs(means).max()) if means.size else 0.0)
        if biggest < tol:
            break
    return M[:, 0] if one_d else M


def _ols_design(df, y, xs, extra, fe, constant=True):
    if not xs:
        raise ValueError("Pick at least one explanatory variable.")
    if y in xs:
        raise ValueError("The dependent variable cannot also be a regressor.")
    cols = list(dict.fromkeys([y, *xs, *[c for c in extra if c], *([fe] if fe else [])]))
    d = complete_rows(df, cols).reset_index(drop=True)
    X = d[xs].astype(float)
    if fe:
        codes = pd.factorize(d[fe])[0]
        Xv = _demean(X.values, [codes])
        yv = _demean(d[y].astype(float).values, [codes])
        names = list(xs)
        n_abs = int(codes.max() + 1)
    else:
        if constant:
            X = sm.add_constant(X, has_constant="add")
        Xv, yv, names, n_abs = X.values, d[y].astype(float).values, list(X.columns), 0
    _check_obs(len(d), Xv.shape[1] + n_abs, "this regression")
    if np.linalg.matrix_rank(Xv) < Xv.shape[1]:
        raise ValueError("The regressors are perfectly collinear (or do not vary within the "
                         "fixed-effect groups). Drop one of them.")
    return d, yv, Xv, names, n_abs


def wild_cluster_bootstrap(df: pd.DataFrame, y: str, xs: list[str], cluster: str, coef: str,
                           h0: float = 0.0, B: int = 999, weights: str = "rademacher",
                           fe: str | None = None, seed: int | None = 12345,
                           level: float = 0.95, ci: bool = True) -> dict:
    """Wild cluster restricted (WCR) bootstrap-t test of H0: coef = h0 (Cameron, Gelbach and
    Miller 2008), the method of Stata's `boottest`. The null is imposed when generating
    the bootstrap samples; the statistic is the cluster-robust t. With Rademacher weights
    and G <= 12 clusters all 2^G sign patterns are enumerated (exact, ignores B and seed).
    `fe` absorbs one set of fixed effects (best nested in the clusters, e.g. entity
    effects with entity clustering). The confidence interval inverts the test: all h0 with
    bootstrap p-value above 1 - level. The p-value counts draws with |t*| > |t|; draws that
    tie with t exactly (the all-ones sign pattern) are not counted, as in boottest.

    Returns a dict: coefficient, std_error (CRV1), t, p_value (symmetric bootstrap),
    p_value_equal_tail, ci_low, ci_high, clusters, draws, enumerated, weights, h0,
    p_value_analytic (t with G-1 df)."""
    if cluster in xs or cluster == y:
        raise ValueError("The cluster variable cannot be in the regression.")
    if coef not in xs:
        raise ValueError(f"'{coef}' is not one of the regressors.")
    if B < 99:
        raise ValueError("Use at least 99 bootstrap replications (999 or more for a paper).")
    if not 0.5 < level < 1:
        raise ValueError("The confidence level must be between 0.5 and 1 (e.g. 0.95).")
    d, yv, X, names, n_abs = _ols_design(df, y, xs, [cluster], fe)
    g = pd.factorize(d[cluster])[0]
    G = int(g.max() + 1)
    if G < 4:
        raise ValueError(f"Only {G} clusters: the wild cluster bootstrap needs at least 4 "
                         "(and is most useful with roughly 5 to 50).")
    N, k = X.shape
    j = names.index(coef)
    XtXi = np.linalg.inv(X.T @ X)
    a = (XtXi @ X.T)[j]                                   # beta_j = a @ y
    bhat = float(a @ yv)
    uhat = yv - X @ (XtXi @ X.T @ yv)
    kdf = k + (1 if n_abs else 0)
    c = G / (G - 1) * (N - 1) / (N - kdf)
    se = float(np.sqrt(c * np.sum(np.bincount(g, weights=a * uhat, minlength=G) ** 2)))

    Xr = np.delete(X, j, axis=1)
    xj = X[:, j]
    if Xr.shape[1]:
        Pr = np.linalg.lstsq(Xr, np.column_stack([yv, xj]), rcond=None)[0]
        u0, mj = yv - Xr @ Pr[:, 0], xj - Xr @ Pr[:, 1]
    else:
        u0, mj = yv.copy(), xj.copy()
    Cg = np.vstack([np.bincount(g, weights=a * X[:, m], minlength=G) for m in range(k)]).T
    rng = np.random.default_rng(seed)
    V, enumerated = _weights(weights, G, B, rng)

    def tstats(h):
        ut = u0 - h * mj                                   # restricted residuals
        w = np.bincount(g, weights=a * ut, minlength=G)
        Q = XtXi @ np.vstack([np.bincount(g, weights=X[:, m] * ut, minlength=G)
                              for m in range(k)])         # k x G
        S = w[:, None] * V - Cg @ (Q @ V)
        num = w @ V
        den = np.sqrt(c * np.sum(S ** 2, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            return num / den, (bhat - h) / se

    def pvals(h):
        ts, t0 = tstats(h)
        ts = ts[np.isfinite(ts)]
        tol = 1e-9 * max(1.0, abs(t0))      # draws tying with t (e.g. all weights = 1)
        sym = float(np.mean(np.abs(ts) > abs(t0) + tol))   # do not count, as boottest
        lo, hi = np.mean(ts < t0 - tol), np.mean(ts > t0 + tol)
        return sym, float(min(1.0, 2 * min(lo, hi))), t0

    p, p_eq, t0 = pvals(h0)
    lo_ci = hi_ci = np.nan
    if ci:
        alpha = 1 - level

        def edge(direction):
            inside = bhat
            step = max(se, 1e-12 * max(1.0, abs(bhat)))
            outside = bhat + direction * step
            for _ in range(60):
                if pvals(outside)[0] <= alpha:
                    break
                inside, outside = outside, bhat + direction * (abs(outside - bhat) * 2)
            else:
                return np.inf * direction
            for _ in range(60):
                mid = (inside + outside) / 2
                if pvals(mid)[0] > alpha:
                    inside = mid
                else:
                    outside = mid
                if abs(outside - inside) <= 1e-9 * max(se, 1e-12):
                    break
            return (inside + outside) / 2
        lo_ci, hi_ci = edge(-1), edge(1)
    return {"coefficient": bhat, "std_error": se, "t": float(t0), "h0": h0,
            "p_value": p, "p_value_equal_tail": p_eq,
            "p_value_analytic": float(2 * stats.t.sf(abs(t0), G - 1)),
            "ci_low": float(lo_ci), "ci_high": float(hi_ci), "level": level,
            "clusters": G, "draws": int(V.shape[1]), "enumerated": enumerated,
            "weights": weights, "fixed_effects": fe or ""}


def wild_bootstrap_table(df: pd.DataFrame, y: str, xs: list[str], cluster: str,
                         coefs: list[str] | None = None, B: int = 999,
                         weights: str = "rademacher", fe: str | None = None,
                         seed: int | None = 12345, level: float = 0.95) -> pd.DataFrame:
    """Coefficient table with cluster-robust s.e. and wild-cluster-bootstrap p-values and
    confidence intervals (one WCR bootstrap per coefficient)."""
    rows, idx = [], []
    for v in coefs or xs:
        r = wild_cluster_bootstrap(df, y, xs, cluster, v, 0.0, B, weights, fe, seed, level)
        rows.append(r)
        idx.append(v)
    t = coef_table(pd.Series([r["coefficient"] for r in rows], index=idx),
                   pd.Series([r["std_error"] for r in rows], index=idx),
                   pd.Series([r["t"] for r in rows], index=idx),
                   pd.Series([r["p_value"] for r in rows], index=idx),
                   pd.DataFrame({"lo": [r["ci_low"] for r in rows],
                                 "hi": [r["ci_high"] for r in rows]}, index=idx))
    t = t.rename(columns={"p-value": "Bootstrap p-value",
                          "CI low (95%)": f"Boot. CI low ({level:.0%})",
                          "CI high (95%)": f"Boot. CI high ({level:.0%})"})
    t.insert(3, "Analytic p-value (t, G-1 df)", [r["p_value_analytic"] for r in rows])
    t.attrs.update({"clusters": rows[0]["clusters"], "draws": rows[0]["draws"],
                    "enumerated": rows[0]["enumerated"], "weights": weights})
    return t


def bootstrap_table(df: pd.DataFrame, y: str, xs: list[str], cluster: str | None = None,
                    B: int = 999, seed: int | None = 12345, level: float = 0.95,
                    constant: bool = True) -> pd.DataFrame:
    """Pairs bootstrap of OLS (resampling observations, or whole clusters if `cluster` is
    given): bootstrap standard errors, normal-based z and p-values (as Stata's `bootstrap`),
    percentile confidence intervals, and the analytic robust s.e. for comparison.
    Draws that make the regressors collinear are skipped (their number is in .attrs)."""
    if B < 50:
        raise ValueError("Use at least 50 bootstrap replications (999 or more for a paper).")
    if not 0.5 < level < 1:
        raise ValueError("The confidence level must be between 0.5 and 1 (e.g. 0.95).")
    d, yv, X, names, _ = _ols_design(df, y, xs, [cluster] if cluster else [], None, constant)
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    if cluster:
        g = pd.factorize(d[cluster])[0]
        G = int(g.max() + 1)
        if G < 10:
            raise ValueError(f"Only {G} clusters: a cluster pairs bootstrap is unreliable with "
                             "fewer than about 10. Use the wild cluster bootstrap instead.")
        members = [np.flatnonzero(g == i) for i in range(G)]
        fit = sm.OLS(yv, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    else:
        G = len(d)
        fit = sm.OLS(yv, X).fit(cov_type="HC1")
    rng = np.random.default_rng(seed)
    draws, failed = [], 0
    for _ in range(B):
        pick = rng.integers(0, G, G)
        rows = np.concatenate([members[i] for i in pick]) if cluster else pick
        Xb = X[rows]
        if np.linalg.matrix_rank(Xb) < X.shape[1]:
            failed += 1
            continue
        draws.append(np.linalg.lstsq(Xb, yv[rows], rcond=None)[0])
    if len(draws) < B / 2:
        raise ValueError("Most bootstrap samples had collinear regressors (e.g. a rare dummy). "
                         "Drop that variable or use the wild bootstrap.")
    D = np.array(draws)
    bse = D.std(axis=0, ddof=1)
    z = beta / bse
    a = (1 - level) / 2
    ci = pd.DataFrame({"lo": np.quantile(D, a, axis=0), "hi": np.quantile(D, 1 - a, axis=0)},
                      index=names)
    t = coef_table(pd.Series(beta, index=names), pd.Series(bse, index=names),
                   pd.Series(z, index=names), pd.Series(2 * stats.norm.sf(np.abs(z)), index=names),
                   ci, "z")
    t = t.rename(columns={"Std. error": "Bootstrap s.e.",
                          "CI low (95%)": f"Percentile CI low ({level:.0%})",
                          "CI high (95%)": f"Percentile CI high ({level:.0%})"})
    t.insert(2, "Analytic s.e." + (" (clustered)" if cluster else " (HC1)"), np.asarray(fit.bse))
    t.attrs.update({"replications": len(draws), "failed": failed,
                    "resampled": "clusters" if cluster else "observations", "units": G})
    return t


def randomization_inference(df: pd.DataFrame, entity: str, time: str, y: str, treat: str,
                            controls: list[str] | None = None, B: int = 999,
                            seed: int | None = 12345, time_effects: bool = True) -> dict:
    """Randomization (permutation) inference for a DiD treatment coefficient estimated by
    two-way fixed effects. The treatment assignment is permuted across units, keeping the
    timing structure: if treatment is absorbing (switches on once and stays on), adoption
    dates are reshuffled among units (never-treated units keep 'never'); otherwise, on a
    balanced panel, whole treatment paths are reshuffled. p-value = share of permuted
    |coefficients| >= |observed| (as Stata's `ritest`); `p_value_plus1` adds the observed
    assignment, (c + 1) / (B + 1).

    Returns a dict: coefficient, p_value, p_value_plus1, draws (array of permuted
    coefficients), B, scheme, units, treated_units."""
    controls = controls or []
    if treat in controls or y in controls or treat == y:
        raise ValueError("The outcome, treatment and controls must be different variables.")
    if B < 99:
        raise ValueError("Use at least 99 permutations (999 or more for a paper).")
    d = complete_rows(df, list(dict.fromkeys([entity, time, y, treat, *controls])))
    if d.duplicated([entity, time]).any():
        raise ValueError(f"Some {entity}-{time} pairs appear more than once; each unit "
                         "needs one row per period.")
    if not d[treat].isin([0, 1]).all():
        raise ValueError(f"The treatment '{treat}' must be a 0/1 indicator (treated and "
                         "after treatment started).")
    d = d.sort_values([entity, time]).reset_index(drop=True)
    ei = pd.factorize(d[entity])[0]
    ti_codes, t_levels = pd.factorize(d[time], sort=True)
    codes = [ei, ti_codes] if time_effects else [ei]
    D = d[treat].astype(float).values
    nunit = int(ei.max() + 1)
    if D.min() == D.max():
        raise ValueError("The treatment indicator does not vary, so there is nothing to test.")
    yv = _demean(d[y].astype(float).values, codes)
    W = _demean(d[controls].astype(float).values, codes) if controls else None

    def coef(Dv):
        Dt = _demean(Dv, codes)
        if W is not None:
            Dt = Dt - W @ np.linalg.lstsq(W, Dt, rcond=None)[0]
        den = Dt @ Dt
        return float(Dt @ yv / den) if den > 1e-12 else np.nan

    yv_res = yv if W is None else yv - W @ np.linalg.lstsq(W, yv, rcond=None)[0]
    yv = yv_res
    b0 = coef(D)
    if not np.isfinite(b0):
        raise ValueError("The treatment is absorbed by the fixed effects (no variation left).")
    # adoption timing per unit
    diffs = pd.Series(D).groupby(ei).diff().fillna(0)
    absorbing = bool((diffs >= 0).all())
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    if absorbing:
        first = np.full(nunit, np.inf)
        on = D > 0
        np.minimum.at(first, ei[on], ti_codes[on].astype(float))
        # units treated from their first observed period stay a valid 'adoption date'
        for b in range(B):
            perm = rng.permutation(first)
            draws[b] = coef((ti_codes >= perm[ei]).astype(float))
        scheme = "adoption dates permuted across units"
    else:
        counts = np.bincount(ei)
        if counts.min() != counts.max() or counts[0] != len(t_levels):
            raise ValueError("The treatment switches off for some units and the panel is "
                             "unbalanced: permutation needs a balanced panel in that case.")
        paths = D.reshape(nunit, -1)
        for b in range(B):
            draws[b] = coef(paths[rng.permutation(nunit)].ravel())
        scheme = "whole treatment paths permuted across units"
    ok = draws[np.isfinite(draws)]
    c = int(np.sum(np.abs(ok) >= abs(b0) - 1e-12 * max(1.0, abs(b0))))
    return {"coefficient": b0, "p_value": c / len(ok), "p_value_plus1": (c + 1) / (len(ok) + 1),
            "draws": ok, "B": len(ok), "scheme": scheme, "units": nunit,
            "treated_units": int(pd.Series(D).groupby(ei).max().sum())}


# =====================================================================================
# 3. Advanced IV
# =====================================================================================

# Stock and Yogo (2005) critical values for the Cragg-Donald F, as tabulated in ivreg2
# (Baum, Schaffer and Stillman), for L2 = 1..30 excluded instruments (row) and K1
# endogenous regressors; '.' = not defined. 2SLS bias needs L2 >= K1 + 2.
_SY = {
    ('2SLS bias 5%', 1): ". . 13.91 16.85 18.37 19.28 19.86 20.25 20.53 20.74 20.9 21.01 21.1 21.18 21.23 21.28 21.31 21.34 21.36 21.38 21.39 21.4 21.41 21.41 21.42 21.42 21.42 21.42 21.42 21.42",
    ('2SLS bias 5%', 2): ". . . 11.04 13.97 15.72 16.88 17.7 18.3 18.76 19.12 19.4 19.64 19.83 19.98 20.12 20.23 20.33 20.41 20.48 20.54 20.6 20.65 20.69 20.73 20.76 20.79 20.82 20.84 20.86",
    ('2SLS bias 5%', 3): ". . . . 9.53 12.2 13.95 15.18 16.1 16.8 17.35 17.8 18.17 18.47 18.73 18.94 19.13 19.29 19.44 19.56 19.67 19.77 19.86 19.94 20.01 20.07 20.13 20.18 20.23 20.27",
    ('2SLS bias 10%', 1): ". . 9.08 10.27 10.83 11.12 11.29 11.39 11.46 11.49 11.51 11.52 11.52 11.52 11.51 11.5 11.49 11.48 11.46 11.45 11.44 11.42 11.41 11.4 11.38 11.37 11.36 11.34 11.33 11.32",
    ('2SLS bias 10%', 2): ". . . 7.56 8.78 9.48 9.92 10.22 10.43 10.58 10.69 10.78 10.84 10.89 10.93 10.96 10.99 11 11.02 11.03 11.04 11.05 11.05 11.05 11.06 11.06 11.06 11.05 11.05 11.05",
    ('2SLS bias 10%', 3): ". . . . 6.61 7.77 8.5 9.01 9.37 9.64 9.85 10.01 10.14 10.25 10.33 10.41 10.47 10.52 10.56 10.6 10.63 10.65 10.68 10.7 10.71 10.73 10.74 10.75 10.76 10.77",
    ('2SLS bias 20%', 1): ". . 6.46 6.71 6.77 6.76 6.73 6.69 6.65 6.61 6.56 6.53 6.49 6.45 6.42 6.39 6.36 6.33 6.31 6.28 6.26 6.24 6.22 6.2 6.18 6.16 6.14 6.13 6.11 6.09",
    ('2SLS bias 20%', 2): ". . . 5.57 5.91 6.08 6.16 6.2 6.22 6.23 6.23 6.22 6.21 6.2 6.19 6.17 6.16 6.14 6.13 6.11 6.1 6.08 6.07 6.06 6.05 6.03 6.02 6.01 6 5.99",
    ('2SLS bias 20%', 3): ". . . . 4.99 5.35 5.56 5.69 5.78 5.83 5.87 5.9 5.92 5.93 5.94 5.94 5.94 5.94 5.94 5.93 5.93 5.92 5.92 5.91 5.9 5.9 5.89 5.88 5.88 5.87",
    ('2SLS bias 30%', 1): ". . 5.39 5.34 5.25 5.15 5.07 4.99 4.92 4.86 4.8 4.75 4.71 4.67 4.63 4.59 4.56 4.53 4.51 4.48 4.46 4.43 4.41 4.39 4.37 4.35 4.34 4.32 4.31 4.29",
    ('2SLS bias 30%', 2): ". . . 4.73 4.79 4.78 4.76 4.73 4.69 4.66 4.62 4.59 4.56 4.53 4.5 4.48 4.45 4.43 4.41 4.39 4.37 4.35 4.33 4.32 4.3 4.29 4.27 4.26 4.24 4.23",
    ('2SLS bias 30%', 3): ". . . . 4.3 4.4 4.44 4.46 4.46 4.45 4.44 4.42 4.41 4.39 4.37 4.36 4.34 4.32 4.31 4.29 4.28 4.27 4.25 4.24 4.23 4.21 4.2 4.19 4.18 4.17",
    ('2SLS size 10%', 1): "16.38 19.93 22.3 24.58 26.87 29.18 31.5 33.84 36.19 38.54 40.9 43.27 45.64 48.01 50.39 52.77 55.15 57.53 59.92 62.3 64.69 67.07 69.46 71.85 74.24 76.62 79.01 81.4 83.79 86.17",
    ('2SLS size 10%', 2): ". 7.03 13.43 16.87 19.45 21.68 23.72 25.64 27.51 29.32 31.11 32.88 34.62 36.36 38.08 39.8 41.51 43.22 44.92 46.62 48.31 50.01 51.7 53.39 55.07 56.76 58.45 60.13 61.82 63.51",
    ('2SLS size 15%', 1): "8.96 11.59 12.83 13.96 15.09 16.23 17.38 18.54 19.71 20.88 22.06 23.24 24.42 25.61 26.8 27.99 29.19 30.38 31.58 32.77 33.97 35.17 36.37 37.57 38.77 39.97 41.17 42.37 43.57 44.78",
    ('2SLS size 15%', 2): ". 4.58 8.18 9.93 11.22 12.33 13.34 14.31 15.24 16.16 17.06 17.95 18.84 19.72 20.6 21.48 22.35 23.22 24.09 24.96 25.82 26.69 27.56 28.42 29.29 30.15 31.02 31.88 32.74 33.61",
    ('2SLS size 20%', 1): "6.66 8.75 9.54 10.26 10.98 11.72 12.48 13.24 14.01 14.78 15.56 16.35 17.14 17.93 18.72 19.51 20.31 21.1 21.9 22.7 23.5 24.3 25.1 25.9 26.71 27.51 28.31 29.12 29.92 30.72",
    ('2SLS size 20%', 2): ". 3.95 6.4 7.54 8.38 9.1 9.77 10.41 11.03 11.65 12.25 12.86 13.45 14.05 14.65 15.24 15.83 16.42 17.02 17.61 18.2 18.79 19.38 19.97 20.56 21.15 21.74 22.33 22.92 23.51",
    ('2SLS size 25%', 1): "5.53 7.25 7.8 8.31 8.84 9.38 9.93 10.5 11.07 11.65 12.23 12.82 13.41 14 14.6 15.19 15.79 16.39 16.99 17.6 18.2 18.8 19.41 20.01 20.61 21.22 21.83 22.43 23.04 23.65",
    ('2SLS size 25%', 2): ". 3.63 5.45 6.28 6.89 7.42 7.91 8.39 8.85 9.31 9.77 10.22 10.68 11.13 11.58 12.03 12.49 12.94 13.39 13.84 14.29 14.74 15.19 15.64 16.1 16.55 17 17.45 17.9 18.35",
    ('LIML size 10%', 1): "16.38 8.68 6.46 5.44 4.84 4.45 4.18 3.97 3.81 3.68 3.58 3.5 3.42 3.36 3.31 3.27 3.24 3.2 3.18 3.21 3.39 3.57 3.68 3.75 3.79 3.82 3.85 3.86 3.87 3.88",
    ('LIML size 10%', 2): ". 7.03 5.44 4.72 4.32 4.06 3.9 3.78 3.7 3.64 3.6 3.58 3.56 3.55 3.54 3.55 3.55 3.56 3.57 3.58 3.59 3.6 3.62 3.64 3.65 3.67 3.74 3.87 4.02 4.12",
    ('LIML size 15%', 1): "8.96 5.33 4.36 3.87 3.56 3.34 3.18 3.04 2.93 2.84 2.76 2.69 2.63 2.57 2.52 2.48 2.44 2.41 2.37 2.34 2.32 2.29 2.27 2.25 2.24 2.22 2.21 2.2 2.19 2.18",
    ('LIML size 15%', 2): ". 4.58 3.81 3.39 3.13 2.95 2.83 2.73 2.66 2.6 2.55 2.52 2.48 2.46 2.44 2.42 2.41 2.4 2.39 2.38 2.38 2.37 2.37 2.37 2.37 2.38 2.38 2.38 2.39 2.39",
    ('LIML size 20%', 1): "6.66 4.42 3.69 3.3 3.05 2.87 2.73 2.63 2.54 2.46 2.4 2.34 2.29 2.25 2.21 2.18 2.14 2.11 2.09 2.06 2.04 2.02 2 1.98 1.96 1.95 1.93 1.92 1.9 1.89",
    ('LIML size 20%', 2): ". 3.95 3.32 2.99 2.78 2.63 2.52 2.43 2.36 2.3 2.25 2.21 2.17 2.14 2.11 2.09 2.07 2.05 2.03 2.02 2.01 1.99 1.98 1.98 1.97 1.96 1.96 1.95 1.95 1.95",
    ('LIML size 25%', 1): "5.53 3.92 3.32 2.98 2.77 2.61 2.49 2.39 2.32 2.25 2.19 2.14 2.1 2.06 2.03 2 1.97 1.94 1.92 1.9 1.88 1.86 1.84 1.83 1.81 1.8 1.78 1.77 1.76 1.75",
    ('LIML size 25%', 2): ". 3.63 3.09 2.79 2.6 2.46 2.35 2.27 2.2 2.14 2.09 2.05 2.02 1.99 1.96 1.93 1.91 1.89 1.87 1.86 1.84 1.83 1.81 1.8 1.79 1.78 1.77 1.77 1.76 1.75",
}


def stock_yogo(n_endog: int, n_instruments: int, estimator: str = "2sls") -> pd.DataFrame:
    """Stock-Yogo critical values for the Cragg-Donald (or, by convention, Kleibergen-Paap)
    F statistic: 2SLS maximal relative bias 5/10/20/30% and maximal size 10/15/20/25%,
    or LIML maximal size. Defined for 1-3 (bias) or 1-2 (size) endogenous regressors and
    up to 30 excluded instruments; empty if not tabulated."""
    est = "LIML" if estimator in ("liml", "fuller") else "2SLS"
    rows = []
    for (name, k1), vals in _SY.items():
        if k1 != n_endog or not name.startswith(est) or not 1 <= n_instruments <= 30:
            continue
        v = vals.split()[n_instruments - 1]
        if v != ".":
            kind = "maximal IV relative bias" if "bias" in name else (
                "maximal LIML size" if est == "LIML" else "maximal IV size")
            rows.append({"Critical value for": f"{name.split()[-1]} {kind}",
                         "Critical value": float(v)})
    return pd.DataFrame(rows)


def _partial_iv(df, y, endog, instruments, exog, groups=None, absorb=None):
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
    cols = list(dict.fromkeys([y, *endog, *exog, *instruments]
                              + [c for c in (groups, absorb) if c]))
    d = complete_rows(df, cols).reset_index(drop=True)
    N = len(d)
    Yv = d[endog].astype(float).values
    Z2 = d[instruments].astype(float).values
    X1 = d[exog].astype(float).values if exog else np.empty((N, 0))
    dof = 0
    if absorb:
        codes = pd.factorize(d[absorb])[0]
        Yv, Z2 = _demean(Yv, [codes]), _demean(Z2, [codes])
        X1 = _demean(X1, [codes]) if exog else X1
        dof = int(codes.max() + 1)
    else:
        X1 = np.column_stack([np.ones(N), X1])
    if X1.shape[1]:
        P1 = np.linalg.lstsq(X1, np.column_stack([Yv, Z2]), rcond=None)[0]
        R = np.column_stack([Yv, Z2]) - X1 @ P1
        Yv, Z2 = R[:, :len(endog)], R[:, len(endog):]
    L = X1.shape[1] + len(instruments)
    _check_obs(N - dof, L + 1, "these instruments")
    if np.linalg.matrix_rank(Z2) < Z2.shape[1]:
        raise ValueError("The excluded instruments are collinear (with each other or with the "
                         "exogenous regressors). Drop one of them.")
    g = pd.factorize(d[groups])[0] if groups else None
    return d, Yv, Z2, N, L, dof, g


def _kp_rk(Yv, Z2, N, kind="wald", cov="robust", g=None):
    """Kleibergen-Paap (2006) rk statistic for H0: rank(Pi) = K1 - 1, computed as in
    Kleibergen-Schaffer's ranktest (SVD algorithm). kind 'lm' uses Y itself as the
    residual in the covariance (score form), 'wald' the first-stage residuals."""
    K1, K2 = Yv.shape[1], Z2.shape[1]
    Qzz, Qyy, Qzy = Z2.T @ Z2 / N, Yv.T @ Yv / N, Z2.T @ Yv / N
    Pi = np.linalg.solve(Qzz, Qzy)
    Lz, Ly = np.linalg.cholesky(Qzz), np.linalg.cholesky(Qyy)
    irQyy, irQzz = np.linalg.inv(Ly.T), np.linalg.inv(Lz.T)
    that = Lz.T @ Pi @ irQyy
    vhat = Yv if kind == "lm" else Yv - Z2 @ Pi
    if cov == "unadjusted":
        if kind == "lm":
            kpvar = np.eye(K1 * K2)
        else:
            Sv = vhat.T @ vhat / N
            kpvar = np.kron(irQyy.T @ Sv @ irQyy, np.eye(K2))
    else:
        sc = np.einsum("ia,ib->iab", vhat, Z2).reshape(N, K1 * K2)    # v_i kron z_i
        if g is not None:
            sc = np.vstack([np.bincount(g, weights=sc[:, m]) for m in range(sc.shape[1])]).T
        shat0 = sc.T @ sc / N
        T_ = np.kron(irQyy.T, irQzz.T)
        kpvar = T_ @ shat0 @ T_.T
    U, s, Vt = np.linalg.svd(that, full_matrices=True)
    V = Vt.T
    q = K1 - 1
    u12, u22 = U[:q, q:], U[q:, q:]
    v12, v22 = V[:q, q:], V[q:, q:]
    u22h, v22h = linalg.sqrtm(u22 @ u22.T).real, linalg.sqrtm(v22 @ v22.T).real
    aq = np.vstack([u12, u22]) @ np.linalg.inv(u22) @ u22h
    bq = v22h @ np.linalg.inv(v22.T) @ np.vstack([v12, v22]).T
    Kq = np.kron(bq, aq.T)
    lab = Kq @ that.reshape(-1, order="F")
    vlab = Kq @ kpvar @ Kq.T
    return float(N * lab @ np.linalg.pinv((vlab + vlab.T) / 2) @ lab), (K2 - q) * (K1 - q)


def weak_iv_tests(df: pd.DataFrame, y: str, endog: list[str], instruments: list[str],
                  exog: list[str] | None = None, cov: str = "robust", groups: str | None = None,
                  estimator: str = "2sls", absorb: str | None = None) -> pd.DataFrame:
    """Weak- and under-identification tests as reported by Stata's ivreg2:
    Cragg-Donald Wald F (iid), Kleibergen-Paap rk Wald F (robust or clustered), the
    underidentification LM test (Anderson canonical correlations if iid, Kleibergen-Paap
    rk LM otherwise), each with Stock-Yogo critical values. "Reject H0 at 5%?" for the F
    rows compares F with the Stock-Yogo 10% maximal-size critical value (2SLS or LIML),
    or with 10 (the Staiger-Stock rule of thumb) where none is tabulated; for the
    Kleibergen-Paap F this is the usual convention, not an exact test.
    `absorb` sweeps out entity fixed effects first (used by panel_iv).
    The Stock-Yogo table is in .attrs["stock_yogo"]."""
    if cov not in ("robust", "clustered", "unadjusted"):
        raise ValueError("Weak-instrument tests are available for robust, clustered or "
                         "classical (unadjusted) errors, not HAC.")
    if cov == "clustered" and not groups:
        raise ValueError("Clustered errors need a cluster (entity) column.")
    d, Yv, Z2, N, L, dof, g = _partial_iv(df, y, endog, instruments, exog,
                                          groups if cov == "clustered" else None, absorb)
    K1, L2 = Yv.shape[1], Z2.shape[1]
    Nm = N - dof
    P = Z2 @ np.linalg.solve(Z2.T @ Z2, Z2.T @ Yv)
    YPY, YMY, YY = Yv.T @ P, Yv.T @ (Yv - P), Yv.T @ Yv
    cd = float(np.min(np.real(np.linalg.eigvals(np.linalg.solve(YMY, YPY)))))
    cdf = cd * (Nm - L) / L2
    canon = float(np.min(np.real(np.linalg.eigvals(np.linalg.solve(YY, YPY)))))
    sy = stock_yogo(K1, L2, estimator)
    size_cv = sy.loc[sy["Critical value for"].str.startswith("10%")
                     & sy["Critical value for"].str.contains("size"), "Critical value"]
    cv10 = float(size_cv.iloc[0]) if len(size_cv) else 10.0
    cv_txt = (f"Stock-Yogo 10% maximal {'LIML' if estimator in ('liml', 'fuller') else 'IV'} "
              f"size cv = {cv10:.2f}" if len(size_cv) else "rule of thumb F > 10")
    rows = []

    def frow(name, f):
        return {"Test": name, "Statistic": f, "p-value": np.nan, "df": f"K1={K1}, L2={L2}",
                "Null hypothesis": f"instruments are weak ({cv_txt})",
                "Reject H0 at 5%?": "Yes" if f > cv10 else "No"}
    rows.append(frow("Cragg-Donald Wald F (weak identification, iid)", cdf))
    if cov != "unadjusted":
        rk_w, _ = _kp_rk(Yv, Z2, N, "wald", cov, g)
        kpf = rk_w / N * (Nm - L) / L2
        if g is not None:
            G = int(g.max() + 1)
            kpf *= (G - 1) / G * N / (N - 1)    # ivreg2 cluster scaling
        rows.append(frow("Kleibergen-Paap rk Wald F (weak identification, "
                         + ("cluster-robust)" if g is not None else "robust)"), kpf))
        lm, dfl = _kp_rk(Yv, Z2, N, "lm", cov, g)
        rows.append(_test_row("Kleibergen-Paap rk LM (underidentification)", lm,
                              stats.chi2.sf(lm, dfl), "the equation is underidentified "
                              "(instruments unrelated to the endogenous regressors)", dfl))
    else:
        lm, dfl = Nm * canon, L2 - K1 + 1
        rows.append(_test_row("Anderson canonical correlation LM (underidentification)", lm,
                              stats.chi2.sf(lm, dfl), "the equation is underidentified "
                              "(instruments unrelated to the endogenous regressors)", dfl))
    out = pd.DataFrame(rows)
    out.attrs["stock_yogo"] = sy
    return out


def fuller_liml(df: pd.DataFrame, y: str, endog: list[str], instruments: list[str],
                exog: list[str] | None = None, alpha: float = 1.0, cov: str = "robust",
                groups: str | None = None) -> IVOutput:
    """Fuller's (1977) modified LIML, kappa = kappa_LIML - alpha / (N - L): alpha = 1 is
    nearly unbiased, alpha = 4 minimises mean squared error. Better behaved than LIML
    (finite moments) with weak instruments. Same output as advanced.iv2sls."""
    from linearmodels.iv import IVLIML

    if alpha <= 0:
        raise ValueError("Fuller's alpha must be positive (1 or 4 are the usual choices).")
    out = iv2sls(df, y, endog, instruments, exog, cov, groups, "liml")
    m = out.result.model
    kw = {"cov_type": cov}
    if cov == "clustered":
        d = complete_rows(df, list(dict.fromkeys([y, *endog, *(exog or []), *instruments,
                                                  groups])))
        kw["clusters"] = pd.Series(pd.factorize(d[groups])[0], index=d.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = IVLIML(m.dependent.pandas, m.exog.pandas, m.endog.pandas, m.instruments.pandas,
                     fuller=alpha).fit(**kw)
    s = out.stats.copy()
    s.loc["R-squared", "Value"] = res.rsquared
    s.loc["Adjusted R-squared", "Value"] = res.rsquared_adj
    s.loc["Wald F statistic", "Value"] = res.f_statistic.stat
    s.loc["Prob (Wald)", "Value"] = res.f_statistic.pval
    s.loc["Kappa (LIML)", "Value"] = float(out.result.kappa)
    s.loc["Kappa (Fuller)", "Value"] = float(res.kappa)
    s.loc["Fuller alpha", "Value"] = alpha
    out.result = res
    out.table = coef_table(res.params, res.std_errors, res.tstats, res.pvalues, res.conf_int(), "z")
    out.stats = s
    out.estimator = "fuller"
    return out


def panel_iv(df: pd.DataFrame, entity: str, time: str, y: str, endog: list[str],
             instruments: list[str], exog: list[str] | None = None, cov: str = "clustered",
             time_effects: bool = False, estimator: str = "2sls") -> IVOutput:
    """Fixed-effects (within) IV, as Stata's `xtivreg y exog (endog = instruments), fe`.
    Variables are demeaned by entity (with the grand mean added back, so the constant is
    Stata's _cons); `time_effects` adds period dummies. Standard errors count the
    absorbed entity effects in the degrees of freedom; clustered errors are by entity.
    Returns advanced.IVOutput (first stage, endogeneity and overidentification tests
    from the demeaned data, plus weak-instrument tests in `tests`)."""
    from linearmodels.iv import IV2SLS, IVGMM, IVLIML

    exog = list(exog or [])
    if cov not in ("clustered", "robust", "unadjusted"):
        raise ValueError("cov must be 'clustered' (by entity), 'robust' or 'unadjusted'.")
    if estimator not in ("2sls", "liml", "gmm"):
        raise ValueError("estimator must be '2sls', 'liml' or 'gmm'.")
    if entity in [y, *endog, *exog, *instruments] or time in [y, *endog, *instruments]:
        raise ValueError("The entity and time columns cannot be model variables.")
    cols = list(dict.fromkeys([entity, time, y, *endog, *exog, *instruments]))
    d = complete_rows(df, cols).reset_index(drop=True)
    if d.duplicated([entity, time]).any():
        raise ValueError(f"Some {entity}-{time} pairs appear more than once; each unit "
                         "needs one row per period.")
    if time_effects:
        dums = pd.get_dummies(d[time], prefix="_t", drop_first=True, dtype=float)
        dums.columns = [str(c) for c in dums.columns]
        d = pd.concat([d, dums], axis=1)
        exog = exog + list(dums.columns)
    codes = pd.factorize(d[entity])[0]
    G = int(codes.max() + 1)
    if G < 2:
        raise ValueError("Panel IV needs more than one entity.")
    vars_ = list(dict.fromkeys([y, *endog, *exog, *instruments]))
    vals = d[vars_].astype(float).values
    within = _demean(vals, [codes]) + vals.mean(axis=0)
    dd = pd.DataFrame(within, columns=vars_)
    dd["__entity"] = codes
    nonconst = [c for c in vars_ if np.ptp(dd[c].values) > 1e-12 * max(1.0, np.abs(dd[c]).max())]
    dropped = [c for c in exog if c not in nonconst]
    exog = [c for c in exog if c in nonconst]
    for c in [y, *endog, *instruments]:
        if c not in nonconst:
            raise ValueError(f"'{c}' does not vary within {entity}, so the fixed effects "
                             "absorb it. Drop it or use a pooled IV.")
    groups = "__entity" if cov == "clustered" else None
    out = iv2sls(dd, y, endog, instruments, exog, cov, groups, estimator)
    # Refit with Stata's degrees of freedom: the G - 1 absorbed means (the constant is
    # already counted); clustered errors use G/(G-1) (N-1)/(N-K) since the effects are
    # nested in the clusters, as xtivreg.
    m = out.result.model
    kw = {"cov_type": cov, "debiased": True}
    if cov == "clustered":
        kw["clusters"] = pd.Series(codes, index=dd.index)
    else:
        kw["extra_df"] = G - 1
    gkw = {}
    if estimator == "gmm":
        gkw = {"weight_type": "clustered" if cov == "clustered" else "robust"}
        if cov == "clustered":
            gkw["clusters"] = kw["clusters"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = {"2sls": IV2SLS, "liml": IVLIML, "gmm": IVGMM}[estimator]
        res = est(m.dependent.pandas, m.exog.pandas, m.endog.pandas, m.instruments.pandas,
                  **gkw).fit(**kw)
        ols = IV2SLS(m.dependent.pandas, pd.concat([m.exog.pandas, m.endog.pandas], axis=1),
                     None, None).fit(**kw)
    keep = [c for c in res.params.index if not str(c).startswith("_t_")]
    table = coef_table(res.params, res.std_errors, res.tstats, res.pvalues, res.conf_int(), "z")
    ols_table = coef_table(ols.params, ols.std_errors, ols.tstats, ols.pvalues, ols.conf_int(), "z")
    N = int(res.nobs)
    ssr = float(res.resids @ res.resids)
    yw = dd[y].values
    r2w = 1 - ssr / float(((yw - yw.mean()) ** 2).sum())
    s = out.stats.copy()
    s.loc["R-squared", "Value"] = r2w if r2w >= 0 else np.nan   # Stata shows "." too
    s = s.rename(index={"R-squared": "R-squared (within)"})
    s = s.drop(index=[i for i in ("Adjusted R-squared",) if i in s.index])
    s.loc["Wald F statistic", "Value"] = res.f_statistic.stat
    s.loc["Prob (Wald)", "Value"] = res.f_statistic.pval
    s.loc["Entities", "Value"] = G
    s.loc["Time dummies", "Value"] = len([c for c in exog if c.startswith("_t_")])
    s.loc["sigma_e", "Value"] = np.sqrt(ssr / (N - G - len(res.params) + 1))
    tests = out.tests
    try:
        wk = weak_iv_tests(d, y, endog, instruments, [c for c in exog], cov,
                           entity if cov == "clustered" else None, estimator, absorb=entity)
        tests = pd.concat([tests, wk], ignore_index=True)
    except Exception:
        pass
    if dropped:
        s.loc["Dropped (no within variation)", "Value"] = ", ".join(dropped)
    return IVOutput(res, ols, table.loc[keep], ols_table.loc[[c for c in ols_table.index
                                                               if not str(c).startswith("_t_")]],
                    out.first_stage, tests, s, N, out.first_coefs, estimator)
