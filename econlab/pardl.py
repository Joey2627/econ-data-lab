"""Panel ARDL / error-correction models: PMG, MG and DFE (Pesaran, Shin & Smith 1999).

The model for unit i, in the error-correction form used by Stata's xtpmg
(Blackburne & Frank 2007), is

    D.y_it = phi_i * (y_i,t-1 - theta_i' x_it) + sum_j lambda_ij LjD.y_it
             + sum_j delta_ij' LjD.x_it + mu_i + e_it

with p - 1 lags of D.y and q terms in D.x (D.x_t ... L(q-1)D.x_t), which is an
ARDL(p, q, ..., q) in levels. phi_i is the error-correction coefficient (speed
of adjustment; negative when the unit returns to its long-run path).

* PMG (pooled mean group): theta common across units, everything else
  unit-specific; maximum likelihood on the concentrated likelihood. Standard
  errors of theta come from the inverse information matrix, the short-run
  summary is the cross-unit average with mean-group standard errors, exactly
  as xtpmg reports them.
* MG (mean group, Pesaran & Smith 1995): one OLS regression per unit, then
  averages with standard errors from the cross-unit dispersion.
* DFE (dynamic fixed effects): one pooled within regression (xtreg, fe) with
  standard errors clustered by unit (default) or classical; long run by the
  delta method.

Plain DataFrames in and out; no Streamlit.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from econlab.models import coef_table

ESTIMATORS = {
    "pmg": "Pooled mean group (PMG)",
    "mg": "Mean group (MG)",
    "dfe": "Dynamic fixed effects (DFE)",
}
DFE_COV = {"clustered": "Clustered by unit", "unadjusted": "Classical"}
ECT = "ECT"
HAUSMAN_NULL = ("The long-run coefficients are homogeneous across units "
                "({eff} is efficient and consistent)")


@dataclass
class PanelARDLOutput:
    long_run: pd.DataFrame      # common (PMG/DFE) or averaged (MG) long-run coefficients
    short_run: pd.DataFrame     # ECT (speed of adjustment), short-run terms and constant
    units: pd.DataFrame         # per-unit ECT, its s.e./p, half-life, obs (and long run for MG)
    tests: pd.DataFrame         # _test_row format
    stats: pd.DataFrame         # one column "Value"
    estimator: str              # "pmg" | "mg" | "dfe"
    nobs: int
    data: pd.DataFrame | None = field(default=None, repr=False)
    dropped: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["Unit", "Reason"]))
    notes: list = field(default_factory=list)
    lr_cov: pd.DataFrame | None = field(default=None, repr=False)   # covariance of long_run
    sigma: float = np.nan       # the e(sigma) xtpmg stores (used by the Stata-style Hausman)
    residuals: pd.Series | None = field(default=None, repr=False)


def _test_row(name, stat, p, null, df=None):
    return {"Test": name, "Statistic": float(stat), "p-value": float(p),
            "df": "" if df is None else str(df), "Null hypothesis": null,
            "Reject H0 at 5%?": "Yes" if p < 0.05 else "No"}


def half_life(phi: float) -> float:
    """Periods for half of a deviation from the long run to close: ln(0.5)/ln(1+phi).

    Defined only for -1 < phi < 0 (monotone convergence); NaN otherwise.
    """
    if phi is None or not np.isfinite(phi) or not (-1 < phi < 0):
        return np.nan
    return float(np.log(0.5) / np.log1p(phi))


# --- data preparation -------------------------------------------------------------------

def _dname(v: str, j: int) -> str:
    return f"D.{v}" if j == 0 else (f"LD.{v}" if j == 1 else f"L{j}D.{v}")


@dataclass
class _Panel:
    frame: pd.DataFrame          # estimation sample, sorted by unit and time
    unit: str
    time: str
    y: str
    xs: list
    p: int
    q: int
    sr: list                     # short-run regressor names (without the constant)
    groups: list                 # list of (unit id, row positions)
    dropped: pd.DataFrame
    notes: list

    @property
    def order(self) -> str:
        return f"ARDL({self.p}, {', '.join(str(self.q) for _ in self.xs)})"


def _prepare(df: pd.DataFrame, unit: str, time: str, y: str, xs: list[str],
             p: int = 1, q: int = 1) -> _Panel:
    xs = list(xs or [])
    if not xs:
        raise ValueError("Pick at least one long-run explanatory variable.")
    if y in xs:
        raise ValueError(f"{y} is the dependent variable; take it out of the regressors.")
    if len(set(xs)) != len(xs):
        raise ValueError("A regressor is listed twice.")
    cols = [unit, time, y, *xs]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError("Not in the data: " + ", ".join(missing) + ".")
    if unit == time:
        raise ValueError("The unit and time columns must be different.")
    try:
        p, q = int(p), int(q)
    except (TypeError, ValueError):
        raise ValueError("Lag orders must be whole numbers.") from None
    if p < 1:
        raise ValueError("The lag order of the dependent variable (p) must be at least 1.")
    if q < 0:
        raise ValueError("The lag order of the regressors (q) cannot be negative.")
    if p > 8 or q > 8:
        raise ValueError("Lag orders above 8 are not supported.")

    d = df[cols].copy()
    d = d[d[unit].notna() & d[time].notna()]
    for c in [y, *xs]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d = d.replace([np.inf, -np.inf], np.nan)
    if d.duplicated([unit, time]).any():
        raise ValueError(f"Some {unit}-{time} pairs appear more than once; each unit needs "
                         "one row per period.")
    d = d.sort_values([unit, time])

    # Integer-like time (years, period numbers): fill gaps with empty rows so lags
    # never jump over a missing period. Otherwise rows are taken as consecutive.
    tnum = pd.to_numeric(d[time], errors="coerce") if not pd.api.types.is_datetime64_any_dtype(d[time]) else None
    if tnum is not None and tnum.notna().all() and np.allclose(tnum, np.round(tnum)):
        d[time] = tnum.round().astype("int64")
        parts = []
        for u, g in d.groupby(unit, sort=True):
            full = pd.DataFrame({time: np.arange(g[time].min(), g[time].max() + 1)})
            g = full.merge(g, on=time, how="left")
            g[unit] = u
            parts.append(g)
        d = pd.concat(parts, ignore_index=True)

    g = d.groupby(unit, sort=False)
    out = pd.DataFrame({unit: d[unit], time: d[time]})
    out["_tpos"] = g.cumcount()
    out["_dy"] = g[y].diff()
    out["_ly"] = g[y].shift(1)
    for x in xs:
        out[x] = d[x]
    sr = []
    for j in range(1, p):
        n = _dname(y, j)
        out[n] = out.groupby(d[unit], sort=False)["_dy"].shift(j)
        sr.append(n)
    for x in xs:
        dx = g[x].diff()
        for j in range(q):
            n = _dname(x, j)
            out[n] = dx.groupby(d[unit], sort=False).shift(j)
            sr.append(n)
    est = out.dropna(subset=["_dy", "_ly", *xs, *sr]).reset_index(drop=True)
    if est.empty:
        raise ValueError("No usable rows: after taking differences and lags, every row has a "
                         "missing value. Check that each unit has consecutive periods.")

    k_unit = 1 + len(xs) + len(sr) + 1          # MG unit regression incl. constant
    need = k_unit + 2
    dropped, groups = [], []
    all_units = list(pd.unique(d[unit]))
    seen = set(pd.unique(est[unit]))
    for u in all_units:
        if u not in seen:
            dropped.append({"Unit": u, "Reason": "no complete rows after lags"})
    for u, idx in est.groupby(unit, sort=False).indices.items():
        n = len(idx)
        if n < need:
            dropped.append({"Unit": u, "Reason": f"only {n} usable periods; this lag order "
                                                  f"needs at least {need}"})
            continue
        Z = np.column_stack([est["_ly"].values[idx], est[xs].values[idx],
                             est[sr].values[idx], np.ones(n)])
        if np.linalg.matrix_rank(Z) < Z.shape[1]:
            dropped.append({"Unit": u, "Reason": "a regressor does not vary (or is collinear) "
                                                  "within this unit"})
            continue
        groups.append((u, idx))
    if len(groups) < 2:
        raise ValueError(f"Only {len(groups)} unit(s) have enough periods for {k_unit} "
                         f"parameters per unit (need at least {need} usable periods each). "
                         "Use fewer lags or variables, or more periods. Panel ARDL needs "
                         "at least 2 units.")
    keep = np.concatenate([i for _, i in groups])
    est = est.iloc[np.sort(keep)].reset_index(drop=True)
    groups = list(est.groupby(unit, sort=False).indices.items())
    notes = []
    dropped = pd.DataFrame(dropped, columns=["Unit", "Reason"])
    if len(dropped):
        notes.append(f"{len(dropped)} unit(s) dropped: " + "; ".join(
            f"{r.Unit} ({r.Reason})" for r in dropped.itertuples()))
    return _Panel(est, unit, time, y, list(xs), p, q, sr, groups, dropped, notes)


def _arrays(P: _Panel, idx):
    f = P.frame
    dy = f["_dy"].values[idx]
    ly = f["_ly"].values[idx]
    X = f[P.xs].values[idx]
    W = np.column_stack([f[P.sr].values[idx], np.ones(len(idx))])
    return dy, ly, X, W


def _ols(Z, yv):
    ZtZi = np.linalg.inv(Z.T @ Z)
    b = ZtZi @ (Z.T @ yv)
    e = yv - Z @ b
    return b, e, ZtZi


def _ll(rss, n):
    return -0.5 * n * (1 + np.log(2 * np.pi * rss / n))


def _summary_names(P: _Panel):
    return [ECT, *P.sr, "const"]


def _stats(P: _Panel, estimator: str, extra: dict) -> pd.DataFrame:
    sizes = np.array([len(i) for _, i in P.groups])
    s = {
        "Estimator": ESTIMATORS[estimator],
        "ARDL order": P.order,
        "Observations": int(sizes.sum()),
        "Units": len(P.groups),
        "Periods per unit (min)": int(sizes.min()),
        "Periods per unit (avg)": round(float(sizes.mean()), 2),
        "Periods per unit (max)": int(sizes.max()),
        "Units dropped": len(P.dropped),
    }
    s.update(extra)
    return pd.DataFrame({"Value": pd.Series(s, dtype=object)})


def _ztable(b, V, names) -> pd.DataFrame:
    b = np.asarray(b, float)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, b / se, np.nan)
    pv = 2 * stats.norm.sf(np.abs(z))
    c = stats.norm.ppf(0.975)
    ci = pd.DataFrame({"lo": b - c * se, "hi": b + c * se}, index=names)
    return coef_table(pd.Series(b, index=names), pd.Series(se, index=names),
                      pd.Series(z, index=names), pd.Series(pv, index=names), ci, "z")


def _ecm_transform(b, V, kx):
    """(phi, beta_x, rest) -> (theta = -beta_x/phi, phi, rest) with the delta-method covariance (nlcom)."""
    phi = b[0]
    k = len(b)
    g = np.concatenate([-b[1:1 + kx] / phi, [phi], b[1 + kx:]])
    J = np.zeros((k, k))
    J[:kx, 0] = b[1:1 + kx] / phi ** 2
    J[:kx, 1:1 + kx] = -np.eye(kx) / phi
    J[kx, 0] = 1.0
    J[kx + 1:, 1 + kx:] = np.eye(k - 1 - kx)
    return g, J @ V @ J.T


def _mg_average(B: np.ndarray):
    n = B.shape[0]
    m = B.mean(axis=0)
    dev = B - m
    return m, dev.T @ dev / (n * (n - 1))


def cd_test(resid: pd.Series, unit: pd.Series, time: pd.Series) -> dict:
    """Pesaran (2004) CD test on residuals, as xtpmg 2.1 computes it."""
    E = pd.DataFrame({"u": unit.values, "t": time.values, "e": resid.values}).pivot(
        index="t", columns="u", values="e")
    A = E.values
    N = A.shape[1]
    S = SR = 0.0
    npairs = 0
    for i in range(N - 1):
        for j in range(i + 1, N):
            ok = ~np.isnan(A[:, i]) & ~np.isnan(A[:, j])
            T = int(ok.sum())
            if T <= 2:
                continue
            a = A[ok, i] - A[ok, i].mean()
            b = A[ok, j] - A[ok, j].mean()
            den = np.sqrt((a @ a) * (b @ b))
            if den > 0:
                rho = (a @ b) / den
                S += np.sqrt(T) * rho
                SR += abs(rho)
                npairs += 1
    if N < 2 or npairs == 0:
        return {"CD": np.nan, "p": np.nan, "mean_abs_rho": np.nan}
    cd = np.sqrt(2 / (N * (N - 1))) * S
    return {"CD": float(cd), "p": float(2 * stats.norm.sf(abs(cd))), "mean_abs_rho": SR / npairs}


def _common_tests(P: _Panel, resid: pd.Series, short_run: pd.DataFrame) -> list:
    rows = []
    r = short_run.loc[ECT]
    rows.append(_test_row("Error correction (ECT = 0)", r["z"], r["p-value"],
                          "No error correction: the variables do not return to a long-run "
                          "relationship (speed of adjustment is zero)"))
    cd = cd_test(resid, P.frame[P.unit], P.frame[P.time])
    if np.isfinite(cd["CD"]):
        rows.append(_test_row("Pesaran CD (cross-sectional dependence of residuals)", cd["CD"],
                              cd["p"], "Residuals are independent across units"))
    return rows


# --- estimators -------------------------------------------------------------------------

def _fit_mg(P: _Panel) -> PanelARDLOutput:
    kx, names_lr = len(P.xs), list(P.xs)
    rows, B, resid = [], [], pd.Series(np.nan, index=P.frame.index)
    ll = 0.0
    for u, idx in P.groups:
        dy, ly, X, W = _arrays(P, idx)
        Z = np.column_stack([ly, X, W])
        b, e, ZtZi = _ols(Z, dy)
        n, k = Z.shape
        rss = float(e @ e)
        V = rss / (n - k) * ZtZi
        ll += _ll(rss, n)
        resid.iloc[idx] = e
        phi = b[0]
        # nlcom: (-b_x/phi, phi, short run..., const)
        g, Vg = _ecm_transform(b, V, kx)
        se = np.sqrt(np.diag(Vg))
        tphi = phi / se[kx]
        row = {"Unit": u, "Obs": n, ECT: phi, "Std. error": se[kx],
               "p-value": float(2 * stats.t.sf(abs(tphi), n - k)), "Half-life": half_life(phi)}
        for j, x in enumerate(P.xs):
            row[f"LR {x}"] = g[j]
            row[f"LR {x} s.e."] = se[j]
        rows.append(row)
        B.append(g)
    B = np.array(B)
    m, V = _mg_average(B)
    long_run = _ztable(m[:kx], V[:kx, :kx], names_lr)
    sr_names = _summary_names(P)
    short_run = _ztable(m[kx:], V[kx:, kx:], sr_names)
    units = pd.DataFrame(rows).set_index("Unit")
    sig = float(np.nanmean(resid.values ** 2))
    tests = pd.DataFrame(_common_tests(P, resid, short_run))
    st = _stats(P, "mg", {"Log likelihood (sum over units)": float(ll),
                          "Residual variance (mean squared residual)": sig,
                          "Units with a negative ECT": int((units[ECT] < 0).sum()),
                          "Average half-life (periods)": float(half_life(m[kx]))})
    notes = list(P.notes)
    out = PanelARDLOutput(long_run, short_run, units, tests, st, "mg", int(len(P.frame)),
                          P.frame, P.dropped, notes,
                          pd.DataFrame(V[:kx, :kx], index=names_lr, columns=names_lr), sig, resid)
    return out


def _pmg_theta(P: _Panel, xtpmg_sample: bool = False, maxiter: int = 500, tol: float = 1e-10):
    """ML estimate of the common long-run vector on the concentrated likelihood.

    xtpmg_sample=True reproduces a quirk of Stata's xtpmg: its likelihood
    evaluator rebuilds the differences and lags from the estimation sample
    alone, so each unit loses its first max(1, p, q) periods (and any period
    right after a gap) when theta is estimated; everything else is then
    computed on the full sample.
    """
    span = max(1, P.p, P.q)
    pre = []
    for _, idx in P.groups:
        if xtpmg_sample:
            tp = P.frame["_tpos"].values[idx]
            ok = np.zeros(len(idx), bool)
            ok[span:] = (tp[span:] - tp[:-span]) == span
            idx = idx[ok]
        dy, ly, X, W = _arrays(P, idx)
        Q, _ = np.linalg.qr(W)
        a = dy - Q @ (Q.T @ dy)
        bl = ly - Q @ (Q.T @ ly)
        C = X - Q @ (Q.T @ X)
        pre.append((a, bl, C, len(idx)))

    def negll(th):
        f, gr = 0.0, np.zeros_like(th)
        for a, bl, C, n in pre:
            e = bl - C @ th
            ee, ae = e @ e, a @ e
            rss = a @ a - ae * ae / ee
            if rss <= 0 or ee <= 0:
                return np.inf, gr
            f += 0.5 * n * np.log(rss / n)
            drss = 2 * ae / ee * (C.T @ a) - 2 * ae * ae / ee ** 2 * (C.T @ e)
            gr += 0.5 * n * drss / rss
        return f, gr

    # Start, as xtpmg does, from a pooled regression of y(t-1) on x without a constant.
    f = P.frame
    th0 = np.linalg.lstsq(f[P.xs].values, f["_ly"].values, rcond=None)[0]
    best = None
    for start in (th0, np.zeros(len(P.xs))):
        res = optimize.minimize(negll, start, jac=True, method="BFGS",
                                options={"gtol": tol, "maxiter": maxiter})
        if best is None or (np.isfinite(res.fun) and res.fun < best.fun - 1e-9):
            best = res
        if res.success and np.isfinite(res.fun):
            break
    # Polish with Newton steps on a numerical Hessian of the analytic gradient.
    th = best.x
    for _ in range(20):
        _, g = negll(th)
        h = 1e-6 * np.maximum(1, np.abs(th))
        H = np.column_stack([(negll(th + h[i] * np.eye(len(th))[i])[1]
                              - negll(th - h[i] * np.eye(len(th))[i])[1]) / (2 * h[i])
                             for i in range(len(th))])
        try:
            step = np.linalg.solve((H + H.T) / 2, g)
        except np.linalg.LinAlgError:
            break
        new = th - step
        if negll(new)[0] > negll(th)[0] + 1e-12:
            break
        th = new
        if np.max(np.abs(step)) < 1e-12:
            break
    converged = np.max(np.abs(negll(th)[1])) < 1e-5
    return th, converged


def _fit_pmg(P: _Panel, xtpmg_sample: bool = False) -> PanelARDLOutput:
    kx = len(P.xs)
    theta, converged = _pmg_theta(P, xtpmg_sample)
    info = np.zeros((kx, kx))
    per = []
    resid = pd.Series(np.nan, index=P.frame.index)
    ll = 0.0
    for u, idx in P.groups:
        dy, ly, X, W = _arrays(P, idx)
        ec = ly - X @ theta
        Z = np.column_stack([ec, W])
        b, e, ZtZi = _ols(Z, dy)
        n = len(idx)
        rss = float(e @ e)
        sig = rss / n                                   # ML variance, as xtpmg
        ll += _ll(rss, n)
        resid.iloc[idx] = e
        phi = b[0]
        MX = X - Z @ (ZtZi @ (Z.T @ X))
        info += phi ** 2 / sig * (X.T @ MX)
        R = -(phi / sig) * (X.T @ Z)                    # kx x kz cross block
        per.append((u, n, b, sig, ZtZi, R))
    thV = np.linalg.inv(info)
    rows, B = [], []
    for u, n, b, sig, ZtZi, R in per:
        Ainv = sig * ZtZi
        Vi = Ainv + Ainv @ R.T @ thV @ R @ Ainv         # unit block of the inverse information
        se = np.sqrt(np.diag(Vi))
        z = b[0] / se[0]
        rows.append({"Unit": u, "Obs": n, ECT: b[0], "Std. error": se[0],
                     "p-value": float(2 * stats.norm.sf(abs(z))), "Half-life": half_life(b[0]),
                     "Residual variance": sig})
        B.append(b)
    B = np.array(B)
    m, V = _mg_average(B)
    long_run = _ztable(theta, thV, list(P.xs))
    short_run = _ztable(m, V, _summary_names(P))
    units = pd.DataFrame(rows).set_index("Unit")
    sigma = float(np.nanmean(resid.values ** 2))
    tests = pd.DataFrame(_common_tests(P, resid, short_run))
    st = _stats(P, "pmg", {"Log likelihood": float(ll),
                           "Residual variance (mean squared residual)": sigma,
                           "Units with a negative ECT": int((units[ECT] < 0).sum()),
                           "Average half-life (periods)": float(half_life(m[0])),
                           "Converged": "Yes" if converged else "No"})
    notes = list(P.notes)
    if not converged:
        notes.append("The PMG likelihood did not converge cleanly; treat the long-run "
                     "estimates with caution (try fewer lags or rescaled variables).")
    return PanelARDLOutput(long_run, short_run, units, tests, st, "pmg", int(len(P.frame)),
                           P.frame, P.dropped, notes,
                           pd.DataFrame(thV, index=list(P.xs), columns=list(P.xs)), sigma, resid)


def _fit_dfe(P: _Panel, cov: str = "clustered") -> PanelARDLOutput:
    if cov not in DFE_COV:
        raise ValueError("cov must be 'clustered' or 'unadjusted'.")
    f = P.frame
    kx = len(P.xs)
    regs = ["_ly", *P.xs, *P.sr]
    Y = f["_dy"].values
    R = f[regs].values
    codes = pd.factorize(f[P.unit])[0]
    G = len(P.groups)
    N, k = R.shape

    def within(a):
        a = np.asarray(a, float)
        means = pd.DataFrame(a).groupby(codes).transform("mean").values
        return a - means.reshape(a.shape) + a.mean(axis=0)

    Yw = within(Y.reshape(-1, 1)).ravel()
    Rw = within(R)
    Z = np.column_stack([Rw, np.ones(N)])
    b, e, ZtZi = _ols(Z, Yw)
    df_r = N - G - k
    s2 = float(e @ e) / df_r
    if cov == "clustered":
        meat = np.zeros((k + 1, k + 1))
        for _, idx in P.groups:
            s = Z[idx].T @ e[idx]
            meat += np.outer(s, s)
        V = ZtZi @ meat @ ZtZi * (G / (G - 1)) * ((N - 1) / (N - k - 1))
    else:
        V = s2 * ZtZi
    phi = b[0]
    g, Vg = _ecm_transform(b, V, kx)
    long_run = _ztable(g[:kx], Vg[:kx, :kx], list(P.xs))
    short_run = _ztable(g[kx:], Vg[kx:, kx:], _summary_names(P))

    # Unit effects and xtreg's e(sigma) = sqrt(sigma_u^2 + sigma_e^2)
    resid = pd.Series(e, index=f.index)
    fitted = R @ b[:k]
    u_i = pd.Series(Y - fitted).groupby(codes).mean().values - b[k]
    sigma_u = float(np.std(u_i, ddof=1))
    sigma_e = float(np.sqrt(s2))
    rows = []
    for (u, idx), fe in zip(P.groups, u_i):
        rows.append({"Unit": u, "Obs": len(idx), "Fixed effect": fe})
    units = pd.DataFrame(rows).set_index("Unit")
    tests = pd.DataFrame(_common_tests(P, resid, short_run))
    ybar = Yw.mean()
    r2w = 1 - (e @ e) / np.sum((Yw - ybar) ** 2)
    st = _stats(P, "dfe", {"Standard errors": DFE_COV[cov],
                           "R-squared (within)": float(r2w),
                           "sigma_u": sigma_u, "sigma_e": sigma_e,
                           "Half-life at the pooled ECT (periods)": half_life(phi)})
    out = PanelARDLOutput(long_run, short_run, units, tests, st, "dfe", int(N), f, P.dropped,
                          list(P.notes),
                          pd.DataFrame(Vg[:kx, :kx], index=list(P.xs), columns=list(P.xs)),
                          float(np.sqrt(sigma_u ** 2 + sigma_e ** 2)), resid)
    return out


def panel_ardl(df: pd.DataFrame, unit: str, time: str, y: str, xs: list[str],
               p: int = 1, q: int = 1, estimator: str = "pmg",
               cov: str = "clustered", xtpmg_sample: bool = False) -> PanelARDLOutput:
    """Fit a panel ARDL(p, q, ..., q) in error-correction form by PMG, MG or DFE.

    `y` and `xs` are levels (e.g. logs); differences and lags are built per unit.
    `cov` applies to DFE only ("clustered" by unit, or "unadjusted").
    `xtpmg_sample=True` reproduces Stata xtpmg's PMG numbers exactly: its ML
    step drops each unit's first period (a quirk); the default maximises the
    likelihood on the full estimation sample, as Pesaran, Shin & Smith define it.
    """
    estimator = str(estimator).lower()
    if estimator not in ESTIMATORS:
        raise ValueError("estimator must be 'pmg', 'mg' or 'dfe'.")
    P = _prepare(df, unit, time, y, xs, p, q)
    return _fit(P, estimator, cov, xtpmg_sample)


def _fit(P: _Panel, estimator: str, cov: str, xtpmg_sample: bool = False) -> PanelARDLOutput:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if estimator == "pmg":
            return _fit_pmg(P, xtpmg_sample)
        if estimator == "mg":
            return _fit_mg(P)
        return _fit_dfe(P, cov)


def hausman_ardl(consistent: PanelARDLOutput, efficient: PanelARDLOutput,
                 scale: str = "stata") -> dict:
    """Hausman test on the long-run coefficients (consistent = MG).

    scale="stata" reproduces `hausman mg pmg, sigmamore` after xtpmg: the MG
    covariance is multiplied by (sigma_eff / sigma_mg)^2 using the e(sigma) xtpmg
    stores (a residual variance for MG and PMG, but sqrt(sigma_u^2+sigma_e^2) for
    DFE, which makes the MG-vs-DFE test almost powerless). scale="none" uses the
    plain difference V_mg - V_eff.
    """
    if scale not in ("stata", "none"):
        raise ValueError("scale must be 'stata' or 'none'.")
    names = [n for n in consistent.long_run.index if n in efficient.long_run.index]
    bc = consistent.long_run.loc[names, "Coefficient"].values
    be = efficient.long_run.loc[names, "Coefficient"].values
    Vc = consistent.lr_cov.loc[names, names].values
    Ve = efficient.lr_cov.loc[names, names].values
    factor = 1.0
    if scale == "stata":
        factor = (efficient.sigma / consistent.sigma) ** 2
        Vc = factor * Vc
    D = Vc - Ve
    D = (D + D.T) / 2
    w, U = np.linalg.eigh(D)
    tolr = max(D.shape) * np.finfo(float).eps * max(np.abs(w).max(), 1e-300)
    keep = np.abs(w) > tolr
    Dinv = (U[:, keep] / w[keep]) @ U[:, keep].T
    d = bc - be
    chi2 = float(d @ Dinv @ d)
    rank = int(keep.sum())
    pval = float(stats.chi2.sf(chi2, rank)) if chi2 >= 0 and rank > 0 else np.nan
    note = ""
    if (w <= tolr).any():
        note = "The variance difference is not positive definite; treat the result with caution."
    if scale == "stata" and (factor > 100 or factor < 0.01):
        note = (note + " " if note else "") + (
            f"The Stata-style rescaling multiplies the MG covariance by {factor:.3g} because "
            "xtpmg stores different kinds of sigma for the two estimators, so this test has "
            "almost no power; see scale='none'.")
    comp = pd.DataFrame({"MG (consistent)": bc, ESTIMATORS[efficient.estimator]: be,
                         "Difference": d, "S.E. of difference": np.sqrt(np.clip(np.diag(D), 0, None))},
                        index=names)
    return {"statistic": chi2, "df": rank, "p-value": pval, "note": note, "comparison": comp,
            "scale factor": factor}


def compare(df: pd.DataFrame, unit: str, time: str, y: str, xs: list[str],
            p: int = 1, q: int = 1, cov: str = "clustered",
            hausman_scale: str = "stata", xtpmg_sample: bool = False) -> tuple[dict, pd.DataFrame]:
    """Fit PMG, MG and DFE on the same sample and run the two Hausman tests.

    Returns ({"pmg": ..., "mg": ..., "dfe": ...}, tests) where tests has the
    _test_row columns plus "Note".
    """
    P = _prepare(df, unit, time, y, xs, p, q)
    fits = {e: _fit(P, e, cov, xtpmg_sample) for e in ("pmg", "mg", "dfe")}
    rows = []
    for eff, label in (("pmg", "PMG"), ("dfe", "DFE")):
        h = hausman_ardl(fits["mg"], fits[eff], hausman_scale)
        r = _test_row(f"Hausman: MG vs {label} (long run)", h["statistic"], h["p-value"],
                      HAUSMAN_NULL.format(eff=label), h["df"])
        if not np.isfinite(h["p-value"]):
            r["Reject H0 at 5%?"] = "n/a"
        r["Note"] = h["note"]
        rows.append(r)
    return fits, pd.DataFrame(rows)
