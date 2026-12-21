"""Dynamic panel GMM: Arellano-Bond difference GMM and Blundell-Bond system GMM.

A numpy/scipy implementation that follows Stata's ``xtabond2`` (Roodman 2009) conventions:

* Difference GMM: the model in first differences, instrumented with GMM-style lags of the
  levels (y lagged 2 and deeper by default). Missing instruments are set to zero, as in
  xtabond2, so unbalanced panels and gaps work.
* System GMM adds the equation in levels, instrumented with lagged differences (the
  shortest lag only, e.g. dy(t-1) for y), plus a constant.
* One-step (robust, cluster-by-entity standard errors) or two-step with the Windmeijer
  (2005) finite-sample correction.
* Arellano-Bond AR(1)/AR(2) tests, Sargan and Hansen overidentification tests, and
  difference-in-Hansen tests for each instrument group (in system GMM the "GMM instruments
  for levels" row tests the extra Blundell-Bond moment conditions).

Checked against xtabond2 3.7.2 on the Arellano-Bond employment data (``webuse abdata``):
coefficients, standard errors and all test statistics agree to 6+ significant digits for
the specifications in ``tests/test_dpanel.py``.

Like models.py: plain DataFrames in, plain results out, no Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats

from econlab.advanced import _test_row
from econlab.models import coef_table

METHODS = {
    "system": "System GMM (Blundell-Bond)",
    "difference": "Difference GMM (Arellano-Bond)",
}
STEPS = {
    "two": "Two-step (Windmeijer-corrected standard errors)",
    "one": "One-step",
}


@dataclass
class DPanelOutput:
    table: pd.DataFrame        # coefficient table (models.coef_table, z statistics)
    tests: pd.DataFrame        # AR(1), AR(2), Sargan, Hansen, difference-in-Hansen, Wald
    stats: pd.DataFrame        # one column "Value"
    nobs: int
    n_groups: int
    n_instruments: int
    method: str
    steps: str
    data: pd.DataFrame | None = None       # estimation sample (entity, time, y, xs)
    vcov: pd.DataFrame | None = None       # covariance matrix of the coefficients
    instruments: pd.DataFrame | None = None  # instrument groups: name, equation, lags, count
    warnings: list[str] = field(default_factory=list)


# --- helpers --------------------------------------------------------------------------

def _lag(a: np.ndarray, l: int) -> np.ndarray:
    """Shift an (entities x periods) array l periods forward: out[:, t] = a[:, t-l]."""
    out = np.full_like(a, np.nan)
    if l == 0:
        return a.copy()
    if l < a.shape[1]:
        out[:, l:] = a[:, :-l]
    return out


def _independent_cols(Z: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Indices (in original order) of a maximal set of linearly independent columns."""
    if Z.shape[1] == 0:
        return np.arange(0)
    norms = np.sqrt((Z ** 2).sum(axis=0))
    nz = np.where(norms > tol)[0]
    if nz.size == 0:
        return nz
    Zs = Z[:, nz] / norms[nz]
    _, R, piv = linalg.qr(Zs, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    rank = int((d > tol * max(1.0, d[0]) * max(Zs.shape)).sum()) if d.size else 0
    return np.sort(nz[piv[:rank]])


def _greedy_independent(X: np.ndarray, tol: float = 1e-9) -> list[int]:
    """Columns kept left to right, skipping any that is a combination of earlier ones."""
    keep: list[int] = []
    for j in range(X.shape[1]):
        cand = keep + [j]
        sub = X[:, cand]
        if np.linalg.matrix_rank(sub, tol=tol * max(1.0, np.abs(sub).max()) * max(sub.shape)) \
                == len(cand):
            keep = cand
    return keep


class _Pieces:
    """Stacked data for one estimation: X, y, Z and per-group aggregation operators."""

    def __init__(self, X, yv, Z, G, A):
        self.X, self.y, self.Z = X, yv, Z
        self.G = G            # sparse (groups x rows) membership
        self.A = A            # sparse (rows x error slots): H = A A'
        self.AZ = (A.T @ Z)   # slots x L
        self.ZHZ = self.AZ.T @ self.AZ
        self.ZX = Z.T @ X
        self.Zy = Z.T @ yv

    def group_moments(self, e):
        """(groups x L) matrix of Z_i' e_i."""
        return np.asarray(self.G @ (self.Z * e[:, None]))

    def fit(self, W):
        ZX, Zy = self.ZX, self.Zy
        M = ZX.T @ W @ ZX
        Minv = np.linalg.pinv(M)
        b = Minv @ (ZX.T @ W @ Zy)
        return b, Minv


def _gmm(p: _Pieces, two_step: bool, robust: bool):
    """Returns dict with b, V, residuals, weight matrices and bits for the tests."""
    W1 = np.linalg.pinv(p.ZHZ)
    b1, M1inv = p.fit(W1)
    e1 = p.y - p.X @ b1
    Ze1 = p.group_moments(e1)
    S1 = Ze1.T @ Ze1
    W2 = np.linalg.pinv(S1)
    b2, M2inv = p.fit(W2)
    e2 = p.y - p.X @ b2
    # robust one-step variance (cluster by group)
    P1 = M1inv @ p.ZX.T @ W1
    V1r = P1 @ S1 @ P1.T
    out = {"b1": b1, "e1": e1, "W1": W1, "M1inv": M1inv, "V1r": V1r, "S1": S1,
           "b2": b2, "e2": e2, "W2": W2, "M2inv": M2inv}
    if not two_step:
        out["b"], out["e"], out["A"], out["Minv"] = b1, e1, W1, M1inv
        if robust:
            out["V"] = V1r
        else:
            out["V"] = None  # filled by caller (needs sigma^2)
    else:
        out["b"], out["e"], out["A"], out["Minv"] = b2, e2, W2, M2inv
        if robust:
            # Windmeijer (2005): D[:, k] = M2^-1 X'Z W2 [sum_i Z_i'(x_ik e1_i' + e1_i x_ik')Z_i]
            #                       W2 Z'e2
            q = W2 @ (p.Z.T @ e2)
            P2 = M2inv @ p.ZX.T @ W2
            Zeq = Ze1 @ q                      # groups
            D = np.zeros((p.X.shape[1], p.X.shape[1]))
            for k in range(p.X.shape[1]):
                Zxk = p.group_moments(p.X[:, k])   # groups x L
                term_q = Zxk.T @ Zeq + Ze1.T @ (Zxk @ q)
                D[:, k] = P2 @ term_q
            out["V"] = M2inv + D @ M2inv + M2inv @ D.T + D @ V1r @ D.T
        else:
            out["V"] = M2inv
    return out


def _hansen(p: _Pieces, res) -> float:
    Ze = p.Z.T @ res["e2"]
    return float(Ze @ res["W2"] @ Ze)


# --- main -----------------------------------------------------------------------------

def dynamic_gmm(df: pd.DataFrame, entity: str, time: str, y: str,
                xs: list[str] | tuple = (), lags: int = 1, method: str = "system",
                steps: str = "two", gmm_lags: tuple[int, int | None] = (2, None),
                collapse: bool = True, endogenous: list[str] | tuple = (),
                predetermined: list[str] | tuple = (), x_max_lag: int | None = None,
                iv_vars: list[str] | None = None, time_effects: bool = True,
                robust: bool = True) -> DPanelOutput:
    """Arellano-Bond (difference) or Blundell-Bond (system) dynamic panel GMM.

    Model: y_it = a_1 y_i,t-1 + ... + a_p y_i,t-p + x_it'b + [year effects] + u_i + e_it.

    Parameters
    ----------
    df, entity, time : long panel; ``time`` must be integer-valued (e.g. years). Gaps and
        unbalanced panels are fine; a lag that falls in a gap is simply missing.
    y : dependent variable. ``lags`` lags of it are added as regressors (``L1.y`` ...).
    xs : other regressors, entered contemporaneously. By default they are treated as
        strictly exogenous and used as standard ("IV-style") instruments in both equations.
    method : "system" (Blundell-Bond, adds the levels equation and a constant) or
        "difference" (Arellano-Bond).
    steps : "two" (two-step, Windmeijer-corrected SEs when robust) or "one".
    gmm_lags : (first, last) lag of y used as GMM-style instruments for the differenced
        equation; last=None means all available. (2, None) is the xtabond2 ``gmm(L.y)``
        default. In system GMM the levels equation uses dy lagged first-1.
    collapse : collapse GMM instruments (one column per lag rather than per lag and period;
        Roodman 2009). Strongly recommended unless T is very small.
    endogenous : regressors in ``xs`` treated as endogenous: GMM-style instruments from
        lag 2 up to ``x_max_lag``. Levels equation uses dx(t-1).
    predetermined : regressors in ``xs`` treated as predetermined: GMM-style instruments
        from lag 1 up to ``x_max_lag``. Levels equation uses dx(t).
    x_max_lag : deepest lag for the GMM instruments of endogenous/predetermined
        regressors (None = all available).
    iv_vars : standard instruments (differenced in the differenced equation, in levels in
        the levels equation). Default: the ``xs`` that are not endogenous or predetermined.
        May include outside instruments not in ``xs``.
    time_effects : add period dummies (regressors) and use them as instruments (differenced
        dummies in difference GMM; dummies in the levels equation only in system GMM, as
        Roodman recommends). Reported as ``year_<period>``. In system GMM the first levels
        period is the base (absorbed by the constant); in difference GMM every period with
        a differenced observation gets a dummy (their differences are not collinear).
    robust : robust (cluster-by-entity) one-step SEs / Windmeijer-corrected two-step SEs.

    The coefficient table has rows ``L1.<y>`` ... , the regressors, ``year_<t>`` (if
    ``time_effects``) and ``const`` (system GMM only).
    """
    xs = list(dict.fromkeys(xs))
    endogenous, predetermined = list(endogenous), list(predetermined)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}: use 'system' or 'difference'.")
    if steps not in STEPS:
        raise ValueError(f"Unknown steps {steps!r}: use 'one' or 'two'.")
    if lags < 1:
        raise ValueError("A dynamic panel model needs at least one lag of the dependent "
                         "variable (lags >= 1).")
    if y in xs:
        raise ValueError(f"{y} is the dependent variable; its lags are added automatically, "
                         "so leave it out of the regressors.")
    for v in endogenous + predetermined:
        if v not in xs:
            raise ValueError(f"{v} is listed as endogenous/predetermined but is not one of "
                             "the regressors.")
    if set(endogenous) & set(predetermined):
        raise ValueError("A regressor cannot be both endogenous and predetermined.")
    a_y, b_y = int(gmm_lags[0]), gmm_lags[1]
    if a_y < 1 or (b_y is not None and b_y < a_y):
        raise ValueError("gmm_lags must be (first, last) with 1 <= first <= last, e.g. (2, 4) "
                         "or (2, None) for all available lags.")
    if a_y < 2:
        # lag 1 of y is correlated with the differenced error, so it is not a valid instrument
        raise ValueError("The first GMM lag of the dependent variable must be 2 or deeper: "
                         "y(t-1) is correlated with the differenced error.")
    if x_max_lag is not None and x_max_lag < (2 if endogenous else 1):
        raise ValueError("x_max_lag is shallower than the first usable lag (2 for endogenous, "
                         "1 for predetermined regressors).")
    if iv_vars is None:
        iv_vars = [x for x in xs if x not in endogenous and x not in predetermined]
    iv_vars = list(dict.fromkeys(iv_vars))
    cols = [entity, time, y, *xs, *[v for v in iv_vars if v not in xs]]
    missing = [c for c in dict.fromkeys(cols) if c not in df.columns]
    if missing:
        raise ValueError("Column(s) not in the data: " + ", ".join(missing) + ".")
    if entity == time:
        raise ValueError("The entity and time columns must be different.")

    d = df[list(dict.fromkeys(cols))].copy()
    d = d[d[entity].notna() & d[time].notna()]
    if d.empty:
        raise ValueError("No rows with both an entity and a time value.")
    tnum = pd.to_numeric(d[time], errors="coerce")
    if tnum.isna().any() or not np.allclose(tnum, np.round(tnum)):
        raise ValueError(f"The time column {time!r} must hold whole numbers (e.g. years) so "
                         "that lags are well defined.")
    d[time] = np.round(tnum).astype(int)
    if d.duplicated([entity, time]).any():
        raise ValueError(f"Some {entity} appear more than once in the same {time}; each "
                         "entity-period must be a single row.")
    for c in [y, *xs, *iv_vars]:
        d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    ents = pd.Index(sorted(d[entity].unique(), key=lambda v: (str(type(v)), v)))
    t0, t1 = int(d[time].min()), int(d[time].max())
    T = t1 - t0 + 1
    if T < lags + 2:
        raise ValueError(f"Too few periods: dynamic panel GMM with {lags} lag(s) needs at least "
                         f"{lags + 2} periods (the data span {T}).")
    if T > 1000:
        raise ValueError(f"The time column {time!r} spans {T} periods; use a whole-number period "
                         "index such as the year, not a date code.")
    ei = ents.get_indexer(d[entity])
    ti = d[time].to_numpy() - t0
    N = len(ents)

    def grid(col):
        g = np.full((N, T), np.nan)
        g[ei, ti] = d[col].to_numpy(dtype=float)
        return g

    allvars = list(dict.fromkeys([y, *xs, *iv_vars]))
    G = {v: grid(v) for v in allvars}
    Y = G[y]
    system = method == "system"

    # --- estimation rows ----------------------------------------------------------------
    lvl_ok = np.isfinite(Y)
    for l in range(1, lags + 1):
        lvl_ok &= np.isfinite(_lag(Y, l))
    for x in xs:
        lvl_ok &= np.isfinite(G[x])
    # a differenced row at t needs the levels row at t and at t-1
    dif_ok = np.zeros_like(lvl_ok)
    dif_ok[:, 1:] = lvl_ok[:, 1:] & lvl_ok[:, :-1]
    if not system:
        lvl_ok[:] = False

    if dif_ok.sum() == 0:
        raise ValueError("No usable observations in first differences: each entity needs at "
                         f"least {lags + 2} consecutive periods with {y} and all regressors "
                         "present.")

    di_e, di_t = np.nonzero(dif_ok)
    li_e, li_t = np.nonzero(lvl_ok)
    # stacked rows: per entity, its differenced rows then its level rows
    row_e = np.concatenate([di_e, li_e])
    row_t = np.concatenate([di_t, li_t])
    row_eq = np.concatenate([np.zeros(len(di_e), int), np.ones(len(li_e), int)])
    order = np.lexsort((row_t, row_eq, row_e))
    row_e, row_t, row_eq = row_e[order], row_t[order], row_eq[order]
    is_d = row_eq == 0
    n_rows = len(row_e)

    def vals(g, l=0, diff=False):
        """Value of grid g at (entity, t-l) for every stacked row (diff rows: difference)."""
        tt = row_t - l
        ok = tt >= 0
        out = np.full(n_rows, np.nan)
        out[ok] = g[row_e[ok], tt[ok]]
        if diff:
            tt2 = tt - 1
            ok2 = tt2 >= 0
            prev = np.full(n_rows, np.nan)
            prev[ok2] = g[row_e[ok2], tt2[ok2]]
            out = out - prev
        return out

    def regressor(g, l=0):
        return np.where(is_d, vals(g, l, diff=True), vals(g, l))

    # --- regressors -----------------------------------------------------------------------
    names, Xcols = [], []
    for l in range(1, lags + 1):
        names.append(f"L{l}.{y}")
        Xcols.append(regressor(Y, l))
    for x in xs:
        names.append(x)
        Xcols.append(regressor(G[x]))
    n_main = len(names)
    if system:
        names.append("const")
        Xcols.append(np.where(is_d, 0.0, 1.0))
    dummy_periods: list[int] = []
    if time_effects:
        base_rows = ~is_d if system else is_d
        periods = np.unique(row_t[base_rows])
        # system: the first levels period is the base (the constant absorbs it);
        # difference: differenced dummies for every period are not collinear
        dummy_periods = [int(p) for p in (periods[1:] if system else periods)]
        for p_ in dummy_periods:
            dum = np.zeros((N, T))
            dum[:, p_] = 1.0
            names.append(f"year_{p_ + t0}")
            Xcols.append(regressor(dum))
    X = np.column_stack(Xcols)
    yv = regressor(Y)
    if not (np.isfinite(X).all() and np.isfinite(yv).all()):  # pragma: no cover - guard
        raise ValueError("Internal error: missing values in the estimation rows.")
    keep = _greedy_independent(X)
    dropped = [names[j] for j in range(len(names)) if j not in keep]
    lost_main = [n for n in dropped if n in names[:n_main]]
    if lost_main:
        raise ValueError("These regressors are perfectly collinear with the others (or do not "
                         "vary over time within entities): " + ", ".join(lost_main) + ".")
    X = X[:, keep]
    names = [names[j] for j in keep]

    # --- instruments ----------------------------------------------------------------------
    Zcols: list[np.ndarray] = []
    groups: list[tuple[str, str, str, list[int]]] = []  # label, equation, lags, col idx

    def add_group(label, eq, lag_desc, columns):
        idx = list(range(len(Zcols), len(Zcols) + len(columns)))
        Zcols.extend(columns)
        groups.append((label, eq, lag_desc, idx))

    def gmm_block(g, a, b, label):
        """GMM-style instruments: levels lagged a..b for the differenced equation,
        the difference lagged a-1 for the levels equation (system)."""
        max_l = T - 1 if b is None else b
        dcols, lcols = [], []
        lag_range = range(a, max_l + 1)
        if collapse:
            for l in lag_range:
                v = np.where(is_d, vals(g, l), np.nan)
                dcols.append(np.nan_to_num(v, nan=0.0))
        else:
            for t_ in np.unique(row_t[is_d]):
                at = is_d & (row_t == t_)
                for l in lag_range:
                    if t_ - l < 0:
                        continue
                    v = np.where(at, vals(g, l), np.nan)
                    dcols.append(np.nan_to_num(v, nan=0.0))
        add_group(f"GMM {label} (differenced eq.)", "differences",
                  f"{a}-{'all' if b is None else b}", dcols)
        if system:
            dv = np.where(~is_d, vals(g, a - 1, diff=True), np.nan)
            if collapse:
                lcols.append(np.nan_to_num(dv, nan=0.0))
            else:
                for t_ in np.unique(row_t[~is_d]):
                    lcols.append(np.nan_to_num(np.where(row_t == t_, dv, np.nan), nan=0.0))
            return lcols
        return []

    level_gmm: list[np.ndarray] = []
    level_gmm += gmm_block(Y, a_y, b_y, y)
    for x in endogenous:
        level_gmm += gmm_block(G[x], 2, x_max_lag, x)
    for x in predetermined:
        level_gmm += gmm_block(G[x], 1, x_max_lag, x)
    if system:
        add_group("GMM instruments for levels", "levels", "differences", level_gmm)
    if iv_vars:
        ivc = [np.nan_to_num(regressor(G[v]), nan=0.0) for v in iv_vars]
        add_group("IV: " + ", ".join(iv_vars), "both" if system else "differences", "0", ivc)
    if time_effects:
        if system:
            per = np.unique(row_t[~is_d])
            tcols = [np.where(~is_d & (row_t == p_), 1.0, 0.0) for p_ in per]
            add_group("IV: period dummies", "levels", "0", tcols)
        else:
            per = sorted(set(row_t[is_d]) | set(row_t[is_d] - 1))
            tcols = []
            for p_ in per:
                dum = np.zeros((N, T))
                dum[:, p_] = 1.0
                tcols.append(np.nan_to_num(regressor(dum), nan=0.0))
            add_group("IV: period dummies", "differences", "0", tcols)
    if system:
        add_group("IV: constant", "levels", "0", [np.where(is_d, 0.0, 1.0)])

    if not Zcols:
        raise ValueError("No instruments: add GMM lags or instrumental variables.")
    Zfull = np.column_stack(Zcols)
    zkeep = _independent_cols(Zfull)
    Z = Zfull[:, zkeep]
    L, K = Z.shape[1], X.shape[1]
    if L < K:
        raise ValueError(f"Not identified: {L} usable instrument(s) for {K} coefficient(s). "
                         "Allow more GMM lags, add instruments or drop regressors.")

    # group operator and error-slot operator
    _, grp = np.unique(row_e, return_inverse=True)
    n_g = int(grp.max()) + 1
    Gs = sparse.csr_matrix((np.ones(n_rows), (grp, np.arange(n_rows))), shape=(n_g, n_rows))
    slot = row_e * T + row_t
    ri = np.concatenate([np.arange(n_rows), np.where(is_d)[0]])
    ci = np.concatenate([slot, slot[is_d] - 1])
    vv = np.concatenate([np.ones(n_rows), -np.ones(int(is_d.sum()))])
    As = sparse.csr_matrix((vv, (ri, ci)), shape=(n_rows, N * T))
    p = _Pieces(X, yv, Z, Gs, As)

    two = steps == "two"
    res = _gmm(p, two, robust)
    b, e = res["b"], res["e"]
    nobs = int((~is_d).sum()) if system else int(is_d.sum())

    # sigma^2 as in xtabond2 (both methods): half the mean squared one-step residual of
    # the differenced equation, no degrees-of-freedom correction
    e1 = res["e1"]
    ed = e1[is_d]
    sig2 = float(ed @ ed) / (2.0 * int(is_d.sum()))
    if res["V"] is None:
        res["V"] = sig2 * res["M1inv"]
    V = res["V"]
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    z = np.divide(b, se, out=np.full_like(b, np.nan), where=se > 0)
    pv = 2 * stats.norm.sf(np.abs(z))
    ci = pd.DataFrame({"lo": b - 1.959963984540054 * se, "hi": b + 1.959963984540054 * se},
                      index=names)
    table = coef_table(pd.Series(b, index=names), pd.Series(se, index=names),
                       pd.Series(z, index=names), pd.Series(pv, index=names), ci, "z")
    order_names = [n for n in names if n != "const"] + (["const"] if "const" in names else [])
    table = table.loc[order_names]
    vcov = pd.DataFrame(V, index=names, columns=names).loc[order_names, order_names]

    # --- tests ----------------------------------------------------------------------------
    tests = []
    Ze_e = p.group_moments(e)
    # Arellano-Bond AR(m) tests on the differenced residuals
    ed_grid = np.full((N, T), np.nan)
    ed_grid[row_e[is_d], row_t[is_d]] = e[is_d]
    for m in (1, 2):
        w = np.zeros(n_rows)
        lagged = vals(ed_grid, m)
        w[is_d] = np.nan_to_num(lagged[is_d], nan=0.0)
        we = np.asarray(Gs @ (w * e)).ravel()
        num = we.sum()
        if robust or two:
            t1 = float(we @ we)
        else:
            Aw = As.T @ w
            t1 = sig2 * float(Aw @ Aw)
        Xw = X.T @ w
        PA = res["Minv"] @ p.ZX.T @ res["A"]
        if robust or two:
            Zew = Ze_e.T @ we                         # sum_i Z_i' e_i e_i' w_i
        else:
            # sigma^2 sum_i Z_i' H_i w_i, with H's differenced-equation block only (as
            # xtabond2; w is zero in the levels rows)
            Ad = sparse.diags(is_d.astype(float)) @ As
            Zew = sig2 * (p.Z.T @ (Ad @ (Ad.T @ w)))
        t2 = -2.0 * float(Xw @ PA @ Zew)
        t3 = float(Xw @ V @ Xw)
        var = t1 + t2 + t3
        if var > 0 and np.any(w):
            zs = num / np.sqrt(var)
            tests.append(_test_row(f"Arellano-Bond AR({m}) in first differences", zs,
                                   2 * stats.norm.sf(abs(zs)),
                                   f"No AR({m}) in the differenced errors"
                                   + (" (expected to be rejected)" if m == 1 else
                                      " (needed for valid instruments)"), "z"))

    dfo = L - K
    # Sargan (not robust): one-step residuals, H-based weights, xtabond2's sigma^2
    Ze1 = p.Z.T @ e1
    sargan = float(Ze1 @ res["W1"] @ Ze1) / sig2
    hansen = _hansen(p, res)
    if dfo > 0:
        tests.append(_test_row("Sargan test of overidentifying restrictions", sargan,
                               stats.chi2.sf(sargan, dfo),
                               "Instruments are valid (not robust; not weakened by many "
                               "instruments)", dfo))
        tests.append(_test_row("Hansen J test of overidentifying restrictions", hansen,
                               stats.chi2.sf(hansen, dfo),
                               "Instruments are valid (robust; weakened by many "
                               "instruments)", dfo))
        # difference-in-Hansen, as xtabond2: the "excluding" J re-estimates the model with
        # the subset of instruments, weighting by the full model's one-step moment
        # covariance restricted to that subset (so the difference can be negative).
        Ze1_full = np.asarray(Gs @ (Zfull * e1[:, None]))
        S_full = Ze1_full.T @ Ze1_full
        for label, eq, _lagd, idx in groups:
            # the levels-GMM block (system) and the standard IV regressors
            if not idx or not (label == "GMM instruments for levels"
                               or (label.startswith("IV: ") and label not in
                                   ("IV: constant", "IV: period dummies"))):
                continue
            excl = [j for j in range(Zfull.shape[1]) if j not in set(idx)]
            if not excl:
                continue
            sub = np.asarray(excl)[_independent_cols(Zfull[:, excl])]
            Zs = Zfull[:, sub]
            Ls = Zs.shape[1]
            dg = L - Ls
            if dg <= 0 or Ls < K:
                continue
            Ws = np.linalg.pinv(S_full[np.ix_(sub, sub)])
            ZsX, Zsy = Zs.T @ X, Zs.T @ yv
            bs = np.linalg.pinv(ZsX.T @ Ws @ ZsX) @ (ZsX.T @ Ws @ Zsy)
            gs = Zs.T @ (yv - X @ bs)
            hs = float(gs @ Ws @ gs) if Ls > K else 0.0
            diff = hansen - hs
            name = "GMM instruments for levels" if label.startswith("GMM instruments for") \
                else label
            tests.append(_test_row(f"Difference-in-Hansen: {name}", diff,
                                   stats.chi2.sf(diff, dg) if diff >= 0 else np.nan,
                                   "This instrument subset is exogenous", dg))
            tests.append(_test_row(f"  Hansen excluding {name}", hs,
                                   stats.chi2.sf(hs, Ls - K) if Ls > K else np.nan,
                                   "Remaining instruments are valid", Ls - K))
    # Wald test of all slope coefficients (excluding the constant)
    sl = [i for i, n in enumerate(names) if n != "const"]
    if sl:
        bs = b[sl]
        try:
            wald = float(bs @ np.linalg.solve(V[np.ix_(sl, sl)], bs))
            tests.append(_test_row("Wald test: all coefficients (except constant) = 0", wald,
                                   stats.chi2.sf(wald, len(sl)),
                                   "All slope coefficients are zero", len(sl)))
        except np.linalg.LinAlgError:
            pass
    tests_df = pd.DataFrame(tests)
    if not tests_df.empty:
        tests_df["p-value"] = tests_df["p-value"].astype(float)
        tests_df.loc[tests_df["p-value"].isna(), "Reject H0 at 5%?"] = ""

    # --- warnings & stats -----------------------------------------------------------------
    notes: list[str] = []
    if L > n_g:
        notes.append(f"{L} instruments for {n_g} groups: more instruments than groups weakens "
                     "the Hansen test and biases the estimates towards OLS/fixed effects "
                     "(Roodman 2009). Collapse the instruments or limit the GMM lags.")
    if dfo == 0:
        notes.append("Exactly identified: no overidentification tests are available.")
    if two and not robust:
        notes.append("Uncorrected two-step standard errors are severely downward biased; use "
                     "robust=True for Windmeijer-corrected errors.")
    if dropped:
        notes.append("Dropped for collinearity: " + ", ".join(dropped) + ".")

    obs_rows = ~is_d if system else is_d
    per_g = np.bincount(row_e[obs_rows], minlength=N)
    per_g = per_g[per_g > 0]
    stats_df = pd.DataFrame({"Value": {
        "Method": METHODS[method],
        "Steps": STEPS[steps] if robust or not two else "Two-step (uncorrected SEs)",
        "Standard errors": ("Robust (Windmeijer)" if two else "Robust (cluster by entity)")
        if robust else "Not robust",
        "Observations": nobs,
        "Groups": n_g,
        "Instruments": L,
        "Instruments collapsed": "Yes" if collapse else "No",
        "Coefficients": K,
        "Obs per group (min)": int(per_g.min()),
        "Obs per group (avg)": round(float(per_g.mean()), 2),
        "Obs per group (max)": int(per_g.max()),
        "Time effects": "Yes" if time_effects else "No",
        "Periods": f"{int(row_t[obs_rows].min()) + t0}-{int(row_t[obs_rows].max()) + t0}",
    }})

    inst_df = pd.DataFrame([{"Instrument group": lab, "Equation": eq, "Lags": lagd,
                             "Columns (independent)": int(np.isin(idx, zkeep).sum())}
                            for lab, eq, lagd, idx in groups if idx])

    samp_mask = obs_rows
    s_e, s_t = row_e[samp_mask], row_t[samp_mask]
    sample = pd.DataFrame({entity: ents[s_e], time: s_t + t0})
    for c in [y, *xs]:
        sample[c] = G[c][s_e, s_t]
    sample = sample.sort_values([entity, time]).reset_index(drop=True)

    return DPanelOutput(table=table, tests=tests_df, stats=stats_df, nobs=nobs,
                        n_groups=n_g, n_instruments=L, method=method, steps=steps,
                        data=sample, vcov=vcov, instruments=inst_df, warnings=notes)
