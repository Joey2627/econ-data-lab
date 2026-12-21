"""Modern causal-inference designs: regression discontinuity, synthetic control and
staggered difference-in-differences.

* Regression discontinuity: local-polynomial estimates with the MSE-optimal bandwidth and
  the robust bias-corrected inference of Calonico, Cattaneo & Titiunik (2014), through the
  `rdrobust` package; the Cattaneo, Jansson & Ma (2020) density test through `rddensity`;
  binned-scatter data for the RD plot, bandwidth sensitivity, placebo cutoffs and
  covariate balance.
* Synthetic control (Abadie, Diamond & Hainmueller 2010) with nested optimisation of the
  predictor weights V, in-space and in-time placebos and leave-one-out paths.
* Staggered difference-in-differences: Callaway & Sant'Anna (2021) group-time ATTs and
  their aggregations, the Goodman-Bacon (2021) decomposition of two-way fixed effects and
  the Sun & Abraham (2021) interaction-weighted event study.

Like models.py: plain DataFrames in, plain results out, no Streamlit.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from econlab.models import coef_table, complete_rows, stars


def _test_row(name, stat, p, null, df=None):
    p = float(p)
    return {"Test": name, "Statistic": float(stat), "p-value": p,
            "df": "" if df is None else str(df), "Null hypothesis": null,
            "Reject H0 at 5%?": "Yes" if p < 0.05 else "No"}


def _numeric(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if not pd.api.types.is_numeric_dtype(d[c]):
            conv = pd.to_numeric(d[c], errors="coerce")
            if conv.notna().sum() < d[c].notna().sum():
                raise ValueError(f"'{c}' must be numeric.")
            d[c] = conv
    return d


# =====================================================================================
# Regression discontinuity
# =====================================================================================

RD_KERNELS = {"triangular": "tri", "uniform": "uni", "epanechnikov": "epa"}
RD_BWSELECT = {"mserd": "MSE-optimal, same on both sides (mserd)",
               "msetwo": "MSE-optimal, separate on each side (msetwo)",
               "cerrd": "CER-optimal, same on both sides (cerrd)",
               "certwo": "CER-optimal, separate on each side (certwo)"}
RD_VCE = {"nn": "Nearest-neighbour (rdrobust default)", "hc0": "HC0", "hc1": "HC1",
          "hc2": "HC2", "hc3": "HC3"}


@dataclass
class RDOutput:
    estimate: pd.DataFrame       # rows Conventional / Bias-corrected / Robust
    stats: pd.DataFrame
    bandwidths: pd.DataFrame     # h (estimation) and b (bias) on each side
    density: pd.DataFrame        # manipulation test (tests layout)
    bins: pd.DataFrame           # binned means for the RD plot
    fit: pd.DataFrame            # fitted lines for the RD plot (x, fit, side, kind)
    first_stage: pd.DataFrame | None   # fuzzy RD: jump in treatment take-up
    sensitivity: pd.DataFrame | None   # estimate at 0.5h ... 2h
    placebo: pd.DataFrame | None       # estimates at fake cutoffs
    balance: pd.DataFrame | None       # RD estimate on each covariate
    cutoff: float = 0.0
    p: int = 1
    kernel: str = "triangular"
    h: tuple = (np.nan, np.nan)
    b: tuple = (np.nan, np.nan)
    fuzzy: str | None = None
    data: pd.DataFrame = field(repr=False, default=None)


def _rdpkg():
    try:
        import rdrobust  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ValueError("Regression discontinuity needs the 'rdrobust' package "
                         "(pip install rdrobust).") from e
    import rdrobust
    return rdrobust


def _quiet(fn, *a, **kw):
    """Run an rdpackages function without its console chatter and warnings."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _rdfit(y, x, c, p, kernel, bwselect, vce, covs=None, cluster=None, fuzzy=None,
           h=None, b=None):
    rd = _rdpkg()
    kw = dict(c=c, p=p, kernel=RD_KERNELS[kernel], bwselect=bwselect, vce=vce)
    if covs is not None:
        kw["covs"] = covs
    if cluster is not None:
        kw["cluster"] = cluster
        kw["vce"] = "hc1" if vce == "nn" else vce   # rdrobust: CR1 with clusters
    if fuzzy is not None:
        kw["fuzzy"] = fuzzy
    if h is not None:
        kw["h"] = h
    if b is not None:
        kw["b"] = b
    try:
        return _quiet(rd.rdrobust, y, x, **kw)
    except Exception as e:
        raise ValueError(f"rdrobust could not fit this model: {e}") from e


def _rd_table(r, which: str = "") -> pd.DataFrame:
    """Conventional / bias-corrected / robust rows of an rdrobust result."""
    if which == "T":   # first stage of a fuzzy design
        coef, se, pv, ci = r.tau_T, r.se_T, r.pv_T, r.ci_T
    else:
        coef, se, pv, ci = r.coef, r.se, r.pv, r.ci
    co = np.asarray(coef).ravel().astype(float)
    s = np.asarray(se).ravel().astype(float)
    p = np.asarray(pv).ravel().astype(float)
    ci = np.asarray(ci, dtype=float).reshape(3, 2)
    idx = ["Conventional", "Bias-corrected", "Robust"]
    t = coef_table(pd.Series(co, idx), pd.Series(s, idx), pd.Series(co / s, idx),
                   pd.Series(p, idx), pd.DataFrame(ci, index=idx), "z")
    t.index.name = "Inference"
    return t


def _rd_summary(r) -> dict:
    """Compact numbers from one rdrobust fit (for sensitivity / placebo / balance rows)."""
    co = np.asarray(r.coef).ravel().astype(float)
    se = np.asarray(r.se).ravel().astype(float)
    pv = np.asarray(r.pv).ravel().astype(float)
    ci = np.asarray(r.ci, dtype=float).reshape(3, 2)
    bws = np.asarray(r.bws, dtype=float)
    return {"Estimate": co[0], "Std. error": se[0], "Robust estimate": co[2],
            "Robust std. error": se[2], "Robust CI low": ci[2, 0], "Robust CI high": ci[2, 1],
            "Robust p-value": pv[2], "": stars(pv[2]),
            "Bandwidth h (left)": bws[0, 0], "Bandwidth h (right)": bws[0, 1],
            "Obs. used (left)": int(np.asarray(r.N_h)[0]),
            "Obs. used (right)": int(np.asarray(r.N_h)[1])}


def _kernel_w(u: np.ndarray, kernel: str) -> np.ndarray:
    a = np.abs(u)
    if kernel == "uniform":
        w = np.where(a <= 1, 0.5, 0.0)
    elif kernel == "epanechnikov":
        w = np.where(a <= 1, 0.75 * (1 - a ** 2), 0.0)
    else:
        w = np.where(a <= 1, 1 - a, 0.0)
    return w


def _local_fit(x, y, c, h, p, kernel, side, n=60) -> pd.DataFrame:
    """Kernel-weighted polynomial fit of y on (x - c) within the bandwidth on one side."""
    m = (x < c) if side == "left" else (x >= c)
    xs, ys = x[m], y[m]
    w = _kernel_w((xs - c) / h, kernel)
    keep = w > 0
    xs, ys, w = xs[keep], ys[keep], w[keep]
    if len(xs) <= p + 1:
        return pd.DataFrame(columns=["x", "fit", "side", "kind"])
    X = np.vander(xs - c, p + 1, increasing=True)
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], ys * sw, rcond=None)[0]
    grid = np.linspace(max(c - h, xs.min()), c, n) if side == "left" else \
        np.linspace(c, min(c + h, xs.max()), n)
    fit = np.vander(grid - c, p + 1, increasing=True) @ beta
    return pd.DataFrame({"x": grid, "fit": fit, "side": side,
                         "kind": f"Local polynomial (p={p}, within h)"})


def rd_plot_data(df: pd.DataFrame, y: str, running: str, cutoff: float = 0.0, p: int = 1,
                 kernel: str = "triangular", h: float | tuple | None = None,
                 nbins: int | None = None, global_order: int = 4):
    """Data for an RD plot.

    Returns (bins, fit): `bins` has the binned means (evenly spaced bins, number chosen by
    rdplot's mimicking-variance rule unless `nbins` is given) with 95% CIs; `fit` has the
    local polynomial on each side within the bandwidth `h` (the main estimate's h) and a
    global polynomial of order `global_order` on each side (the usual rdplot lines).
    """
    rd = _rdpkg()
    d = complete_rows(df, [y, running])
    d = _numeric(d.copy(), [y, running])
    x, yy = d[running].to_numpy(float), d[y].to_numpy(float)
    kw = dict(c=cutoff, p=global_order, hide=True, ci=95)
    if nbins:
        kw["nbins"] = int(nbins)
    try:
        r = _quiet(rd.rdplot, yy, x, **kw)
        vb = r.vars_bins
        bins = pd.DataFrame({"x": vb["rdplot_mean_x"].to_numpy(float),
                             "y": vb["rdplot_mean_y"].to_numpy(float),
                             "CI low": vb["rdplot_ci_l"].to_numpy(float),
                             "CI high": vb["rdplot_ci_r"].to_numpy(float),
                             "bin center": vb["rdplot_mean_bin"].to_numpy(float)})
        bins["side"] = np.where(bins["x"] < cutoff, "left", "right")
        bins = bins.dropna(subset=["x", "y"]).reset_index(drop=True)
        vp = r.vars_poly
        gx = vp["rdplot_x"].to_numpy(float)
        gy = vp["rdplot_y"].to_numpy(float)
        glob = pd.DataFrame({"x": gx, "fit": gy,
                             "side": np.where(gx < cutoff, "left", "right"),
                             "kind": f"Global polynomial (order {global_order})"})
        glob = glob[np.isfinite(glob["fit"])]
    except Exception:
        bins, glob = _simple_bins(x, yy, cutoff, nbins or 20), pd.DataFrame()
    if h is None:
        hl = hr = float(np.nan)
    elif np.ndim(h) == 0:
        hl = hr = float(h)
    else:
        hl, hr = float(h[0]), float(h[1])
    parts = [glob]
    if np.isfinite(hl):
        parts.append(_local_fit(x, yy, cutoff, hl, p, kernel, "left"))
    if np.isfinite(hr):
        parts.append(_local_fit(x, yy, cutoff, hr, p, kernel, "right"))
    fit = pd.concat([q for q in parts if len(q)], ignore_index=True) if any(len(q) for q in parts) \
        else pd.DataFrame(columns=["x", "fit", "side", "kind"])
    return bins, fit


def _simple_bins(x, y, c, k) -> pd.DataFrame:
    rows = []
    for side, m in (("left", x < c), ("right", x >= c)):
        if m.sum() == 0:
            continue
        edges = np.linspace(x[m].min(), x[m].max(), k + 1)
        idx = np.clip(np.digitize(x[m], edges) - 1, 0, k - 1)
        for j in range(k):
            s = idx == j
            if s.sum():
                yy = y[m][s]
                se = yy.std(ddof=1) / np.sqrt(len(yy)) if len(yy) > 1 else np.nan
                rows.append({"x": x[m][s].mean(), "y": yy.mean(), "CI low": yy.mean() - 1.96 * se,
                             "CI high": yy.mean() + 1.96 * se,
                             "bin center": (edges[j] + edges[j + 1]) / 2, "side": side})
    return pd.DataFrame(rows)


def rd_density(df: pd.DataFrame, running: str, cutoff: float = 0.0) -> pd.DataFrame:
    """Cattaneo-Jansson-Ma (2020) local-polynomial density test for manipulation of the
    running variable at the cutoff (rddensity package, jackknife robust statistic)."""
    try:
        from rddensity import rddensity
    except ImportError as e:  # pragma: no cover
        raise ValueError("The density test needs the 'rddensity' package "
                         "(pip install rddensity).") from e
    x = pd.to_numeric(df[running], errors="coerce").dropna().to_numpy(float)
    if (x < cutoff).sum() < 10 or (x >= cutoff).sum() < 10:
        raise ValueError("The density test needs at least 10 observations on each side "
                         "of the cutoff.")
    try:
        r = _quiet(rddensity, x, c=cutoff)
        t, p = float(r.test["t_jk"]), float(r.test["p_jk"])
        row = _test_row("Cattaneo-Jansson-Ma density test (manipulation)", t, p,
                        "the density of the running variable is continuous at the cutoff "
                        "(no sorting/manipulation)")
        row["Density left"] = float(r.hat["left"])
        row["Density right"] = float(r.hat["right"])
        row["Bandwidth left"] = float(r.h["left"])
        row["Bandwidth right"] = float(r.h["right"])
        row["Obs. used (left)"] = int(r.n["eff_left"])
        row["Obs. used (right)"] = int(r.n["eff_right"])
    except Exception as e:
        raise ValueError(f"The density test failed: {e}") from e
    return pd.DataFrame([row])


def rd_sensitivity(df: pd.DataFrame, y: str, running: str, cutoff: float = 0.0, p: int = 1,
                   kernel: str = "triangular", h: float | tuple | None = None,
                   b: float | tuple | None = None, multipliers=(0.5, 0.75, 1.0, 1.5, 2.0),
                   covariates: list[str] | None = None, cluster: str | None = None,
                   fuzzy: str | None = None, vce: str = "nn") -> pd.DataFrame:
    """The RD estimate at multiples of the bandwidth h (the pilot bandwidth b is scaled by
    the same factor, so h/b stays fixed). If h is not given the MSE-optimal one is used."""
    covariates = covariates or []
    y_, x_, cv, cl, fz, d = _rd_inputs(df, y, running, covariates, cluster, fuzzy)
    if h is None:
        r = _rdfit(y_, x_, cutoff, p, kernel, "mserd", vce, cv, cl, fz)
        h = tuple(np.asarray(r.bws, float)[0])
        b = tuple(np.asarray(r.bws, float)[1])
    hl, hr = (h, h) if np.ndim(h) == 0 else tuple(h)
    if b is None:
        bl, br = hl, hr
    else:
        bl, br = (b, b) if np.ndim(b) == 0 else tuple(b)
    rows = []
    for m in multipliers:
        row = {"Bandwidth multiple": float(m)}
        try:
            r = _rdfit(y_, x_, cutoff, p, kernel, "mserd", vce, cv, cl, fz,
                       h=[m * hl, m * hr], b=[m * bl, m * br])
            row.update(_rd_summary(r))
        except ValueError as e:
            row["Note"] = str(e)
        rows.append(row)
    return pd.DataFrame(rows)


def rd_placebo(df: pd.DataFrame, y: str, running: str, cutoff: float = 0.0, p: int = 1,
               kernel: str = "triangular", placebo_cutoffs: list[float] | None = None,
               covariates: list[str] | None = None, cluster: str | None = None,
               vce: str = "nn") -> pd.DataFrame:
    """RD estimates at fake cutoffs where nothing should happen. Each placebo uses only the
    observations on its own side of the true cutoff (so the real jump cannot contaminate
    it) and its own MSE-optimal bandwidth. Default placebos: the 1/3 and 2/3 quantiles of
    the running variable on each side."""
    covariates = covariates or []
    y_, x_, cv, cl, _, d = _rd_inputs(df, y, running, covariates, cluster, None)
    if placebo_cutoffs is None:
        lo, hi = x_[x_ < cutoff], x_[x_ >= cutoff]
        placebo_cutoffs = []
        if len(lo) >= 40:
            placebo_cutoffs += list(np.quantile(lo, [1 / 3, 2 / 3]))
        if len(hi) >= 40:
            placebo_cutoffs += list(np.quantile(hi, [1 / 3, 2 / 3]))
    rows = []
    for pc in sorted(float(v) for v in placebo_cutoffs):
        side = "left" if pc < cutoff else "right"
        m = (x_ < cutoff) if side == "left" else (x_ >= cutoff)
        row = {"Cutoff": pc, "Side of true cutoff": side}
        try:
            if pc == cutoff:
                raise ValueError("that is the true cutoff")
            if (x_[m] < pc).sum() < 10 or (x_[m] >= pc).sum() < 10:
                raise ValueError("fewer than 10 observations on one side")
            r = _rdfit(y_[m], x_[m], pc, p, kernel, "mserd", vce,
                       None if cv is None else cv[m], None if cl is None else cl[m])
            row.update(_rd_summary(r))
        except ValueError as e:
            row["Note"] = str(e)
        rows.append(row)
    return pd.DataFrame(rows)


def rd_balance(df: pd.DataFrame, covariates: list[str], running: str, cutoff: float = 0.0,
               p: int = 1, kernel: str = "triangular", cluster: str | None = None,
               vce: str = "nn") -> pd.DataFrame:
    """RD estimate with each pre-determined covariate as the outcome (each with its own
    MSE-optimal bandwidth). Significant jumps cast doubt on the design."""
    rows = []
    for v in covariates:
        row = {"Covariate": v}
        try:
            y_, x_, _, cl, _, d = _rd_inputs(df, v, running, [], cluster, None)
            r = _rdfit(y_, x_, cutoff, p, kernel, "mserd", vce, None, cl)
            row.update(_rd_summary(r))
            hl = float(np.asarray(r.bws, float)[0, 0])
            row["Mean just below cutoff"] = float(y_[(x_ < cutoff) & (x_ >= cutoff - hl)].mean())
        except ValueError as e:
            row["Note"] = str(e)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.set_index("Covariate") if len(out) else out


def _rd_inputs(df, y, running, covariates, cluster, fuzzy):
    if y == running:
        raise ValueError("The outcome and the running variable must be different columns.")
    cols = list(dict.fromkeys([y, running, *covariates]
                              + ([cluster] if cluster else []) + ([fuzzy] if fuzzy else [])))
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError("Column(s) not found: " + ", ".join(missing))
    d = complete_rows(df, cols)
    d = _numeric(d.copy(), [c for c in [y, running, *covariates] + ([fuzzy] if fuzzy else [])])
    x = d[running].to_numpy(float)
    yy = d[y].to_numpy(float)
    cv = d[covariates].to_numpy(float) if covariates else None
    cl = pd.factorize(d[cluster])[0] if cluster else None
    fz = d[fuzzy].to_numpy(float) if fuzzy else None
    return yy, x, cv, cl, fz, d


def rd(df: pd.DataFrame, y: str, running: str, cutoff: float = 0.0, p: int = 1,
       kernel: str = "triangular", bwselect: str = "mserd", h: float | None = None,
       covariates: list[str] | None = None, cluster: str | None = None,
       fuzzy: str | None = None, vce: str = "nn", balance: list[str] | None = None,
       placebo_cutoffs: list[float] | None = None, diagnostics: bool = True) -> RDOutput:
    """Sharp (or fuzzy, with `fuzzy` = treatment take-up column) regression discontinuity.

    Local polynomial of order p (1 = local linear) with the chosen kernel, MSE-optimal
    bandwidth (rdbwselect 'mserd' by default) or a manual h, and Calonico-Cattaneo-Titiunik
    robust bias-corrected inference (bias estimated with a polynomial of order p+1 and
    pilot bandwidth b). Covariates (adjustment) and cluster-robust (CR1) errors optional.

    diagnostics=True also computes the density test, bandwidth sensitivity, placebo
    cutoffs and (for the `balance` columns) covariate balance.
    """
    covariates = covariates or []
    if p not in (0, 1, 2, 3, 4):
        raise ValueError("Polynomial order p must be between 0 and 4 (1 or 2 recommended).")
    if kernel not in RD_KERNELS:
        raise ValueError("Kernel must be one of: " + ", ".join(RD_KERNELS))
    if bwselect not in RD_BWSELECT:
        raise ValueError("Bandwidth rule must be one of: " + ", ".join(RD_BWSELECT))
    if vce not in RD_VCE:
        raise ValueError("Variance option must be one of: " + ", ".join(RD_VCE))
    y_, x_, cv, cl, fz, d = _rd_inputs(df, y, running, covariates, cluster, fuzzy)
    nl, nr = int((x_ < cutoff).sum()), int((x_ >= cutoff).sum())
    if min(nl, nr) < 10:
        raise ValueError(f"Too few observations on one side of the cutoff {cutoff:g} "
                         f"({nl} below, {nr} at or above). Check the cutoff value.")
    if h is not None and h <= 0:
        raise ValueError("The bandwidth h must be positive.")
    if fuzzy is not None and np.unique(fz).size < 2:
        raise ValueError(f"The treatment column '{fuzzy}' does not vary.")
    r = _rdfit(y_, x_, cutoff, p, kernel, bwselect, vce, cv, cl, fz,
               h=None if h is None else float(h))
    est = _rd_table(r)
    first = _rd_table(r, "T") if fuzzy else None
    bws = np.asarray(r.bws, float)
    bw = pd.DataFrame({"Left": bws[:, 0], "Right": bws[:, 1]},
                      index=["h (estimation)", "b (bias correction)"])
    hl, hr = float(bws[0, 0]), float(bws[0, 1])
    s = {"Observations": len(d), "Observations below cutoff": nl,
         "Observations at/above cutoff": nr,
         "Effective obs. left (within h)": int(np.asarray(r.N_h)[0]),
         "Effective obs. right (within h)": int(np.asarray(r.N_h)[1]),
         "Cutoff": float(cutoff), "Polynomial order p": int(p),
         "Bias-correction order q": int(p + 1), "Kernel": kernel,
         "Bandwidth rule": "manual" if h is not None else RD_BWSELECT[bwselect],
         "h left": hl, "h right": hr, "b left": float(bws[1, 0]), "b right": float(bws[1, 1]),
         "Variance": "Cluster-robust (CR1)" if cluster else RD_VCE[vce],
         "Design": "Fuzzy" if fuzzy else "Sharp"}
    if cluster:
        s["Clusters"] = int(len(np.unique(cl)))
    if covariates:
        s["Covariates"] = ", ".join(covariates)
    w = (x_ >= cutoff - hl) & (x_ < cutoff)
    s["Mean outcome just below cutoff"] = float(y_[w].mean()) if w.any() else np.nan
    bins, fit = rd_plot_data(d, y, running, cutoff, p, kernel, (hl, hr))
    density = sens = plac = bal = None
    if diagnostics:
        try:
            density = rd_density(d, running, cutoff)
        except ValueError as e:
            density = pd.DataFrame([{"Test": "Cattaneo-Jansson-Ma density test (manipulation)",
                                     "Statistic": np.nan, "p-value": np.nan, "df": "",
                                     "Null hypothesis": str(e), "Reject H0 at 5%?": ""}])
        sens = rd_sensitivity(d, y, running, cutoff, p, kernel, (hl, hr),
                              (float(bws[1, 0]), float(bws[1, 1])),
                              covariates=covariates, cluster=cluster, fuzzy=fuzzy, vce=vce)
        if not fuzzy:
            plac = rd_placebo(d, y, running, cutoff, p, kernel, placebo_cutoffs,
                              covariates, cluster, vce)
        if balance:
            bal = rd_balance(df, balance, running, cutoff, p, kernel, cluster, vce)
    if density is None:
        density = pd.DataFrame(columns=["Test", "Statistic", "p-value", "df",
                                        "Null hypothesis", "Reject H0 at 5%?"])
    return RDOutput(est, pd.DataFrame({"Value": pd.Series(s, dtype=object)}), bw, density,
                    bins, fit, first, sens, plac, bal, float(cutoff), int(p), kernel,
                    (hl, hr), (float(bws[1, 0]), float(bws[1, 1])), fuzzy, d)


# =====================================================================================
# Synthetic control
# =====================================================================================

SYNTH_V = {"nested": "Nested optimisation of V (minimises pre-treatment outcome MSPE, as Synth)",
           "regression": "Regression-based V (Synth's starting value, no optimisation)",
           "equal": "Equal predictor weights"}


@dataclass
class SynthOutput:
    weights: pd.DataFrame        # donor weights (Unit, Weight), largest first
    balance: pd.DataFrame        # predictor balance: Treated, Synthetic, Donor mean, V weight
    path: pd.DataFrame           # time, Treated, Synthetic, Gap
    stats: pd.DataFrame
    tests: pd.DataFrame          # permutation inference
    placebo_gaps: pd.DataFrame | None    # long: unit, time, gap (treated unit included)
    placebo_table: pd.DataFrame | None   # per unit: pre/post RMSPE, ratio, rank
    leave_one_out: pd.DataFrame | None   # long: dropped donor, time, synthetic
    in_time: pd.DataFrame | None         # time, Treated, Synthetic, Gap with a fake start
    v_weights: pd.Series = None
    treated: object = None
    start: float = None
    pre_rmspe: float = np.nan
    post_rmspe: float = np.nan
    data: pd.DataFrame = field(repr=False, default=None)


def _simplex_ls(A: np.ndarray, b: np.ndarray, polish: bool = True) -> np.ndarray:
    """min ||A w - b||² subject to w >= 0, sum(w) = 1 (NNLS with a heavily weighted
    adding-up row, then an exact equality-constrained solve on the active set)."""
    k = A.shape[1]
    if k == 1:
        return np.ones(1)
    M = 1e3 * max(np.abs(A).max(), np.abs(b).max(), 1e-12)
    w, _ = optimize.nnls(np.vstack([A, np.full((1, k), M)]), np.append(b, M), maxiter=50 * k)
    if polish:
        S = np.flatnonzero(w > 1e-10)
        if len(S):
            As = A[:, S]
            K = np.zeros((len(S) + 1, len(S) + 1))
            K[:-1, :-1] = 2 * As.T @ As
            K[:-1, -1] = 1
            K[-1, :-1] = 1
            rhs = np.append(2 * As.T @ b, 1.0)
            sol = np.linalg.lstsq(K, rhs, rcond=None)[0][:-1]
            if (sol >= -1e-12).all():
                w = np.zeros(k)
                w[S] = sol
    w = np.clip(w, 0, None)
    return w / w.sum() if w.sum() > 0 else np.full(k, 1 / k)


def _w_given_v(X1, X0, v, polish: bool = True):
    sv = np.sqrt(np.maximum(v, 0))
    return _simplex_ls(X0 * sv[:, None], X1 * sv, polish)


def _regression_v(X, Z) -> np.ndarray:
    """Synth's regression-based V: diag(B B') with B from regressing each pre-period outcome
    on the (scaled) predictors across all units."""
    k = X.shape[0]
    Xa = np.column_stack([np.ones(X.shape[1]), X.T])
    try:
        B = np.linalg.lstsq(Xa, Z.T, rcond=None)[0][1:]
        v = np.diag(B @ B.T).copy()
    except np.linalg.LinAlgError:
        v = np.ones(k)
    if not np.isfinite(v).all() or v.sum() <= 0:
        v = np.ones(k)
    return v / v.sum()


def _synth_core(X1, X0, Z1, Z0, v_method: str, effort: str = "full", v_fixed=None):
    """Weights W (and V) for one treated unit. X: predictors (k × units, already scaled);
    Z: pre-period outcomes used for the outer loss.

    Nested V: Nelder-Mead on V (|θ|/Σ|θ|) minimising the pre-period outcome MSPE.
    effort="full" starts from equal weights, the regression-based V and four seeded random
    points, restarting each search twice (Nelder-Mead stalls on this kinked objective);
    effort="light" uses the first two starts once.
    """
    k = X0.shape[0]
    if v_fixed is not None:
        return _w_given_v(X1, X0, v_fixed), v_fixed
    if v_method == "equal" or k == 1:
        v = np.full(k, 1 / k)
        return _w_given_v(X1, X0, v), v
    v_reg = _regression_v(np.column_stack([X1, X0]), np.column_stack([Z1, Z0]))
    if v_method == "regression":
        return _w_given_v(X1, X0, v_reg), v_reg

    def loss_v(v, polish=False):
        w = _w_given_v(X1, X0, v, polish)
        e = Z1 - Z0 @ w
        return float(e @ e) / len(e)

    def obj(theta):
        v = np.abs(theta)
        s = v.sum()
        return loss_v(v / s) if s > 0 else 1e300

    starts = [np.full(k, 1 / k), v_reg]
    rounds = 1
    if effort == "full":
        rng = np.random.default_rng(12345)
        starts += [rng.dirichlet(np.ones(k)) for _ in range(4)]
        rounds = 3
    best_v, best = None, np.inf
    for x in starts:
        for _ in range(rounds):
            res = optimize.minimize(obj, x, method="Nelder-Mead",
                                    options={"maxiter": 300 * k, "maxfev": 300 * k,
                                             "xatol": 1e-6, "fatol": 1e-9})
            if abs(res.fun - obj(x)) < 1e-10 and _ > 0:
                break
            x = res.x
        v = np.abs(x) / np.abs(x).sum()
        val = loss_v(v, True)
        if val < best:
            best, best_v = val, v
    return _w_given_v(X1, X0, best_v), best_v


def _parse_predictors(predictors, pre_periods, default_window):
    """Predictor specs -> list of (label, variable, periods)."""
    specs = []
    for p in predictors or []:
        if isinstance(p, (tuple, list)):
            var, lo, hi = p[0], p[1], p[2] if len(p) > 2 else p[1]
            per = [t for t in pre_periods if lo <= t <= hi]
            label = f"{var} ({lo:g}-{hi:g})" if lo != hi else f"{var} ({lo:g})"
        else:
            var, per = p, list(default_window)
            label = var
        if not per:
            raise ValueError(f"The averaging window for '{var}' contains no pre-treatment period.")
        specs.append((label, var, per))
    return specs


def _synth_matrices(wide: dict, units, specs):
    """Predictor matrix (k × units) from per-variable wide tables (time × unit)."""
    rows = []
    for label, var, per in specs:
        tab = wide[var].loc[per, units]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows.append(tab.mean(axis=0, skipna=True).to_numpy(float))
    return np.vstack(rows)


def _fit_one(wide, y, treated, donors, specs, fit_periods, all_periods, v_method,
             effort="full", v_fixed=None):
    X = _synth_matrices(wide, [treated, *donors], specs)
    sd = X.std(axis=1, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Xs = X / sd[:, None]
    Y = wide[y]
    Z = Y.loc[fit_periods, [treated, *donors]].to_numpy(float)
    w, v = _synth_core(Xs[:, 0], Xs[:, 1:], Z[:, 0], Z[:, 1:], v_method, effort, v_fixed)
    path_t = Y.loc[all_periods, treated].to_numpy(float)
    path_s = Y.loc[all_periods, donors].to_numpy(float) @ w
    return w, v, X, path_t, path_s


def _rmspe(gap, mask):
    g = gap[mask]
    return float(np.sqrt(np.mean(g ** 2))) if len(g) else np.nan


def synth(df: pd.DataFrame, entity: str, time: str, y: str, treated, start,
          donors: list | None = None, predictors: list | None = None,
          predictor_period: tuple | None = None, outcome_lags: list | None = None,
          fit_period: tuple | None = None, v_method: str | None = None,
          placebos: bool = True, leave_one_out: bool = True, in_time_start=None,
          rmspe_cutoff: float | None = 5.0, placebo_v: str = "fixed") -> SynthOutput:
    """Synthetic control (Abadie, Diamond & Hainmueller 2010).

    predictors: column names averaged over `predictor_period` (default: all pre-treatment
      periods), or (column, first, last) tuples with their own averaging window.
    outcome_lags: pre-treatment periods whose outcome values are also predictors.
    With neither, the predictors are the outcome in every pre-treatment period (and V is
    equal weights, so W simply minimises the pre-treatment RMSPE).
    v_method: "nested" (default when predictors are given): V chosen to minimise the
      pre-treatment outcome MSPE over `fit_period` (Nelder-Mead from equal and
      regression-based starting values, as R's Synth); "regression"; "equal".
    Predictors are scaled by their standard deviation across units before weighting.
    Inference: in-space placebos (each donor treated in turn, same specification), the
    post/pre RMSPE ratio rank and permutation p-value (also after dropping placebos whose
    pre-RMSPE exceeds `rmspe_cutoff` × the treated unit's), leave-one-out paths for donors
    with positive weight, and an in-time placebo with treatment moved to `in_time_start`.
    With nested V, placebo_v="fixed" (default, fast) re-uses the treated unit's V for the
    placebo and leave-one-out fits (only W is re-optimised); placebo_v="reoptimise" runs a
    lighter nested search for each of them (slower, closer to ADH 2010).
    """
    for c in (entity, time, y):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found.")
    d = df.copy()
    d = _numeric(d, [time, y])
    if d.duplicated([entity, time]).any():
        raise ValueError("Each unit must appear once per period (duplicate unit-period rows).")
    units = list(pd.unique(d[entity].dropna()))
    if treated not in units:
        raise ValueError(f"The treated unit '{treated}' is not in the '{entity}' column.")
    periods = np.sort(d[time].dropna().unique())
    pre = [t for t in periods if t < start]
    post = [t for t in periods if t >= start]
    if len(pre) < 2:
        raise ValueError("Need at least two pre-treatment periods before the treatment start.")
    if not post:
        raise ValueError("No periods at or after the treatment start.")
    donors = [u for u in (donors if donors is not None else units) if u != treated]
    if len(donors) < 2:
        raise ValueError("The donor pool needs at least two units.")
    pred_cols = [p[0] if isinstance(p, (tuple, list)) else p for p in (predictors or [])]
    for c in pred_cols:
        if c not in d.columns:
            raise ValueError(f"Predictor '{c}' not found.")
    d = _numeric(d, list(dict.fromkeys(pred_cols)))
    wide = {v: d.pivot(index=time, columns=entity, values=v).reindex(periods)
            for v in dict.fromkeys([y, *pred_cols])}
    Y = wide[y]
    if Y[treated].isna().any():
        raise ValueError("The treated unit has missing outcome values; synthetic control needs "
                         "the outcome in every period.")
    bad = [u for u in donors if u not in Y.columns or Y[u].isna().any()]
    donors = [u for u in donors if u not in bad]
    fit_periods = [t for t in pre if fit_period is None or fit_period[0] <= t <= fit_period[1]]
    if not fit_periods:
        raise ValueError("The fit period contains no pre-treatment periods.")
    window = [t for t in pre if predictor_period is None
              or predictor_period[0] <= t <= predictor_period[1]]
    if not window:
        raise ValueError("The predictor averaging period contains no pre-treatment periods.")
    specs = _parse_predictors(predictors, pre, window)
    for t in outcome_lags or []:
        if t not in pre:
            raise ValueError(f"Outcome lag {t} is not a pre-treatment period.")
        specs.append((f"{y} ({t:g})", y, [t]))
    if not specs:
        specs = [(f"{y} ({t:g})", y, [t]) for t in fit_periods]
        v_method = v_method or "equal"
    v_method = v_method or "nested"
    if v_method not in SYNTH_V:
        raise ValueError("V method must be one of: " + ", ".join(SYNTH_V))
    if placebo_v not in ("fixed", "reoptimise"):
        raise ValueError("placebo_v must be 'fixed' or 'reoptimise'.")
    # donors with a predictor missing over its whole window cannot be used
    Xchk = _synth_matrices(wide, [treated, *donors], specs)
    if not np.isfinite(Xchk[:, 0]).all():
        miss = [specs[i][0] for i in np.flatnonzero(~np.isfinite(Xchk[:, 0]))]
        raise ValueError("The treated unit has no data for predictor(s): " + ", ".join(miss))
    nofit = [donors[j] for j in range(len(donors)) if not np.isfinite(Xchk[:, j + 1]).all()]
    bad += nofit
    donors = [u for u in donors if u not in nofit]
    if len(donors) < 2:
        raise ValueError("Fewer than two donors have complete outcome and predictor data.")

    allp = list(periods)
    w, v, X, pt, ps = _fit_one(wide, y, treated, donors, specs, fit_periods, allp, v_method)
    gap = pt - ps
    pre_m = np.array([t < start for t in allp])
    pre_r, post_r = _rmspe(gap, pre_m), _rmspe(gap, ~pre_m)
    weights = (pd.DataFrame({"Unit": donors, "Weight": w})
               .sort_values("Weight", ascending=False).reset_index(drop=True))
    Xs_syn = X[:, 1:] @ w
    balance = pd.DataFrame({"Treated": X[:, 0], "Synthetic": Xs_syn,
                            "Donor mean": np.nanmean(X[:, 1:], axis=1), "V weight": v},
                           index=[s[0] for s in specs])
    balance.index.name = "Predictor"
    path = pd.DataFrame({time: allp, "Treated": pt, "Synthetic": ps, "Gap": gap})
    vser = pd.Series(v, index=balance.index, name="V weight")
    vfix = v if (v_method == "nested" and placebo_v == "fixed") else None

    tests = []
    ptab = pgaps = loo = intime = None
    if placebos:
        rows = [{"Unit": treated, "Treated unit": True, "Pre-RMSPE": pre_r,
                 "Post-RMSPE": post_r}]
        gaps = [pd.DataFrame({"unit": treated, time: allp, "gap": gap})]
        for u in donors:
            others = [o for o in donors if o != u]
            try:
                _, _, _, qt, qs = _fit_one(wide, y, u, others, specs, fit_periods, allp,
                                           v_method, "light", vfix)
            except Exception:
                continue
            g = qt - qs
            rows.append({"Unit": u, "Treated unit": False, "Pre-RMSPE": _rmspe(g, pre_m),
                         "Post-RMSPE": _rmspe(g, ~pre_m)})
            gaps.append(pd.DataFrame({"unit": u, time: allp, "gap": g}))
        ptab = pd.DataFrame(rows)
        ptab["Post/pre RMSPE ratio"] = ptab["Post-RMSPE"] / ptab["Pre-RMSPE"]
        ptab = ptab.sort_values("Post/pre RMSPE ratio", ascending=False).reset_index(drop=True)
        ptab["Rank"] = np.arange(1, len(ptab) + 1)
        if rmspe_cutoff:
            ptab["Kept (pre-RMSPE filter)"] = ptab["Pre-RMSPE"] <= rmspe_cutoff * pre_r + 1e-12
        pgaps = pd.concat(gaps, ignore_index=True)
        ratio = post_r / pre_r
        n = len(ptab)
        rank = int((ptab["Post/pre RMSPE ratio"] >= ratio - 1e-12).sum())
        tests.append(_test_row("Permutation test: post/pre RMSPE ratio (all placebos)", ratio,
                               rank / n, "the intervention had no effect (the treated unit's "
                               "ratio is a random draw from the placebo distribution)",
                               f"rank {rank} of {n}"))
        if rmspe_cutoff:
            kept = ptab[ptab["Kept (pre-RMSPE filter)"]]
            rk = int((kept["Post/pre RMSPE ratio"] >= ratio - 1e-12).sum())
            tests.append(_test_row(f"Permutation test (placebos with pre-RMSPE ≤ "
                                   f"{rmspe_cutoff:g}× treated)", ratio, rk / len(kept),
                                   "the intervention had no effect", f"rank {rk} of {len(kept)}"))
        # post-period gap test: share of placebos with a larger mean |gap| after treatment
        post_abs = pgaps[pgaps[time] >= start].groupby("unit")["gap"].apply(
            lambda g: np.mean(np.abs(g)))
        own = post_abs[treated]
        rk2 = int((post_abs >= own - 1e-12).sum())
        tests.append(_test_row("Permutation test: mean |post-treatment gap|", own,
                               rk2 / len(post_abs), "the intervention had no effect",
                               f"rank {rk2} of {len(post_abs)}"))
    if leave_one_out:
        parts = []
        for u in weights.loc[weights["Weight"] > 1e-3, "Unit"]:
            others = [o for o in donors if o != u]
            if len(others) < 2:
                continue
            _, _, _, _, qs = _fit_one(wide, y, treated, others, specs, fit_periods, allp,
                                      v_method, "light", vfix)
            parts.append(pd.DataFrame({"dropped": u, time: allp, "Synthetic": qs,
                                       "Gap": pt - qs}))
        loo = pd.concat(parts, ignore_index=True) if parts else None
    if in_time_start is not None:
        if not (allp[0] < in_time_start < start):
            raise ValueError("The in-time placebo start must fall inside the pre-treatment period.")
        pre2 = [t for t in pre if t < in_time_start]
        if len(pre2) < 2:
            raise ValueError("The in-time placebo needs at least two periods before its fake start.")
        specs2 = []
        for label, var, per in specs:
            per2 = [t for t in per if t < in_time_start]
            if per2:
                specs2.append((label, var, per2))
        if not specs2:
            specs2 = [(f"{y} ({t:g})", y, [t]) for t in pre2]
        fit2 = [t for t in fit_periods if t < in_time_start] or pre2
        _, _, _, qt, qs = _fit_one(wide, y, treated, donors, specs2, fit2, allp, v_method,
                                   "light")
        intime = pd.DataFrame({time: allp, "Treated": qt, "Synthetic": qs, "Gap": qt - qs})
        intime.attrs["fake_start"] = in_time_start

    s = {"Treated unit": str(treated), "Treatment start": start,
         "Donor units used": len(donors),
         "Donors with positive weight (> 0.001)": int((w > 1e-3).sum()),
         "Pre-treatment periods": len(pre), "Post-treatment periods": len(post),
         "Pre-treatment RMSPE": pre_r, "Post-treatment RMSPE": post_r,
         "Post/pre RMSPE ratio": post_r / pre_r if pre_r > 0 else np.nan,
         "Average post-treatment gap": float(np.mean(gap[~pre_m])),
         "Predictor weights (V)": SYNTH_V[v_method],
         "Placebo / leave-one-out V": ("treated unit's V re-used" if vfix is not None
                                       else "re-estimated for each fit")}
    if bad:
        s["Donors dropped (missing data)"] = ", ".join(map(str, bad))
    tests = pd.DataFrame(tests, columns=["Test", "Statistic", "p-value", "df",
                                         "Null hypothesis", "Reject H0 at 5%?"])
    keep_cols = list(dict.fromkeys([entity, time, y, *pred_cols]))
    data = d[d[entity].isin([treated, *donors])][keep_cols]
    return SynthOutput(weights, balance, path, pd.DataFrame({"Value": pd.Series(s, dtype=object)}),
                       tests, pgaps, ptab, loo, intime, vser, treated, start, pre_r, post_r, data)


# =====================================================================================
# Staggered difference-in-differences
# =====================================================================================

def _cohorts(df, entity, time, y, treat_col=None, first_treat=None, extra=None):
    """Panel with a cohort column `_G` (first treated period; 0 = never treated)."""
    extra = list(extra or [])
    if (treat_col is None) == (first_treat is None):
        raise ValueError("Give either a 0/1 treatment column or a first-treatment-period column "
                         "(one of them, not both).")
    cols = [entity, time, y, *extra] + [c for c in (treat_col, first_treat) if c]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError("Column(s) not found: " + ", ".join(missing))
    d = df[list(dict.fromkeys(cols))].copy()
    d = _numeric(d, [time])
    d = d.dropna(subset=[entity, time])
    if d.duplicated([entity, time]).any():
        raise ValueError("Each unit must appear once per period (duplicate unit-period rows).")
    periods = np.sort(d[time].unique())
    if treat_col:
        on = pd.to_numeric(d[treat_col], errors="coerce").fillna(0) > 0
        d = d.sort_values([entity, time])
        # absorbing: once treated, stays treated
        cum = on.groupby(d[entity]).cummax()
        if (cum & ~on).any():
            raise ValueError("The treatment must be absorbing (once a unit is treated it stays "
                             "treated). Some units switch back to 0.")
        first = d[on].groupby(entity)[time].min()
        d["_G"] = d[entity].map(first).fillna(0).astype(float)
    else:
        g = pd.to_numeric(d[first_treat], errors="coerce").fillna(0)
        if (g.groupby(d[entity]).nunique() > 1).any():
            raise ValueError(f"'{first_treat}' must be constant within each unit.")
        d["_G"] = g.astype(float)
    d.loc[d["_G"] > periods.max(), "_G"] = 0.0   # treated after the sample ends: never treated
    if (d["_G"] == 0).all():
        raise ValueError("No unit is ever treated.")
    return d, periods


def _balance(d, entity, time, y, periods, extra=()):
    """Keep units observed (with y and covariates) in every period."""
    ok = d.dropna(subset=[y, *extra])
    cnt = ok.groupby(entity)[time].nunique()
    full = cnt[cnt == len(periods)].index
    dropped = int(d[entity].nunique() - len(full))
    return ok[ok[entity].isin(full)].copy(), dropped


@dataclass
class CSOutput:
    att_gt: pd.DataFrame        # group-time ATTs
    overall: pd.DataFrame       # coefficient table of the summary parameters
    event: pd.DataFrame         # dynamic (event-time) aggregation
    by_group: pd.DataFrame
    by_time: pd.DataFrame
    tests: pd.DataFrame
    stats: pd.DataFrame
    control: str = "never"
    base_period: str = "varying"
    method: str = "none"
    data: pd.DataFrame = field(repr=False, default=None)


def _did_cell(dy, D, X, method):
    """2x2 panel DiD on a sub-sample: returns (att, influence function on that sub-sample,
    scaled so att - ATT ≈ mean(inf))."""
    n = len(dy)
    pT = D.mean()
    if method == "none" or X is None:
        mu1 = dy[D == 1].mean()
        mu0 = dy[D == 0].mean()
        inf = D * (dy - mu1) / pT - (1 - D) * (dy - mu0) / (1 - pT)
        return mu1 - mu0, inf
    Xi = np.column_stack([np.ones(n), X])
    C = 1 - D
    XtWX = (Xi * C[:, None]).T @ Xi
    beta = np.linalg.lstsq(XtWX, (Xi * C[:, None]).T @ dy, rcond=None)[0]
    out = Xi @ beta
    XpXinv = np.linalg.pinv(XtWX / n)
    lin_ols = (C * (dy - out))[:, None] * Xi @ XpXinv
    if method == "reg":
        eta_t = np.mean(D * dy) / pT
        eta_c = np.mean(D * out) / pT
        inf_t = (D * dy - D * eta_t) / pT
        M1 = np.mean(D[:, None] * Xi, axis=0)
        inf_c = (D * out - D * eta_c + lin_ols @ M1) / pT
        return eta_t - eta_c, inf_t - inf_c
    # doubly robust (Sant'Anna & Zhao 2020, drdid_panel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import statsmodels.api as sm
        lg = sm.GLM(D, Xi, family=sm.families.Binomial()).fit()
    ps = np.minimum(lg.fittedvalues if isinstance(lg.fittedvalues, np.ndarray)
                    else np.asarray(lg.fittedvalues), 1 - 1e-6)
    trim = np.where(D == 1, True, ps < 0.995).astype(float)
    w_t = trim * D
    w_c = trim * ps * C / (1 - ps)
    res = dy - out
    eta_t = np.mean(w_t * res) / np.mean(w_t)
    eta_c = np.mean(w_c * res) / np.mean(w_c)
    W = ps * (1 - ps)
    H = np.linalg.pinv((Xi * W[:, None]).T @ Xi / n)
    lin_ps = ((D - ps)[:, None] * Xi) @ H
    inf_t1 = w_t * res - w_t * eta_t
    M1 = np.mean(w_t[:, None] * Xi, axis=0)
    inf_t = (inf_t1 - lin_ols @ M1) / np.mean(w_t)
    inf_c1 = w_c * res - w_c * eta_c
    M2 = np.mean((w_c * (res - eta_c))[:, None] * Xi, axis=0)
    M3 = np.mean(w_c[:, None] * Xi, axis=0)
    inf_c = (inf_c1 + lin_ps @ M2 - lin_ols @ M3) / np.mean(w_c)
    return eta_t - eta_c, inf_t - inf_c


def _agg(att, psi, keep, pg_cells, G, glist_cells, n):
    """Weighted average of cells `keep` with weights ∝ P(G = g); its influence function
    includes the estimation of the weights (as in R's did::aggte)."""
    keep = np.asarray(keep)
    pgk = pg_cells[keep]
    S = pgk.sum()
    w = pgk / S
    theta = float(att[keep] @ w)
    ind = np.column_stack([(G == g).astype(float) for g in glist_cells[keep]])
    if1 = (ind - pgk) / S
    if2 = np.outer((ind - pgk).sum(axis=1), pgk / S ** 2)
    wif = if1 - if2
    inf = psi[:, keep] @ w + wif @ att[keep]
    return theta, inf


def _se(inf, n):
    return float(np.sqrt(np.sum(inf ** 2)) / n)


def callaway_santanna(df: pd.DataFrame, entity: str, time: str, y: str,
                      treat_col: str | None = None, first_treat: str | None = None,
                      control: str = "never", base_period: str = "varying",
                      covariates: list[str] | None = None, method: str | None = None,
                      bootstrap: int = 0, seed: int = 0, level: float = 0.95) -> CSOutput:
    """Callaway & Sant'Anna (2021) staggered difference-in-differences (balanced panel).

    ATT(g,t) for each treatment cohort g and period t, comparing the change in the outcome
    since the base period with the change for the comparison group: never-treated units
    (control="never") or never- plus not-yet-treated units (control="notyet": first treated
    after both t and the base period). base_period="varying" uses g-1 for post-treatment
    cells and t-1 for pre-treatment cells (R did's default); "universal" uses g-1 for all.
    covariates (taken at the base period) with method "reg" (outcome regression) or "dr"
    (doubly robust, Sant'Anna & Zhao 2020; the default with covariates).
    Aggregations as R did::aggte: simple, dynamic (event time), group, calendar.
    Standard errors from the influence functions (clustered by unit); with bootstrap > 0 a
    Rademacher multiplier bootstrap also gives uniform (simultaneous) bands for the event study.
    """
    covariates = covariates or []
    if control not in ("never", "notyet"):
        raise ValueError("control must be 'never' or 'notyet'.")
    if base_period not in ("varying", "universal"):
        raise ValueError("base_period must be 'varying' or 'universal'.")
    method = method or ("dr" if covariates else "none")
    if method not in ("none", "reg", "dr"):
        raise ValueError("method must be 'reg' (outcome regression) or 'dr' (doubly robust).")
    if method != "none" and not covariates:
        raise ValueError("Outcome-regression and doubly-robust estimation need covariates.")
    d, periods = _cohorts(df, entity, time, y, treat_col, first_treat, covariates)
    d = _numeric(d, [y, *covariates])
    always = d.loc[(d["_G"] > 0) & (d["_G"] <= periods.min()), entity].unique()
    d = d[~d[entity].isin(always)]
    d, dropped = _balance(d, entity, time, y, periods, covariates)
    if d.empty:
        raise ValueError("No unit is observed in every period. Callaway-Sant'Anna here needs a "
                         "balanced panel.")
    Yw = d.pivot(index=entity, columns=time, values=y).reindex(columns=periods)
    G = d.groupby(entity)["_G"].first().reindex(Yw.index).to_numpy(float)
    Xw = {c: d.pivot(index=entity, columns=time, values=c).reindex(index=Yw.index,
                                                                    columns=periods)
          for c in covariates}
    n = len(G)
    glist = np.sort(np.unique(G[G > 0]))
    if len(glist) == 0:
        raise ValueError("No treated cohort left after dropping units treated in the first period.")
    if control == "never" and not (G == 0).any():
        raise ValueError("There are no never-treated units; use control='notyet' (not-yet-treated "
                         "units as the comparison group).")
    T = list(periods)
    Ymat = Yw.to_numpy(float)
    pg = {g: float(np.mean(G == g)) for g in glist}
    cells = []
    for g in glist:
        prev = [t for t in T if t < g]
        if not prev:
            continue
        gbase = prev[-1]
        for j, t in enumerate(T):
            if base_period == "varying":
                if t >= g:
                    base = gbase
                else:
                    if j == 0:
                        continue
                    base = T[j - 1]
            else:
                if t == gbase:
                    cells.append(dict(g=g, t=t, base=gbase, att=0.0, psi=np.zeros(n), nT=0,
                                      nC=0, ref=True))
                    continue
                base = gbase
            D = (G == g)
            if control == "never":
                C = G == 0
            else:
                C = (G == 0) | ((G > max(t, base)) & (G != g))
            if D.sum() == 0 or C.sum() == 0:
                continue
            sub = D | C
            bi, ti = T.index(base), T.index(t)
            dy = (Ymat[:, ti] - Ymat[:, bi])[sub]
            Xs = None
            if covariates:
                Xs = np.column_stack([Xw[c].to_numpy(float)[:, bi] for c in covariates])[sub]
            try:
                att, inf = _did_cell(dy, D[sub].astype(float), Xs, method)
            except np.linalg.LinAlgError:
                continue
            psi = np.zeros(n)
            psi[sub] = inf * n / sub.sum()
            cells.append(dict(g=g, t=t, base=base, att=float(att), psi=psi, nT=int(D.sum()),
                              nC=int(C.sum()), ref=False))
    if not cells:
        raise ValueError("No group-time effect could be estimated (check the timing columns).")
    att = np.array([c["att"] for c in cells])
    psi = np.column_stack([c["psi"] for c in cells])
    cg = np.array([c["g"] for c in cells])
    ct = np.array([c["t"] for c in cells])
    ref = np.array([c["ref"] for c in cells])
    pgc = np.array([pg[g] for g in cg])
    z = stats.norm.ppf(0.5 + level / 2)
    se = np.array([_se(psi[:, k], n) if not ref[k] else np.nan for k in range(len(cells))])

    rng = np.random.default_rng(seed) if bootstrap else None
    V = rng.choice([-1.0, 1.0], size=(bootstrap, n)) if bootstrap else None

    def boot_se(infs):
        """Bootstrap SEs (IQR-based, as did) and uniform critical value for columns of infs."""
        draws = V @ infs / n
        q = (np.quantile(draws, 0.75, axis=0) - np.quantile(draws, 0.25, axis=0)) / \
            (stats.norm.ppf(0.75) - stats.norm.ppf(0.25))
        q = np.where(q > 0, q, np.nan)
        tmax = np.nanmax(np.abs(draws) / q, axis=1)
        return q, float(np.quantile(tmax, level))

    def table(names, thetas, infs, uniform=False):
        thetas = np.asarray(thetas, float)
        ses = np.array([_se(infs[:, k], n) for k in range(infs.shape[1])])
        ses = np.where(ses > 0, ses, np.nan)
        zs = thetas / ses
        ps = 2 * stats.norm.sf(np.abs(zs))
        out = pd.DataFrame({"ATT": thetas, "Std. error": ses, "z": zs, "p-value": ps,
                            "CI low": thetas - z * ses, "CI high": thetas + z * ses},
                           index=names)
        if bootstrap and uniform:
            bse, crit = boot_se(infs)
            out["Bootstrap s.e."] = bse
            out["Band low"] = thetas - crit * bse
            out["Band high"] = thetas + crit * bse
            out.attrs["uniform_critical_value"] = crit
        out[""] = [stars(p) for p in ps]
        return out

    att_gt = pd.DataFrame({"Group": cg, "Time": ct, "Event time": ct - cg,
                           "Base period": [c["base"] for c in cells], "ATT": att,
                           "Std. error": se})
    att_gt["z"] = att_gt["ATT"] / att_gt["Std. error"]
    att_gt["p-value"] = 2 * stats.norm.sf(np.abs(att_gt["z"]))
    att_gt["CI low"] = att_gt["ATT"] - z * att_gt["Std. error"]
    att_gt["CI high"] = att_gt["ATT"] + z * att_gt["Std. error"]
    att_gt["Treated units"] = [c["nT"] for c in cells]
    att_gt["Control units"] = [c["nC"] for c in cells]
    att_gt[""] = [stars(p) if np.isfinite(p) else "" for p in att_gt["p-value"]]
    if bootstrap:
        real = ~ref
        bse, crit = boot_se(psi[:, real])
        att_gt.loc[real, "Bootstrap s.e."] = bse
        att_gt.loc[real, "Band low"] = att[real] - crit * bse
        att_gt.loc[real, "Band high"] = att[real] + crit * bse
        att_gt.attrs["uniform_critical_value"] = crit

    post = np.flatnonzero((ct >= cg) & ~ref)
    if len(post) == 0:
        raise ValueError("No post-treatment group-time cell; nothing to aggregate.")
    th_s, if_s = _agg(att, psi, post, pgc, G, cg, n)

    # dynamic
    es = np.sort(np.unique(ct - cg))
    e_names, e_th, e_if, e_n = [], [], [], []
    for e in es:
        k = np.flatnonzero((ct - cg) == e)
        if ref[k].all():
            e_names.append(int(e)), e_th.append(0.0), e_if.append(np.zeros(n)), e_n.append(0)
            continue
        k = k[~ref[k]]
        th, inf = _agg(att, psi, k, pgc, G, cg, n)
        e_names.append(int(e)), e_th.append(th), e_if.append(inf), e_n.append(len(k))
    e_if = np.column_stack(e_if)
    event = table(e_names, e_th, e_if, uniform=True)
    event.insert(0, "Cohorts", e_n)
    event.index.name = "Event time"
    post_e = [i for i, e in enumerate(e_names) if e >= 0]
    th_d = float(np.mean([e_th[i] for i in post_e]))
    if_d = e_if[:, post_e].mean(axis=1)

    # group
    g_names, g_th, g_if = [], [], []
    for g in glist:
        k = np.flatnonzero((cg == g) & (ct >= g) & ~ref)
        if len(k) == 0:
            continue
        g_names.append(g), g_th.append(float(att[k].mean())), g_if.append(psi[:, k].mean(axis=1))
    g_if = np.column_stack(g_if)
    by_group = table([int(g) if float(g).is_integer() else g for g in g_names], g_th, g_if)
    by_group.index.name = "Group (first treated)"
    gpg = np.array([pg[g] for g in g_names])
    th_g, if_g = _agg(np.array(g_th), g_if, np.arange(len(g_names)), gpg, G,
                      np.array(g_names), n)

    # calendar
    t_names, t_th, t_if = [], [], []
    for t in T:
        k = np.flatnonzero((ct == t) & (cg <= t) & ~ref)
        if len(k) == 0:
            continue
        th, inf = _agg(att, psi, k, pgc, G, cg, n)
        t_names.append(t), t_th.append(th), t_if.append(inf)
    t_if = np.column_stack(t_if)
    by_time = table([int(t) if float(t).is_integer() else t for t in t_names], t_th, t_if)
    by_time.index.name = "Period"
    th_c, if_c = float(np.mean(t_th)), t_if.mean(axis=1)

    names = ["Simple weighted ATT", "Event-study average (e ≥ 0)", "Group-weighted ATT",
             "Calendar-time average ATT"]
    th = np.array([th_s, th_d, th_g, th_c])
    ses = np.array([_se(i, n) for i in (if_s, if_d, if_g, if_c)])
    zz = th / ses
    pv = 2 * stats.norm.sf(np.abs(zz))
    overall = coef_table(pd.Series(th, names), pd.Series(ses, names), pd.Series(zz, names),
                         pd.Series(pv, names),
                         pd.DataFrame({"l": th - z * ses, "h": th + z * ses}, index=names), "z")
    overall.index.name = "Aggregation"

    tests = []
    pre = np.flatnonzero((ct < cg) & ~ref)
    if len(pre):
        b = att[pre]
        Vc = psi[:, pre].T @ psi[:, pre] / n ** 2
        stat = float(b @ np.linalg.pinv(Vc) @ b)
        q = int(np.linalg.matrix_rank(Vc))
        tests.append(_test_row("Pre-trends Wald test (all pre-treatment ATT(g,t) = 0)", stat,
                               stats.chi2.sf(stat, q), "parallel trends hold before treatment",
                               q))
    tests = pd.DataFrame(tests, columns=["Test", "Statistic", "p-value", "df",
                                         "Null hypothesis", "Reject H0 at 5%?"])
    s = {"Units": n, "Periods": len(T), "Observations": n * len(T),
         "Treatment cohorts": len(glist), "Never-treated units": int((G == 0).sum()),
         "Comparison group": "Never treated" if control == "never" else
         "Never and not-yet treated",
         "Base period": base_period,
         "Estimator": {"none": "Unconditional (no covariates)",
                       "reg": "Outcome regression", "dr": "Doubly robust"}[method],
         "Standard errors": "Influence function, clustered by unit"
         + (f"; multiplier bootstrap ({bootstrap} draws) for bands" if bootstrap else "")}
    if len(always):
        s["Units treated in the first period (dropped)"] = int(len(always))
    if dropped:
        s["Units dropped (not observed in every period)"] = dropped
    keep = [entity, time, y, "_G", *covariates]
    data = d[keep].rename(columns={"_G": "first_treat"})
    return CSOutput(att_gt, overall, event, by_group, by_time, tests,
                    pd.DataFrame({"Value": pd.Series(s, dtype=object)}), control, base_period,
                    method, data)


# --- Goodman-Bacon decomposition ---------------------------------------------------------

@dataclass
class BaconOutput:
    comparisons: pd.DataFrame   # every 2x2: type, treated group, control group, estimate, weight
    summary: pd.DataFrame       # by comparison type: weight and weighted-average estimate
    twfe: float
    stats: pd.DataFrame
    data: pd.DataFrame = field(repr=False, default=None)


def _twfe_beta(Y: np.ndarray, Dm: np.ndarray) -> float:
    def dm(a):
        return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()
    yd, dd = dm(Y), dm(Dm)
    return float((yd * dd).sum() / (dd * dd).sum())


def bacon(df: pd.DataFrame, entity: str, time: str, y: str, treat_col: str | None = None,
          first_treat: str | None = None) -> BaconOutput:
    """Goodman-Bacon (2021) decomposition of the two-way fixed-effects DiD coefficient into
    all 2x2 comparisons between timing groups (treated vs never treated, earlier vs later
    treated with the later group as control, later vs earlier treated with the already
    treated earlier group as control), with weights that sum to one. Balanced panel only."""
    d, periods = _cohorts(df, entity, time, y, treat_col, first_treat)
    d = _numeric(d, [y])
    d = d.dropna(subset=[y])
    cnt = d.groupby(entity)[time].nunique()
    if (cnt != len(periods)).any():
        raise ValueError("The Goodman-Bacon decomposition needs a balanced panel: "
                         f"{int((cnt != len(periods)).sum())} unit(s) are missing the outcome "
                         "in some period.")
    Yw = d.pivot(index=entity, columns=time, values=y).reindex(columns=periods)
    G = d.groupby(entity)["_G"].first().reindex(Yw.index).to_numpy(float)
    T = np.asarray(periods, float)
    Ymat = Yw.to_numpy(float)
    Dm = ((G[:, None] > 0) & (T[None, :] >= G[:, None])).astype(float)
    if Dm.std() == 0:
        raise ValueError("The treatment does not vary.")
    beta = _twfe_beta(Ymat, Dm)
    groups = np.unique(G)
    nT = len(T)
    info = {}
    for g in groups:
        m = G == g
        dbar = 0.0 if g == 0 else float((T >= g).mean())
        info[g] = dict(n=m.mean(), D=dbar, y=Ymat[m].mean(axis=0))
    rows = []

    def dd(yt, yc, pre, post):
        return (yt[post].mean() - yt[pre].mean()) - (yc[post].mean() - yc[pre].mean())

    for k in groups:
        for l in groups:
            ik, il = info[k], info[l]
            if not (ik["D"] > il["D"]):
                continue
            nk, nl = ik["n"], il["n"]
            nkl = nk / (nk + nl)
            Dk, Dl = ik["D"], il["D"]
            # k treated earlier (or always), l later (or never)
            if Dk < 1:   # early-vs-late (or treated-vs-never): window before l is treated
                win = (T < l) if l > 0 else np.ones(nT, bool)
                pre, post = win & (T < k), win & (T >= k)
                if pre.any() and post.any():
                    s = ((nk + nl) * (1 - Dl)) ** 2 * nkl * (1 - nkl) * \
                        ((Dk - Dl) / (1 - Dl)) * ((1 - Dk) / (1 - Dl))
                    typ = "Treated vs never treated" if l == 0 else \
                        "Earlier vs later treated (later as control)"
                    rows.append(dict(Type=typ, Treated=k, Control="Never" if l == 0 else l,
                                     Estimate=dd(ik["y"], il["y"], pre, post), raw=s))
            if l > 0 and Dl > 0:   # late-vs-early: window after k is treated
                win = T >= k
                pre, post = win & (T < l), win & (T >= l)
                if pre.any() and post.any():
                    s = ((nk + nl) * Dk) ** 2 * nkl * (1 - nkl) * (Dl / Dk) * ((Dk - Dl) / Dk)
                    typ = "Later treated vs always treated" if Dk == 1 else \
                        "Later vs earlier treated (earlier as control)"
                    rows.append(dict(Type=typ, Treated=l,
                                     Control="Always" if Dk == 1 else k,
                                     Estimate=dd(il["y"], ik["y"], pre, post), raw=s))
    comp = pd.DataFrame(rows)
    if comp.empty:
        raise ValueError("No 2x2 comparison is available (need variation in treatment timing or "
                         "a never-treated group).")
    comp["Weight"] = comp["raw"] / comp["raw"].sum()
    comp = comp.drop(columns="raw")
    comp = comp.rename(columns={"Treated": "Treated group", "Control": "Control group"})
    comp = comp[["Type", "Treated group", "Control group", "Estimate", "Weight"]]
    summ = comp.groupby("Type").apply(
        lambda q: pd.Series({"Weight": q["Weight"].sum(),
                             "Average estimate": (q["Estimate"] * q["Weight"]).sum()
                             / q["Weight"].sum(),
                             "Comparisons": len(q)}), include_groups=False)
    recon = float((comp["Estimate"] * comp["Weight"]).sum())
    s = {"TWFE estimate": beta, "Weighted sum of 2x2 estimates": recon,
         "Difference": beta - recon, "Units": len(G), "Periods": nT,
         "Timing groups": int((groups > 0).sum()),
         "Never-treated units": int((G == 0).sum()),
         "Share of weight on 'forbidden' comparisons (already-treated as control)":
             float(comp.loc[comp["Type"].str.startswith(("Later vs", "Later treated")),
                            "Weight"].sum())}
    data = d[[entity, time, y, "_G"]].rename(columns={"_G": "first_treat"})
    return BaconOutput(comp.sort_values("Weight", ascending=False).reset_index(drop=True),
                       summ, beta, pd.DataFrame({"Value": pd.Series(s, dtype=object)}), data)


# --- Sun & Abraham interaction-weighted event study ------------------------------------

@dataclass
class SAOutput:
    event: pd.DataFrame          # IW estimate by relative period
    cohort: pd.DataFrame         # cohort × relative-period coefficients and their weights
    stats: pd.DataFrame
    tests: pd.DataFrame
    control: str = "never"
    data: pd.DataFrame = field(repr=False, default=None)


def _absorb(M: pd.DataFrame, a, b, tol: float = 1e-11, maxit: int = 2000) -> pd.DataFrame:
    """Remove unit and period means (alternating projections; exact in one pass when balanced)."""
    M = M.astype(float)
    for _ in range(maxit):
        old = M
        M = M - M.groupby(a).transform("mean")
        M = M - M.groupby(b).transform("mean")
        if float(np.abs(M - old).to_numpy().max()) < tol:
            break
    return M


def _twfe_cluster(d, entity, time, y, cols, Xdf):
    """OLS with unit and period fixed effects; CR1 errors clustered by unit with reghdfe's
    small-sample factor (N-1)/(N-K) * G/(G-1), K = regressors + number of periods."""
    a, b = d[entity].to_numpy(), d[time].to_numpy()
    A = _absorb(pd.concat([d[[y]], Xdf], axis=1), a, b)
    yv = A[y].to_numpy()
    Xv = A[cols].to_numpy()
    keep = np.abs(Xv).sum(axis=0) > 1e-9
    cols = [c for c, k in zip(cols, keep) if k]
    Xv = Xv[:, keep]
    XtXi = np.linalg.pinv(Xv.T @ Xv)
    beta = XtXi @ Xv.T @ yv
    e = yv - Xv @ beta
    codes = pd.factorize(d[entity])[0]
    G = codes.max() + 1
    Sc = np.zeros((G, Xv.shape[1]))
    np.add.at(Sc, codes, Xv * e[:, None])
    N, K = len(yv), Xv.shape[1] + len(np.unique(b))
    V = XtXi @ (Sc.T @ Sc) @ XtXi * (N - 1) / (N - K) * G / (G - 1)
    r2 = 1 - float(e @ e) / float(yv @ yv) if float(yv @ yv) > 0 else np.nan
    return (pd.Series(beta, index=cols), pd.DataFrame(V, index=cols, columns=cols), r2)


def sun_abraham(df: pd.DataFrame, entity: str, time: str, y: str,
                treat_col: str | None = None, first_treat: str | None = None,
                control: str = "never", covariates: list[str] | None = None,
                level: float = 0.95) -> SAOutput:
    """Sun & Abraham (2021) interaction-weighted event study.

    Regress y on unit and period fixed effects and cohort × relative-period indicators
    (every relative period except -1), with never-treated units (control="never") or the
    last-treated cohort (control="last"; periods from its treatment onward are dropped) as
    the control cohort. Each relative-period effect is the average of the cohort-specific
    coefficients weighted by cohort shares among units observed at that relative period.
    Errors clustered by unit with reghdfe's small-sample factor and t-tests with G-1
    degrees of freedom (as Stata's eventstudyinteract). The weights are treated as fixed
    in the variance.
    """
    covariates = covariates or []
    if control not in ("never", "last"):
        raise ValueError("control must be 'never' or 'last'.")
    d, periods = _cohorts(df, entity, time, y, treat_col, first_treat, covariates)
    d = _numeric(d, [y, *covariates]).dropna(subset=[y, *covariates])
    always = d.loc[(d["_G"] > 0) & (d["_G"] <= periods.min()), entity].unique()
    d = d[~d[entity].isin(always)].copy()
    cohorts = np.sort(d.loc[d["_G"] > 0, "_G"].unique())
    if control == "never":
        if not (d["_G"] == 0).any():
            raise ValueError("There are no never-treated units; use control='last' (the "
                             "last-treated cohort as the control).")
    else:
        if len(cohorts) < 2:
            raise ValueError("Using the last-treated cohort as control needs at least two cohorts.")
        last = cohorts[-1]
        d = d[d[time] < last].copy()
        d.loc[d["_G"] == last, "_G"] = 0.0
        cohorts = cohorts[:-1]
    d["_rel"] = np.where(d["_G"] > 0, d[time] - d["_G"], np.nan)
    pairs = (d.loc[d["_G"] > 0, ["_G", "_rel"]].drop_duplicates()
             .sort_values(["_rel", "_G"]))
    pairs = pairs[pairs["_rel"] != -1]
    if pairs.empty:
        raise ValueError("No treated observations outside the reference period.")
    names = []
    X = {}
    for g, r in pairs.itertuples(index=False):
        nm = f"g{g:g}_e{r:g}"
        X[nm] = ((d["_G"] == g) & (d["_rel"] == r)).astype(float).to_numpy()
        names.append((nm, g, r))
    Xdf = pd.DataFrame(X, index=d.index)
    Xdf = pd.concat([Xdf, d[covariates].astype(float)], axis=1)
    params, Vfull, r2w = _twfe_cluster(d, entity, time, y, list(Xdf.columns), Xdf)
    nclust = d[entity].nunique()
    dfree = nclust - 1
    tcrit = stats.t.ppf(0.5 + level / 2, dfree)
    coh = []
    for nm, g, r in names:
        if nm not in params.index or not np.isfinite(Vfull.loc[nm, nm]) or Vfull.loc[nm, nm] <= 0:
            continue
        coh.append({"Cohort": g, "Relative period": r, "Coefficient": float(params[nm]),
                    "Std. error": float(np.sqrt(Vfull.loc[nm, nm])), "name": nm,
                    "Observations": int(((d["_G"] == g) & (d["_rel"] == r)).sum())})
    coh = pd.DataFrame(coh)
    coh["Weight"] = coh["Observations"] / coh.groupby("Relative period")["Observations"].transform("sum")
    rows = []
    for r, q in coh.groupby("Relative period"):
        w = q["Weight"].to_numpy()
        b = float(q["Coefficient"].to_numpy() @ w)
        Vq = Vfull.loc[q["name"], q["name"]].to_numpy()
        se = float(np.sqrt(w @ Vq @ w))
        t = b / se
        pv = 2 * stats.t.sf(abs(t), dfree)
        rows.append({"Relative period": int(r) if float(r).is_integer() else r,
                     "Estimate": b, "Std. error": se, "t": t, "p-value": pv,
                     "CI low": b - tcrit * se, "CI high": b + tcrit * se, "": stars(pv),
                     "Cohorts": len(q)})
    rows.append({"Relative period": -1, "Estimate": 0.0, "Std. error": np.nan, "t": np.nan,
                 "p-value": np.nan, "CI low": 0.0, "CI high": 0.0, "": "", "Cohorts": 0})
    event = pd.DataFrame(rows).sort_values("Relative period").set_index("Relative period")
    # joint pre-trend test on the IW leads
    tests = []
    lead_rs = [r for r in coh["Relative period"].unique() if r < -1]
    if lead_rs:
        Wm = np.zeros((len(lead_rs), len(coh)))
        for i, r in enumerate(lead_rs):
            m = (coh["Relative period"] == r).to_numpy()
            Wm[i, m] = coh.loc[m, "Weight"].to_numpy()
        bvec = Wm @ coh["Coefficient"].to_numpy()
        Vb = Wm @ Vfull.loc[coh["name"], coh["name"]].to_numpy() @ Wm.T
        stat = float(bvec @ np.linalg.pinv(Vb) @ bvec)
        qn = len(lead_rs)
        tests.append(_test_row("Joint test of pre-treatment (lead) effects", stat / qn,
                               stats.f.sf(stat / qn, qn, dfree),
                               "all pre-treatment effects are zero (parallel trends)",
                               f"F({qn}, {dfree})"))
    tests = pd.DataFrame(tests, columns=["Test", "Statistic", "p-value", "df",
                                         "Null hypothesis", "Reject H0 at 5%?"])
    cohort = coh.drop(columns="name")
    cohort["t"] = cohort["Coefficient"] / cohort["Std. error"]
    cohort["p-value"] = 2 * stats.t.sf(np.abs(cohort["t"]), dfree)
    post = event.loc[event.index >= 0]
    s = {"Observations": len(d), "Units (clusters)": nclust, "Cohorts": len(cohorts),
         "Control cohort": "Never treated" if control == "never" else "Last-treated cohort",
         "Average of post-treatment IW effects": float(post["Estimate"].mean())
         if len(post) else np.nan,
         "R-squared (within)": r2w}
    if len(always):
        s["Units treated in the first period (dropped)"] = int(len(always))
    if covariates:
        s["Covariates"] = ", ".join(covariates)
    data = d[[entity, time, y, "_G", *covariates]].rename(columns={"_G": "first_treat"})
    return SAOutput(event, cohort, pd.DataFrame({"Value": pd.Series(s, dtype=object)}), tests,
                    control, data)
