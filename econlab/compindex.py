"""Composite indicators: build an index from several variables.

Follows the OECD/JRC Handbook on Constructing Composite Indicators (Nardo et al. 2008):
choose the direction of each variable, check that the variables belong together
(correlations, Cronbach's alpha, KMO, Bartlett), normalize, weight (equal, PCA, factor
analysis, entropy or your own), aggregate (arithmetic or geometric), and test how much
the result depends on those choices (rank shifts across every combination, drop one
variable at a time).

Results match Stata's `pca` (eigenvalues, eigenvectors), `factor, pf` (unrotated
principal-factor loadings), `rotate, varimax`, `alpha, std` and `estat kmo`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

NORMALIZE = {
    "zscore": "Standardize (z-scores: mean 0, SD 1)",
    "minmax": "Min-max (0 = worst, 100 = best)",
    "rank": "Percentile rank (0-100)",
}
WEIGHTS = {
    "equal": "Equal weights",
    "pca1": "PCA: first principal component",
    "pca": "PCA: components with eigenvalue > 1 (Nicoletti et al. 2000)",
    "factor": "Factor analysis (principal factors, varimax)",
    "entropy": "Entropy weights",
    "custom": "My own weights",
}
SHORT = {"zscore": "z-score", "minmax": "min-max", "rank": "rank", "equal": "equal",
         "pca1": "PCA (1st comp.)", "pca": "PCA (eigen > 1)", "factor": "factor analysis",
         "entropy": "entropy", "custom": "own weights", "arithmetic": "arithmetic",
         "geometric": "geometric"}
AGGREGATE = {
    "arithmetic": "Arithmetic mean (full compensation)",
    "geometric": "Geometric mean (limits compensation, as the HDI)",
}


# --- checks ----------------------------------------------------------------------------

def _corr(X: pd.DataFrame) -> np.ndarray:
    return np.corrcoef(X.to_numpy(float), rowvar=False)


def cronbach_alpha(X: pd.DataFrame, standardized: bool = True) -> float:
    """Cronbach's alpha. standardized=True matches Stata's `alpha, std` (from the mean
    inter-item correlation); otherwise it uses the covariances (`alpha`)."""
    k = X.shape[1]
    if k < 2:
        return np.nan
    if standardized:
        R = _corr(X)
        r = (R.sum() - k) / (k * (k - 1))
        return k * r / (1 + (k - 1) * r)
    C = np.cov(X.to_numpy(float), rowvar=False)
    return k / (k - 1) * (1 - np.trace(C) / C.sum())


def kmo(X: pd.DataFrame) -> tuple[float, pd.Series]:
    """Kaiser-Meyer-Olkin measure of sampling adequacy: overall and for each variable."""
    R = _corr(X)
    Ri = np.linalg.pinv(R)
    d = np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
    P = -Ri / d                                   # partial correlations
    np.fill_diagonal(R, 0)
    np.fill_diagonal(P, 0)
    r2, p2 = R ** 2, P ** 2
    per = r2.sum(0) / (r2.sum(0) + p2.sum(0))
    return float(r2.sum() / (r2.sum() + p2.sum())), pd.Series(per, index=X.columns)


def bartlett(X: pd.DataFrame) -> tuple[float, int, float]:
    """Bartlett's test of sphericity. H0: the correlation matrix is an identity matrix
    (the variables are unrelated, so there is nothing to summarize)."""
    n, k = X.shape
    det = np.linalg.det(_corr(X))
    chi2 = -(n - 1 - (2 * k + 5) / 6) * np.log(max(det, 1e-300))
    dfree = k * (k - 1) // 2
    return float(chi2), dfree, float(stats.chi2.sf(chi2, dfree))


def kmo_word(v: float) -> str:
    """Kaiser's (1974) labels."""
    for cut, w in ((0.9, "marvelous"), (0.8, "meritorious"), (0.7, "middling"),
                   (0.6, "mediocre"), (0.5, "miserable")):
        if v >= cut:
            return w
    return "unacceptable"


def adequacy(X: pd.DataFrame) -> pd.DataFrame:
    """Do these variables measure one thing? Cronbach's alpha, KMO and Bartlett's test."""
    a = cronbach_alpha(X)
    k, _ = kmo(X)
    chi2, dfree, p = bartlett(X)
    return pd.DataFrame([
        {"Test": "Cronbach's alpha (standardized)", "Statistic": a, "p-value": np.nan,
         "Reading": "good (≥ 0.7)" if a >= 0.7 else "acceptable (0.6-0.7)" if a >= 0.6
         else "low (< 0.6): the variables may not measure one concept"},
        {"Test": "Kaiser-Meyer-Olkin (KMO) sampling adequacy", "Statistic": k, "p-value": np.nan,
         "Reading": kmo_word(k) + (" (PCA is reasonable)" if k >= 0.6 else
                                   " (PCA weights may be unreliable)")},
        {"Test": f"Bartlett's test of sphericity (χ², df = {dfree})", "Statistic": chi2,
         "p-value": p, "Reading": "the variables are correlated" if p < 0.05 else
         "no evidence the variables are correlated"},
    ]).set_index("Test")


def item_rest(X: pd.DataFrame) -> pd.DataFrame:
    """For each variable: its correlation with the sum of the others, and alpha without it
    (as Stata's `alpha, std item`)."""
    Z = (X - X.mean()) / X.std(ddof=1)
    rows = []
    for c in X.columns:
        rest = Z.drop(columns=c)
        rows.append({"Variable": c, "Item-rest correlation": float(np.corrcoef(Z[c], rest.sum(axis=1))[0, 1]),
                     "Alpha if dropped": cronbach_alpha(X.drop(columns=c)) if X.shape[1] > 2 else np.nan})
    return pd.DataFrame(rows).set_index("Variable")


# --- PCA and factor analysis ---------------------------------------------------------------

@dataclass
class PCAResult:
    eigen: pd.DataFrame          # Component, Eigenvalue, Difference, Proportion, Cumulative
    vectors: pd.DataFrame        # eigenvectors (Stata's "components"), variables x Comp
    loadings: pd.DataFrame       # eigenvector * sqrt(eigenvalue): correlation with the component


def _orient(V: np.ndarray) -> np.ndarray:
    """Sign convention: each component's coefficients sum to a positive number."""
    s = np.sign(V.sum(0))
    s[s == 0] = 1
    return V * s


def pca(X: pd.DataFrame) -> PCAResult:
    """PCA of the correlation matrix (Stata: `pca vars`)."""
    R = _corr(X)
    val, vec = np.linalg.eigh(R)
    o = np.argsort(val)[::-1]
    val, vec = val[o], _orient(vec[:, o])
    k = len(val)
    names = [f"Comp{i + 1}" for i in range(k)]
    eig = pd.DataFrame({"Eigenvalue": val, "Difference": np.r_[-np.diff(val), np.nan],
                        "Proportion": val / k, "Cumulative": np.cumsum(val) / k}, index=names)
    eig.index.name = "Component"
    V = pd.DataFrame(vec, index=X.columns, columns=names)
    return PCAResult(eig, V, V * np.sqrt(np.clip(val, 0, None)))


def varimax(L: np.ndarray, normalize: bool = False, tol: float = 1e-14, it: int = 5000) -> np.ndarray:
    """Varimax rotation (Kaiser 1958). Stata's `rotate, varimax` default has no Kaiser
    normalization; normalize=True gives `rotate, varimax normalize`."""
    L = np.asarray(L, float)
    p, m = L.shape
    if m < 2:
        return L
    h = np.sqrt((L ** 2).sum(1)) if normalize else np.ones(p)
    A = L / h[:, None]
    T = np.eye(m)
    d = 0.0
    for _ in range(it):
        B = A @ T
        u, s, vt = np.linalg.svd(A.T @ (B ** 3 - B @ np.diag((B ** 2).sum(0)) / p))
        T = u @ vt
        d_new = s.sum()
        if abs(d_new - d) <= tol * max(d_new, 1.0):
            break
        d = d_new
    return _orient((A @ T) * h[:, None])


def principal_factors(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Principal-factor analysis (Stata `factor, pf`): eigen-decomposition of the
    correlation matrix with squared multiple correlations on the diagonal.
    Returns (eigenvalues, loadings) for the factors with positive eigenvalues."""
    R = _corr(X)
    smc = 1 - 1 / np.diag(np.linalg.pinv(R))
    Rr = R.copy()
    np.fill_diagonal(Rr, smc)
    val, vec = np.linalg.eigh(Rr)
    o = np.argsort(val)[::-1]
    val, vec = val[o], _orient(vec[:, o])
    keep = val > 1e-12
    return val, vec[:, keep] * np.sqrt(val[keep])


def _nicoletti(L: np.ndarray, explained: np.ndarray) -> np.ndarray:
    """Weights from (rotated) loadings, as Nicoletti, Scarpetta and Boylaud (2000) and the
    OECD/JRC Handbook: square the loadings, scale them to unity sum within each factor,
    give each variable to the factor where its scaled squared loading is largest, and
    weight factors by their share of the explained variance."""
    sq = L ** 2
    sq = sq / sq.sum(0)
    share = explained / explained.sum()
    best = sq.argmax(1)
    w = np.array([sq[j, best[j]] * share[best[j]] for j in range(L.shape[0])])
    return w / w.sum()


def entropy_weights(N: pd.DataFrame) -> np.ndarray:
    """Entropy weights from non-negative normalized data: variables that vary more across
    units get more weight."""
    A = N.to_numpy(float) - np.nanmin(N.to_numpy(float), 0) + 1e-12
    P = A / A.sum(0)
    e = -(P * np.log(P)).sum(0) / np.log(len(A))
    d = 1 - e
    return d / d.sum()


# --- building the index --------------------------------------------------------------------

def _orient_data(X: pd.DataFrame, invert) -> pd.DataFrame:
    X = X.astype(float).copy()
    for c in invert or ():
        if c in X:
            X[c] = -X[c]
    return X


def _scale(X: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "zscore":
        return (X - X.mean()) / X.std(ddof=1)
    if method == "minmax":
        rng = (X.max() - X.min()).replace(0, np.nan)
        return 100 * (X - X.min()) / rng
    if method == "rank":
        return 100 * (X.rank(method="average") - 1) / (X.count() - 1).replace(0, np.nan)
    raise ValueError(f"Unknown normalization: {method}")


def normalize(X: pd.DataFrame, method: str, by: pd.Series | None = None) -> pd.DataFrame:
    """Normalize every variable the same way. by: a period column, to normalize within each
    period (comparisons across units only); None pools all periods, so the index can be
    compared over time too."""
    if by is None:
        return _scale(X, method)
    return X.groupby(by.values, group_keys=False).apply(lambda g: _scale(g, method)).loc[X.index]


@dataclass
class IndexOutput:
    index: pd.Series                      # aligned with the rows used
    weights: pd.DataFrame                 # Variable, Weight (and Group)
    normalized: pd.DataFrame
    adequacy: pd.DataFrame
    items: pd.DataFrame
    corr: pd.DataFrame
    pca: PCAResult | None
    factor_loadings: pd.DataFrame | None  # rotated, for pca (retained) / factor weighting
    sub: pd.DataFrame | None              # sub-indices, when groups are given
    nobs: int
    dropped: int
    spec: dict
    notes: list[str] = field(default_factory=list)


def _weights(X: pd.DataFrame, N: pd.DataFrame, method: str, custom: dict | None):
    """Weights for the columns of X (raw, oriented) given normalized N."""
    k = X.shape[1]
    loadings, notes = None, []
    if method == "equal" or k == 1:
        w = np.full(k, 1 / k)
    elif method == "pca1":
        v = pca(X).vectors.iloc[:, 0].to_numpy()
        if (v < 0).any():
            notes.append("Some variables load negatively on the first component, so they pull the "
                         "index down; check their direction or drop them.")
        w = v / np.abs(v).sum()
    elif method == "pca":
        p = pca(X)
        ev = p.eigen["Eigenvalue"].to_numpy()
        m = max(1, int((ev > 1).sum()))
        L = varimax(p.loadings.iloc[:, :m].to_numpy())
        loadings = pd.DataFrame(L, index=X.columns, columns=[f"Comp{i + 1}" for i in range(m)])
        w = _nicoletti(L, (L ** 2).sum(0))
        notes.append(f"{m} component(s) with eigenvalue above 1 retained, varimax-rotated.")
    elif method == "factor":
        val, L0 = principal_factors(X)
        m = max(1, int((val > 1).sum())) if (val > 1).any() else 1
        L = varimax(L0[:, :m])
        loadings = pd.DataFrame(L, index=X.columns, columns=[f"Factor{i + 1}" for i in range(m)])
        w = _nicoletti(L, (L ** 2).sum(0))
        notes.append(f"{m} factor(s) retained (eigenvalue above 1), varimax-rotated.")
    elif method == "entropy":
        w = entropy_weights(normalize(X, "minmax"))
    elif method == "custom":
        custom = custom or {}
        w = np.array([float(custom.get(c, 0)) for c in X.columns])
        if w.sum() <= 0:
            raise ValueError("Give at least one positive weight.")
        w = w / w.sum()
    else:
        raise ValueError(f"Unknown weighting: {method}")
    return w, loadings, notes


def _combine(N: pd.DataFrame, w: np.ndarray, how: str) -> pd.Series:
    if how == "arithmetic":
        return pd.Series(N.to_numpy(float) @ w, index=N.index)
    if how == "geometric":
        # needs positive values: rescale each to 1-100 first (as the HDI floors values)
        P = 1 + 0.99 * normalize(N, "minmax")
        # weights scaled by their absolute sum, as in the arithmetic case, so a negative
        # PCA weight lowers the index in both (dividing by w.sum() would flip or blow it up)
        return pd.Series(np.exp(np.log(P.to_numpy(float)) @ (w / np.abs(w).sum())), index=N.index)
    raise ValueError(f"Unknown aggregation: {how}")


def build_index(df: pd.DataFrame, cols: list[str], invert=(), norm: str = "zscore",
                weighting: str = "pca1", aggregate: str = "arithmetic", custom: dict | None = None,
                groups: dict | None = None, time: str | None = None, by_period: bool = False,
                rescale: bool = True) -> IndexOutput:
    """A composite index of `cols`.

    invert:    variables where a higher value is worse (flipped before anything else).
    norm:      zscore, minmax or rank (see NORMALIZE).
    weighting: equal, pca1, pca, factor, entropy or custom (see WEIGHTS). PCA and factor
               weights come from the correlation matrix of the oriented raw data, so they
               do not depend on the normalization.
    aggregate: arithmetic or geometric.
    groups:    {sub-index name: [columns]} to build sub-indices first (each with the same
               settings), then combine the sub-indices with equal weights.
    by_period: normalize within each period of `time` instead of pooling all periods.
    rescale:   report the final index on 0-100 (min-max over the sample used).
    """
    cols = list(dict.fromkeys(cols))
    if len(cols) < 2:
        raise ValueError("Pick at least two variables.")
    if weighting in ("pca", "factor", "pca1") and len(cols) < 3:
        if weighting != "pca1":
            raise ValueError("PCA and factor weights need at least three variables.")
    missing = [c for c in cols if c not in df]
    if missing:
        raise ValueError("Not in the data: " + ", ".join(missing))
    ok = df[cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    sub_df = df.loc[ok]
    if len(sub_df) < max(10, len(cols) + 2):
        raise ValueError(f"Only {len(sub_df)} rows have all {len(cols)} variables; too few.")
    const = [c for c in cols if sub_df[c].astype(float).std() == 0]
    if const:
        raise ValueError("These variables do not vary: " + ", ".join(const))
    X = _orient_data(sub_df[cols], invert)
    by = sub_df[time] if (by_period and time) else None
    N = normalize(X, norm, by)

    spec = dict(cols=cols, invert=list(invert or []), norm=norm, weighting=weighting,
                aggregate=aggregate, custom=custom, groups=groups, time=time,
                by_period=by_period, rescale=rescale)
    notes: list[str] = []
    sub = None
    if groups:
        flat = [c for g in groups.values() for c in g]
        if sorted(flat) != sorted(cols) or len(flat) != len(set(flat)):
            raise ValueError("Every variable must be in exactly one group.")
        parts, wrows, loads = {}, [], []
        for gname, gcols in groups.items():
            gm = weighting if len(gcols) >= 3 or weighting in ("equal", "entropy", "custom", "pca1") else "equal"
            if len(gcols) == 1:
                gm = "equal"
            w, L, nt = _weights(X[gcols], N[gcols], gm, custom)
            notes += [f"{gname}: {n}" for n in nt]
            s = _combine(N[gcols], w, aggregate)
            parts[gname] = s
            share = 1 / len(groups)
            wrows += [{"Group": gname, "Variable": c, "Weight within group": wi, "Weight": wi * share}
                      for c, wi in zip(gcols, w)]
        sub = pd.DataFrame(parts)
        subn = normalize(sub, "minmax" if aggregate == "geometric" else norm, by)
        idx = _combine(subn, np.full(len(groups), 1 / len(groups)), aggregate)
        weights = pd.DataFrame(wrows).set_index("Variable")
        loadings = None
    else:
        w, loadings, notes = _weights(X, N, weighting, custom)
        idx = _combine(N, w, aggregate)
        weights = pd.DataFrame({"Weight": w}, index=pd.Index(cols, name="Variable"))
    if rescale:
        idx = 100 * (idx - idx.min()) / (idx.max() - idx.min())
    p = pca(X) if len(cols) >= 2 else None
    return IndexOutput(index=idx.rename("index"), weights=weights, normalized=N,
                       adequacy=adequacy(X), items=item_rest(X),
                       corr=pd.DataFrame(_corr(X), index=cols, columns=cols), pca=p,
                       factor_loadings=loadings, sub=sub, nobs=len(sub_df),
                       dropped=int(len(df) - len(sub_df)), spec=spec, notes=notes)


# --- robustness ----------------------------------------------------------------------------

def _ranks(s: pd.Series, entity: pd.Series | None, time: pd.Series | None) -> pd.Series:
    """Rank 1 = highest, within each period when there is one."""
    if time is not None:
        return s.groupby(time.values).rank(ascending=False, method="average")
    return s.rank(ascending=False, method="average")


def sensitivity(df: pd.DataFrame, cols: list[str], invert=(), base: dict | None = None,
                entity: str | None = None, time: str | None = None,
                norms=("zscore", "minmax", "rank"),
                weightings=("equal", "pca1", "pca", "entropy"),
                aggregates=("arithmetic", "geometric"),
                drop_one: bool = True) -> dict:
    """Rebuild the index under every combination of choices, and without each variable.

    Returns:
      variants:  one row per version: Spearman correlation with the baseline ranking, mean
                 and largest absolute rank shift.
      units:     per unit (latest period when there is a time column): baseline rank,
                 median rank, 5th and 95th percentile of its rank across versions.
      drop:      per dropped variable: Spearman correlation and mean rank shift.
    """
    base = {"norm": "zscore", "weighting": "pca1", "aggregate": "arithmetic", **(base or {})}
    b = build_index(df, cols, invert, base["norm"], base["weighting"], base["aggregate"],
                    base.get("custom"), None, time, base.get("by_period", False), False)
    rows_ix = b.index.index
    ent = df.loc[rows_ix, entity] if entity else None
    tim = df.loc[rows_ix, time] if time else None
    r0 = _ranks(b.index, ent, tim)

    def compare(s: pd.Series) -> tuple[float, float, float, pd.Series]:
        s = s.reindex(rows_ix)
        r = _ranks(s, ent, tim)
        rho = stats.spearmanr(b.index, s, nan_policy="omit").statistic
        shift = (r - r0).abs()
        return float(rho), float(shift.mean()), float(shift.max()), r

    variants, all_ranks = [], {}
    for n_, w_, a_ in itertools.product(norms, weightings, aggregates):
        if w_ in ("pca", "factor") and len(cols) < 3:
            continue
        try:
            o = build_index(df, cols, invert, n_, w_, a_, None, None, time,
                            base.get("by_period", False), False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        rho, mean_s, max_s, r = compare(o.index)
        name = f"{SHORT[n_]} · {SHORT[w_]} · {SHORT[a_]}"
        variants.append({"Version": name, "Normalization": n_, "Weights": w_, "Aggregation": a_,
                         "Spearman ρ with baseline": rho, "Mean |rank shift|": mean_s,
                         "Largest |rank shift|": max_s})
        all_ranks[name] = r
    R = pd.DataFrame(all_ranks)
    key = (ent.astype(str) if ent is not None else pd.Series(rows_ix.astype(str), index=rows_ix))
    if tim is not None:
        last = tim == tim.max()
        R, key, base_r = R[last], key[last], r0[last]
    else:
        base_r = r0
    units = pd.DataFrame({"Unit": key.values, "Baseline rank": base_r.values,
                          "Median rank": R.median(axis=1).values,
                          "Best rank (5th pct)": R.quantile(0.05, axis=1).values,
                          "Worst rank (95th pct)": R.quantile(0.95, axis=1).values})
    units = units.sort_values("Baseline rank").set_index("Unit")

    drop = []
    if drop_one and len(cols) > 2:
        for c in cols:
            rest = [x for x in cols if x != c]
            wv = base["weighting"] if len(rest) >= 3 or base["weighting"] in ("equal", "entropy", "pca1") else "equal"
            try:
                o = build_index(df.loc[rows_ix], rest, invert, base["norm"], wv, base["aggregate"],
                                None, None, time, base.get("by_period", False), False)
            except ValueError:
                continue
            rho, mean_s, max_s, _ = compare(o.index)
            drop.append({"Dropped variable": c, "Spearman ρ with baseline": rho,
                         "Mean |rank shift|": mean_s, "Largest |rank shift|": max_s})
    return {"variants": pd.DataFrame(variants).set_index("Version"),
            "units": units,
            "drop": pd.DataFrame(drop).set_index("Dropped variable") if drop else pd.DataFrame(),
            "period": None if tim is None else tim.max()}


# --- code and text -------------------------------------------------------------------------

def stata_code(spec: dict, names: dict | None = None) -> str:
    """Stata commands that reproduce the checks and the PCA / factor weights."""
    n = names or {}
    v = " ".join(n.get(c, c) for c in spec["cols"])
    lines = ["* Composite index (OECD/JRC Handbook steps)"]
    for c in spec.get("invert") or []:
        lines.append(f"replace {n.get(c, c)} = -{n.get(c, c)}   // higher is worse: flip")
    lines += [f"correlate {v}",
              f"alpha {v}, std item          // Cronbach's alpha",
              f"pca {v}                       // eigenvalues and eigenvectors",
              "estat kmo                      // Kaiser-Meyer-Olkin",
              "screeplot, yline(1)"]
    w = spec.get("weighting")
    if w == "pca1":
        lines += ["predict pc1, score             // index = first-component score"]
    elif w == "pca":
        lines += ["* keep components with eigenvalue > 1 and rotate",
                  f"pca {v}, mineigen(1)", "rotate, varimax",
                  "* weights: squared rotated loadings, scaled within component and by explained variance"]
    elif w == "factor":
        lines += [f"factor {v}, pf mineigen(1)", "rotate, varimax"]
    if spec.get("norm") == "zscore":
        lines.append(f"foreach x of varlist {v} {{\n    egen z_`x' = std(`x')\n}}")
    lines.append("* (EconLab's weights and index are in the downloaded tables)")
    return "\n".join(lines)


def r_code(spec: dict, names: dict | None = None) -> str:
    n = names or {}
    v = ", ".join(f'"{n.get(c, c)}"' for c in spec["cols"])
    lines = ["# Composite index (OECD/JRC Handbook steps)",
             "library(psych)   # alpha, KMO, cortest.bartlett, principal, fa",
             f"X <- d[, c({v})]"]
    for c in spec.get("invert") or []:
        lines.append(f'X[["{n.get(c, c)}"]] <- -X[["{n.get(c, c)}"]]   # higher is worse: flip')
    lines += ["X <- na.omit(X)",
              "psych::alpha(scale(X))          # Cronbach's alpha",
              "psych::KMO(X)",
              "psych::cortest.bartlett(cor(X), n = nrow(X))",
              "p <- prcomp(X, scale. = TRUE)   # PCA of the correlation matrix",
              "summary(p); p$rotation"]
    w = spec.get("weighting")
    if w == "pca1":
        lines.append("index <- p$x[, 1]")
    elif w == "pca":
        lines.append("pr <- psych::principal(X, nfactors = sum(p$sdev^2 > 1), rotate = 'varimax')")
    elif w == "factor":
        lines.append("fa1 <- psych::fa(X, nfactors = sum(eigen(cor(X))$values > 1), fm = 'pa', rotate = 'varimax')")
    return "\n".join(lines)


CITES = {"nardo_2008": "Nardo et al., 2008", "nicoletti_2000": "Nicoletti et al., 2000",
         "jolliffe_2002": "Jolliffe, 2002", "cronbach_1951": "Cronbach, 1951",
         "kaiser_1974": "Kaiser, 1974", "bartlett_1950": "Bartlett, 1950",
         "shannon_1948": "Shannon, 1948"}


def checks(out: IndexOutput) -> dict:
    """The headline checks, small enough to keep with the variable."""
    a = out.adequacy
    return {"alpha": float(a["Statistic"].iloc[0]), "kmo": float(a["Statistic"].iloc[1]),
            "bartlett_p": float(a["p-value"].iloc[2]), "nobs": out.nobs,
            "pc1": float(out.pca.eigen["Proportion"].iloc[0]) if out.pca is not None else None}


def describe(spec: dict, labels: dict | None = None, chk: dict | None = None,
             name: str = "the index", cite=None) -> str:
    """A methodology paragraph. cite(*keys) formats citations (default: '(Author, year)')."""
    labels = labels or {}
    cite = cite or (lambda *k: "(" + "; ".join(CITES[x] for x in k) + ")")
    nm = lambda c: labels.get(c, c)
    cols = spec["cols"]
    inv = spec.get("invert") or []
    w = spec.get("weighting")
    wtxt = {
        "equal": "equal weights",
        "pca1": "weights from the first principal component of their correlation matrix "
                + cite("jolliffe_2002"),
        "pca": "weights from the principal components with eigenvalues above one, after varimax "
               "rotation " + cite("nicoletti_2000"),
        "factor": "weights from a principal-factor analysis with varimax rotation "
                  + cite("nicoletti_2000"),
        "entropy": "entropy weights, which give more weight to indicators that vary more "
                   + cite("shannon_1948"),
        "custom": "weights chosen by the researcher",
    }[w]
    ntxt = {"zscore": "standardized to z-scores", "minmax": "rescaled to 0-100 (min-max)",
            "rank": "converted to percentile ranks"}[spec["norm"]]
    s = (f"We construct {name} from {len(cols)} indicators ({', '.join(nm(c) for c in cols)}), "
         "following the OECD/JRC Handbook on Constructing Composite Indicators "
         + cite("nardo_2008") + ". "
         + (f"Indicators where a higher value is worse ({', '.join(nm(c) for c in inv)}) are "
            "reversed. " if inv else "")
         + f"The indicators are {ntxt}"
         + (" within each period" if spec.get("by_period") else
            " over the pooled sample, so values are comparable over time") + ", and combined "
         + ("by a weighted geometric mean, which limits compensation between indicators"
            if spec["aggregate"] == "geometric" else "by a weighted arithmetic mean")
         + f" with {wtxt}.")
    if spec.get("groups"):
        s += (f" Sub-indices ({', '.join(spec['groups'])}) are built first and then combined "
              "with equal weights.")
    if chk:
        s += (f" Cronbach's alpha is {chk['alpha']:.2f} {cite('cronbach_1951')}, the "
              f"Kaiser-Meyer-Olkin measure of sampling adequacy is {chk['kmo']:.2f} "
              f"{cite('kaiser_1974')}, and Bartlett's test of sphericity "
              f"{'rejects' if chk['bartlett_p'] < 0.05 else 'does not reject'} the hypothesis that "
              f"the indicators are uncorrelated {cite('bartlett_1950')}.")
        if chk.get("pc1") is not None:
            s += f" The first principal component explains {chk['pc1']:.0%} of their variance."
    if spec.get("rescale"):
        s += " The index is rescaled to run from 0 (lowest) to 100 (highest)."
    return s
