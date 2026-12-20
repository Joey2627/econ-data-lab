"""Descriptive statistics and correlations (Table 1 of most papers). No Streamlit here."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

STATS = {
    "N": "Observations", "Mean": "Mean", "SD": "Standard deviation", "Min": "Minimum",
    "P25": "25th percentile", "Median": "Median", "P75": "75th percentile", "Max": "Maximum",
    "Skewness": "Skewness", "Kurtosis": "Excess kurtosis", "CV": "Coefficient of variation",
    "JB p-value": "Jarque-Bera normality test, p-value",
}
DEFAULT_STATS = ["N", "Mean", "SD", "Min", "Median", "Max"]


def summary(df: pd.DataFrame, cols: list[str], labels: dict | None = None,
            which: list[str] | None = None) -> pd.DataFrame:
    """One row per variable, one column per statistic (all available observations)."""
    labels = labels or {}
    which = which or list(STATS)
    rows = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        n = len(s)
        r = {"N": n}
        if n:
            r.update({"Mean": s.mean(), "SD": s.std() if n > 1 else np.nan, "Min": s.min(),
                      "P25": s.quantile(.25), "Median": s.median(), "P75": s.quantile(.75),
                      "Max": s.max()})
            r["Skewness"] = float(stats.skew(s, bias=False)) if n > 2 and s.std() > 0 else np.nan
            r["Kurtosis"] = float(stats.kurtosis(s, bias=False)) if n > 3 and s.std() > 0 else np.nan
            r["CV"] = r["SD"] / abs(r["Mean"]) if r["Mean"] and n > 1 else np.nan
            r["JB p-value"] = float(stats.jarque_bera(s).pvalue) if n > 7 and s.std() > 0 else np.nan
        rows.append(r)
    t = pd.DataFrame(rows, index=[labels.get(c, c) for c in cols]).reindex(columns=which)
    t.index.name = "Variable"
    if "N" in t:
        t["N"] = t["N"].astype(int)
    return t


def by_group(df: pd.DataFrame, cols: list[str], group: str, labels: dict | None = None,
             stat: str = "mean") -> pd.DataFrame:
    """A statistic (mean, median, sd, count) of each variable, for each group."""
    labels = labels or {}
    g = df.groupby(group, observed=True)[cols]
    t = {"mean": g.mean, "median": g.median, "sd": g.std, "count": g.count,
         "min": g.min, "max": g.max}[stat]()
    return t.rename(columns=lambda c: labels.get(c, c))


def panel_decomposition(df: pd.DataFrame, entity: str, cols: list[str],
                        labels: dict | None = None) -> pd.DataFrame:
    """Overall, between and within variation, as in Stata's xtsum.

    between: the spread of unit means; within: the spread of each unit around its own
    mean (plus the grand mean, so it is on the same scale). Fixed effects use only the
    within part, so a variable with little within variation is poorly identified."""
    labels = labels or {}
    rows = []
    for c in cols:
        d = df[[entity, c]].replace([np.inf, -np.inf], np.nan).dropna()
        if d.empty:
            continue
        x, g = d[c].astype(float), d[entity]
        means = x.groupby(g).transform("mean")
        unit_means = x.groupby(g).mean()
        within = x - means + x.mean()
        counts = x.groupby(g).size()
        lab = labels.get(c, c)
        rows += [
            {"Variable": lab, "": "overall", "Mean": x.mean(), "SD": x.std(), "Min": x.min(),
             "Max": x.max(), "Observations": f"N = {len(x):,}"},
            {"Variable": "", "": "between", "Mean": np.nan, "SD": unit_means.std(),
             "Min": unit_means.min(), "Max": unit_means.max(), "Observations": f"n = {g.nunique()}"},
            {"Variable": "", "": "within", "Mean": np.nan, "SD": within.std(), "Min": within.min(),
             "Max": within.max(), "Observations": f"T-bar = {counts.mean():.1f}"},
        ]
    return pd.DataFrame(rows)


def within_share(df: pd.DataFrame, entity: str, col: str) -> float:
    """Share of the variance that is within units (0 = only differences between units)."""
    d = df[[entity, col]].dropna()
    if len(d) < 3 or d[col].var() == 0:
        return np.nan
    w = d[col] - d.groupby(entity)[col].transform("mean")
    return float(w.var() / d[col].var())


METHODS = {"pearson": "Pearson (linear)", "spearman": "Spearman (rank)",
           "kendall": "Kendall's tau (rank)"}


def correlation(df: pd.DataFrame, cols: list[str], method: str = "pearson",
                listwise: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Correlation, p-value and N matrices.

    Pairwise by default (each pair uses all rows where both are present);
    `listwise` uses only rows where every variable is present, like a regression."""
    d = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if listwise:
        d = d.dropna()
    k = len(cols)
    r = pd.DataFrame(np.eye(k), index=cols, columns=cols)
    p = pd.DataFrame(np.zeros((k, k)), index=cols, columns=cols)
    n = pd.DataFrame(np.zeros((k, k), dtype=int), index=cols, columns=cols)
    fn = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method]
    for a in cols:
        n.loc[a, a] = int(d[a].notna().sum())
    for a, b in itertools.combinations(cols, 2):
        pair = d[[a, b]].dropna()
        n.loc[a, b] = n.loc[b, a] = len(pair)
        if len(pair) < 3 or pair[a].std() == 0 or pair[b].std() == 0:
            r.loc[a, b] = r.loc[b, a] = p.loc[a, b] = p.loc[b, a] = np.nan
            continue
        res = fn(pair[a], pair[b])
        r.loc[a, b] = r.loc[b, a] = float(res[0])
        p.loc[a, b] = p.loc[b, a] = float(res[1])
    return r, p, n


def _stars(p) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def correlation_table(r: pd.DataFrame, p: pd.DataFrame, labels: dict | None = None,
                      digits: int = 2, lower: bool = True) -> pd.DataFrame:
    """Journal-style matrix: numbered rows, lower triangle, stars."""
    labels = labels or {}
    cols = list(r.columns)
    out = pd.DataFrame("", index=[f"({i + 1}) {labels.get(c, c)}" for i, c in enumerate(cols)],
                       columns=[f"({i + 1})" for i in range(len(cols))])
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if lower and j > i:
                continue
            v = r.loc[a, b]
            out.iloc[i, j] = "1" if i == j else ("" if pd.isna(v) else f"{v:.{digits}f}{_stars(p.loc[a, b])}")
    return out


def strong_pairs(r: pd.DataFrame, p: pd.DataFrame, labels: dict | None = None,
                 threshold: float = 0.8) -> list[str]:
    """Plain-language warnings for pairs that are so correlated they cause multicollinearity."""
    labels = labels or {}
    out = []
    for a, b in itertools.combinations(r.columns, 2):
        v = r.loc[a, b]
        if pd.notna(v) and abs(v) >= threshold:
            out.append(f"**{labels.get(a, a)}** and **{labels.get(b, b)}** move almost together "
                       f"(r = {v:.2f}). Using both in one regression will make their separate "
                       "effects hard to estimate (multicollinearity).")
    return out


def to_latex(t: pd.DataFrame, caption: str = "Summary statistics", digits: int = 3) -> str:
    """A booktabs table from a summary or correlation table."""
    from econlab.publish import latex_escape
    cols = list(t.columns)
    fmt = lambda v: (f"{int(v):,}" if isinstance(v, (int, np.integer)) else
                     f"{v:,.{digits}f}" if isinstance(v, (float, np.floating)) and np.isfinite(v)
                     else "" if isinstance(v, float) else latex_escape(str(v)))
    lines = [r"\begin{table}[htbp]\centering", f"\\caption{{{latex_escape(caption)}}}",
             r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             " & ".join([""] + [latex_escape(str(c)) for c in cols]) + r" \\", r"\midrule"]
    for idx, row in t.iterrows():
        lines.append(" & ".join([latex_escape(str(idx))] + [fmt(v) for v in row]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)
