"""Data cleaning: missing values, outliers, filtering, reshaping, duplicates, dummies.

Every operation takes a Dataset and returns (new Dataset, short description of
what changed). Nothing is modified in place, so the app can offer undo.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from econlab.data import Dataset


def _new(ds: Dataset, df: pd.DataFrame, labels: dict | None = None, time=..., entity=...) -> Dataset:
    return Dataset(df.reset_index(drop=True),
                   ds.time if time is ... else time,
                   ds.entity if entity is ... else entity,
                   dict(ds.labels if labels is None else labels), ds.source,
                   meta={c: m for c, m in ds.meta.items() if c in df.columns})


def _sorted(ds: Dataset) -> pd.DataFrame:
    order = [c for c in (ds.entity, ds.time) if c]
    return ds.df.sort_values(order) if order else ds.df


def _safe_name(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.]+", "_", str(s)).strip("_") or "x"


# --- Missing values -----------------------------------------------------------------

def missing_report(ds: Dataset) -> pd.DataFrame:
    vars_ = ds.variables()
    n = len(ds.df)
    rep = pd.DataFrame({
        "Variable": [ds.labels.get(c, c) for c in vars_],
        "Column": vars_,
        "Missing": [int(ds.df[c].isna().sum()) for c in vars_],
    })
    rep["% missing"] = 100 * rep["Missing"] / max(n, 1)
    return rep.sort_values("% missing", ascending=False).reset_index(drop=True)


def missing_matrix(ds: Dataset, cols: list[str]) -> pd.DataFrame:
    """Share of non-missing values per unit (rows) and variable (columns)."""
    if not ds.entity:
        return ds.df[cols].notna().mean().to_frame("all rows").T
    return ds.df.groupby(ds.entity)[cols].apply(lambda g: g.notna().mean())


def complete_cases(ds: Dataset, cols: list[str]) -> int:
    """Rows a regression on `cols` would keep (listwise deletion)."""
    return int(ds.df[cols].replace([np.inf, -np.inf], np.nan).notna().all(axis=1).sum()) if cols else len(ds.df)


def missing_by_period(ds: Dataset, cols: list[str]) -> pd.DataFrame:
    """% missing per period (rows) and variable (columns): shows where series start and stop."""
    if not ds.time:
        raise ValueError("Needs a time column.")
    return 100 * ds.df.groupby(ds.time)[cols].apply(lambda g: g.isna().mean())


def missing_patterns(ds: Dataset, cols: list[str], top: int = 15) -> pd.DataFrame:
    """The most common combinations of present (✓) and missing (✗) values across rows."""
    m = ds.df[cols].isna()
    key = m.apply(lambda r: "".join("0" if v else "1" for v in r), axis=1)
    counts = key.value_counts()
    rows = []
    for pat, n in counts.head(top).items():
        row = {ds.labels.get(c, c): ("✓" if ch == "1" else "✗") for c, ch in zip(cols, pat)}
        row["Rows"] = int(n)
        row["% of rows"] = 100 * n / len(ds.df)
        row["Variables missing"] = pat.count("0")
        rows.append(row)
    return pd.DataFrame(rows)


def missingness_tests(ds: Dataset, col: str, others: list[str]) -> pd.DataFrame:
    """Is missingness in `col` related to the other variables?

    Compares the mean of each other variable where `col` is missing vs present (Welch
    t-test). Big, significant gaps mean the data are not missing completely at random,
    so dropping incomplete rows can bias the results."""
    from scipy import stats as sps
    miss = ds.df[col].isna()
    rows = []
    for o in others:
        if o == col:
            continue
        a = ds.df.loc[miss, o].dropna()
        b = ds.df.loc[~miss, o].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        t = sps.ttest_ind(a, b, equal_var=False)
        rows.append({"Variable": ds.labels.get(o, o), f"Mean where {col} is missing": a.mean(),
                     f"Mean where {col} is present": b.mean(), "t": float(t.statistic),
                     "p-value": float(t.pvalue),
                     "Related to missingness?": "Yes" if t.pvalue < 0.05 else "No"})
    return pd.DataFrame(rows)


FILL_METHODS = {
    "drop": "Drop rows with any missing value in these variables",
    "interpolate": "Linear interpolation (between known values)",
    "ffill": "Carry the last value forward",
    "bfill": "Carry the next value backward",
    "mean": "Fill with the unit's mean",
    "median": "Fill with the unit's median",
    "zero": "Fill with zero",
}


def fill_missing(ds: Dataset, cols: list[str], method: str, within_unit: bool = True,
                 limit: int | None = None) -> tuple[Dataset, str]:
    """Fill or drop missing values. Within-unit methods never borrow across countries."""
    if not cols:
        raise ValueError("Pick at least one variable.")
    df = _sorted(ds).copy()
    before = int(df[cols].isna().sum().sum())
    if method == "drop":
        n0 = len(df)
        df = df.dropna(subset=cols)
        return _new(ds, df), f"Dropped {n0 - len(df):,} rows with missing values in {len(cols)} variable(s)."
    g = df.groupby(ds.entity) if (within_unit and ds.entity) else None
    for c in cols:
        s = df[c]
        if method == "interpolate":
            f = (lambda x: x.interpolate(limit=limit, limit_area="inside"))
            df[c] = g[c].transform(f) if g is not None else f(s)
        elif method == "ffill":
            df[c] = g[c].ffill(limit=limit) if g is not None else s.ffill(limit=limit)
        elif method == "bfill":
            df[c] = g[c].bfill(limit=limit) if g is not None else s.bfill(limit=limit)
        elif method in ("mean", "median"):
            fill = g[c].transform(method) if g is not None else getattr(s, method)()
            df[c] = s.fillna(fill)
        elif method == "zero":
            df[c] = s.fillna(0)
        else:
            raise ValueError(method)
    after = int(df[cols].isna().sum().sum())
    how = {"interpolate": "by linear interpolation", "ffill": "by carrying values forward",
           "bfill": "by carrying values backward", "mean": "with the mean",
           "median": "with the median", "zero": "with zero"}[method]
    return _new(ds, df), f"Filled {before - after:,} missing values {how}."


# --- Outliers -----------------------------------------------------------------------------

OUTLIER_RULES = {
    "iqr": ("IQR (Tukey fences)", 1.5,
            "Outside Q1 − k·IQR to Q3 + k·IQR. Robust; k = 1.5 is mild, 3 is extreme."),
    "z": ("z-score", 3.0, "More than k standard deviations from the mean. Assumes a roughly "
          "normal shape, and the outliers themselves inflate the SD."),
    "mad": ("Modified z-score (median and MAD)", 3.5,
            "Like the z-score but built on the median and the median absolute deviation, so the "
            "outliers do not mask themselves (Iglewicz and Hoaglin: k = 3.5)."),
    "pct": ("Percentiles", 1.0, "In the lowest or highest k percent of the values."),
    "rolling": ("Jumps over time (Hampel filter)", 3.0,
                "More than k robust SDs away from the median of the 5 surrounding periods: "
                "catches spikes and data-entry errors in a series."),
}


def outlier_mask(ds: Dataset, col: str, method: str = "iqr", k: float = 1.5,
                 within_unit: bool = False) -> pd.Series:
    """True where `col` is an outlier under the chosen rule (see OUTLIER_RULES)."""
    s = ds.df[col].astype(float)

    def flag(x: pd.Series) -> pd.Series:
        if method == "iqr":
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            return (x < q1 - k * iqr) | (x > q3 + k * iqr)
        if method == "z":
            z = (x - x.mean()) / x.std()
            return z.abs() > k
        if method == "mad":
            med = x.median()
            mad = (x - med).abs().median()
            if not mad:
                return pd.Series(False, index=x.index)
            return (0.6745 * (x - med) / mad).abs() > k
        if method == "pct":
            lo, hi = x.quantile(k / 100), x.quantile(1 - k / 100)
            return (x < lo) | (x > hi)
        if method == "rolling":
            med = x.rolling(5, center=True, min_periods=3).median()
            mad = (x - med).abs().rolling(5, center=True, min_periods=3).median()
            scale = 1.4826 * mad
            return ((x - med).abs() > k * scale) & (scale > 0)
        raise ValueError(method)

    if method == "rolling" and ds.time:
        order = [c for c in (ds.entity, ds.time) if c]
        srt = ds.df.sort_values(order)
        x = srt[col].astype(float)
        m = x.groupby(srt[ds.entity]).transform(flag) if ds.entity else flag(x)
        m = m.reindex(ds.df.index)
    elif within_unit and ds.entity:
        m = s.groupby(ds.df[ds.entity]).transform(flag)
    else:
        m = flag(s)
    return m.fillna(False).astype(bool)


def outlier_summary(ds: Dataset, cols: list[str], method: str = "iqr", k: float = 1.5,
                    within_unit: bool = False) -> pd.DataFrame:
    """Outlier counts for many variables at once, most affected first."""
    rows = []
    for c in cols:
        m = outlier_mask(ds, c, method, k, within_unit)
        n_obs = int(ds.df[c].notna().sum())
        vals = ds.df.loc[m, c]
        rows.append({"Variable": ds.labels.get(c, c), "Column": c, "Outliers": int(m.sum()),
                     "% of values": 100 * m.sum() / n_obs if n_obs else 0.0,
                     "Lowest flagged": vals.min() if len(vals) else np.nan,
                     "Highest flagged": vals.max() if len(vals) else np.nan,
                     "Median": ds.df[c].median()})
    return pd.DataFrame(rows).sort_values("% of values", ascending=False).reset_index(drop=True)


def multivariate_outliers(ds: Dataset, cols: list[str], alpha: float = 0.001) -> pd.DataFrame:
    """Rows that are unusual as a combination (Mahalanobis distance, χ² cut-off).

    A country-year can be ordinary in each variable alone but odd jointly (high growth
    with deep recession-level investment, say). Uses rows with all `cols` present."""
    from scipy import stats as sps
    if len(cols) < 2:
        raise ValueError("Pick at least two variables.")
    d = ds.df[cols].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(d) <= len(cols) + 2:
        raise ValueError("Too few complete rows for these variables.")
    x = d.values - d.values.mean(axis=0)
    inv = np.linalg.pinv(np.cov(x, rowvar=False))
    dist2 = np.einsum("ij,jk,ik->i", x, inv, x)
    p = sps.chi2.sf(dist2, len(cols))
    ids = [c for c in (ds.entity, ds.time) if c]
    out = ds.df.loc[d.index, ids + cols].copy()
    out.insert(len(ids), "Distance²", dist2)
    out.insert(len(ids) + 1, "p-value", p)
    out.insert(len(ids) + 2, "Outlier?", np.where(p < alpha, "Yes", "No"))
    return out.sort_values("Distance²", ascending=False)


def treat_outliers(ds: Dataset, col: str, action: str, method: str = "iqr", k: float = 1.5,
                   within_unit: bool = False, pct: float = 0.01) -> tuple[Dataset, str]:
    """action: flag (new 0/1 column), winsorize (clip at pct / 1−pct), missing (set to NaN), drop (rows)."""
    df = ds.df.copy()
    labels = dict(ds.labels)
    base = labels.get(col, col)
    if action == "winsorize":
        lo, hi = df[col].quantile(pct), df[col].quantile(1 - pct)
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        name = f"w_{col}"
        df[name] = df[col].clip(lo, hi)
        labels[name] = f"{base}, winsorized {100 * pct:g}%/{100 * (1 - pct):g}%"
        return _new(ds, df, labels), f"Created {name}: {n} values clipped to [{lo:.4g}, {hi:.4g}]."
    m = outlier_mask(ds, col, method, k, within_unit)
    n = int(m.sum())
    if action == "flag":
        name = f"outlier_{col}"
        df[name] = m.astype(int)
        labels[name] = f"Outlier flag: {base}"
        return _new(ds, df, labels), f"Created {name}: {n} outliers flagged."
    if action == "missing":
        df.loc[m, col] = np.nan
        return _new(ds, df, labels), f"Set {n} outliers in {base} to missing."
    if action == "drop":
        df = df[~m]
        return _new(ds, df, labels), f"Dropped {n} rows with outliers in {base}."
    raise ValueError(action)


# --- Filter, rename, convert, balance ------------------------------------------------------

def filter_rows(ds: Dataset, units=None, period: tuple | None = None, col: str | None = None,
                op: str | None = None, value=None, value2=None) -> tuple[Dataset, str]:
    df = ds.df
    n0 = len(df)
    if units and ds.entity:
        df = df[df[ds.entity].isin(units)]
    if period and ds.time:
        df = df[df[ds.time].between(*period)]
    if col and op:
        s = df[col]
        mask = {
            ">": s > value, ">=": s >= value, "<": s < value, "<=": s <= value,
            "==": s == value, "!=": s != value,
            "between": s.between(value, value2), "not missing": s.notna(), "missing": s.isna(),
        }[op]
        df = df[mask]
    return _new(ds, df), f"Kept {len(df):,} of {n0:,} rows."


def drop_columns(ds: Dataset, cols: list[str]) -> tuple[Dataset, str]:
    protected = {ds.time, ds.entity}
    cols = [c for c in cols if c not in protected]
    labels = {k: v for k, v in ds.labels.items() if k not in cols}
    return _new(ds, ds.df.drop(columns=cols), labels), f"Removed {len(cols)} column(s)."


def rename_column(ds: Dataset, old: str, new: str, label: str | None = None) -> tuple[Dataset, str]:
    new = new.strip()
    if not new:
        raise ValueError("The new name is empty.")
    if new != old and new in ds.df.columns:
        raise ValueError(f"A column called {new} already exists.")
    labels = {(new if k == old else k): v for k, v in ds.labels.items()}
    meta = {(new if k == old else k): v for k, v in ds.meta.items()}
    if label:
        labels[new] = label
    elif old in ds.labels and new != old:
        labels[new] = ds.labels[old]
    out = _new(ds, ds.df.rename(columns={old: new}), labels,
               time=new if ds.time == old else ds.time,
               entity=new if ds.entity == old else ds.entity)
    out.meta = meta
    return out, f"Renamed {old} → {new}."


def to_numeric(ds: Dataset, cols: list[str]) -> tuple[Dataset, str]:
    df = ds.df.copy()
    lost = 0
    for c in cols:
        before = df[c].notna().sum()
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip()
                              .replace({"": None, "..": None, "nan": None, "None": None}),
                              errors="coerce")
        lost += int(before - df[c].notna().sum())
    return _new(ds, df), (f"Converted {len(cols)} column(s) to numbers"
                          + (f"; {lost} values could not be read and became missing." if lost else "."))


def balance_panel(ds: Dataset, cols: list[str] | None = None) -> tuple[Dataset, str]:
    """Keep only units observed in every period (with all `cols` present)."""
    if not (ds.entity and ds.time):
        raise ValueError("Balancing needs a unit and a time column.")
    df = ds.df.dropna(subset=cols) if cols else ds.df
    periods = df[ds.time].nunique()
    counts = df.groupby(ds.entity)[ds.time].nunique()
    keep = counts[counts == periods].index
    out = df[df[ds.entity].isin(keep)]
    dropped = ds.df[ds.entity].nunique() - len(keep)
    if out.empty:
        raise ValueError("No unit is observed in every period. Narrow the period first "
                         "(Filter rows), then balance.")
    return _new(ds, out), (f"Balanced panel: kept {len(keep)} units × {periods} periods; "
                           f"dropped {dropped} units with gaps.")


# --- Reshape -------------------------------------------------------------------------------

def wide_to_long(df: pd.DataFrame, id_cols: list[str], value_name: str = "value",
                 period_name: str = "year") -> pd.DataFrame:
    """Columns like 1990, 1991, ... become rows (World Bank / Excel layout → tidy)."""
    long = df.melt(id_vars=id_cols, var_name=period_name, value_name=value_name)
    yr = pd.to_numeric(long[period_name].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    if yr.notna().mean() > 0.9:
        long[period_name] = yr.astype("Int64")
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    return long


def long_to_wide(df: pd.DataFrame, index: list[str], names: str, values: str) -> pd.DataFrame:
    """One row per id and variable → one column per variable."""
    out = df.pivot_table(index=index, columns=names, values=values, aggfunc="first").reset_index()
    out.columns = [_safe_name(c) if c not in index else c for c in out.columns]
    return out


# --- Duplicates ------------------------------------------------------------------------------

def duplicate_count(ds: Dataset, by_ids: bool = True) -> int:
    keys = [c for c in (ds.entity, ds.time) if c] if by_ids else None
    if by_ids and not keys:
        keys = None
    return int(ds.df.duplicated(subset=keys).sum())


def drop_duplicates(ds: Dataset, by_ids: bool = True, keep: str = "first") -> tuple[Dataset, str]:
    keys = [c for c in (ds.entity, ds.time) if c] if by_ids else None
    n0 = len(ds.df)
    out = ds.df.drop_duplicates(subset=keys or None, keep=keep)
    what = "unit-period pairs" if keys else "identical rows"
    return _new(ds, out), f"Removed {n0 - len(out):,} duplicate {what} (kept the {keep})."


# --- Dummies and interactions ----------------------------------------------------------------

def dummies_from_column(ds: Dataset, col: str, drop_first: bool = True) -> tuple[Dataset, str]:
    """One 0/1 column per category of `col` (e.g. region, income group, the unit, the year)."""
    cats = ds.df[col].astype("string")
    if cats.nunique() > 300:
        raise ValueError(f"{col} has {cats.nunique()} categories; that is too many dummies.")
    d = pd.get_dummies(cats, prefix=_safe_name(col), prefix_sep="_", drop_first=drop_first,
                       dtype=int)
    d.columns = [_safe_name(c) for c in d.columns]
    df = pd.concat([ds.df.drop(columns=[c for c in d.columns if c in ds.df.columns]), d], axis=1)
    labels = dict(ds.labels)
    for c in d.columns:
        labels[c] = f"Dummy: {col} = {c.split('_', 1)[1] if '_' in c else c}"
    note = " (first category left out as the base)" if drop_first else ""
    return _new(ds, df, labels), f"Created {d.shape[1]} dummy variables from {col}{note}."


def period_dummy(ds: Dataset, name: str, start, end) -> tuple[Dataset, str]:
    """1 inside [start, end] (e.g. a crisis or policy period), 0 outside."""
    if not ds.time:
        raise ValueError("A period dummy needs a time column.")
    name = _safe_name(name)
    df = ds.df.copy()
    df[name] = df[ds.time].between(start, end).astype(int)
    labels = {**ds.labels, name: f"Dummy: {start}–{end}"}
    return _new(ds, df, labels), f"Created {name} = 1 for {start}–{end} ({int(df[name].sum())} rows)."


def condition_dummy(ds: Dataset, col: str, op: str, value: float, name: str | None = None):
    name = _safe_name(name or f"d_{col}")
    df = ds.df.copy()
    s = df[col]
    m = {">": s > value, ">=": s >= value, "<": s < value, "<=": s <= value, "==": s == value}[op]
    df[name] = m.astype(int).where(s.notna())
    labels = {**ds.labels, name: f"Dummy: {ds.labels.get(col, col)} {op} {value:g}"}
    return _new(ds, df, labels), f"Created {name} ({int(df[name].sum())} ones)."


def interaction(ds: Dataset, a: str, b: str) -> tuple[Dataset, str]:
    name = f"{a}_x_{b}"
    df = ds.df.copy()
    df[name] = df[a] * df[b]
    labels = {**ds.labels, name: f"{ds.labels.get(a, a)} × {ds.labels.get(b, b)}"}
    return _new(ds, df, labels), f"Created interaction {name}."


def add_index(ds: Dataset, name: str, cols: list[str], invert=(), norm: str = "zscore",
              weighting: str = "pca1", aggregate: str = "arithmetic", custom: dict | None = None,
              groups: dict | None = None, by_period: bool = False,
              rescale: bool = True) -> tuple[Dataset, str]:
    """Add a composite index (see econlab.compindex.build_index) as a new variable."""
    from econlab import compindex
    name = _safe_name(name)
    if name in ds.df.columns:
        raise ValueError(f"A variable called {name} already exists; choose another name.")
    out = compindex.build_index(ds.df, cols, invert, norm, weighting, aggregate, custom, groups,
                                ds.time, by_period, rescale)
    df = ds.df.copy()
    df[name] = out.index.reindex(df.index)
    label = f"Composite index ({compindex.SHORT[weighting]}) of {len(cols)} indicators"
    new = _new(ds, df, {**ds.labels, name: label})
    chk = compindex.checks(out)
    new.meta[name] = {"description": compindex.describe(out.spec, ds.labels, chk, "the index"),
                      "unit": "index, 0-100" if rescale else "index",
                      "source": "Constructed in EconLab", "notes": "",
                      "index_spec": out.spec, "index_checks": chk}
    msg = (f"Built the composite index {name} from {len(cols)} indicators "
           f"({compindex.SHORT[norm]} normalization, {compindex.SHORT[weighting]} weights, "
           f"{compindex.SHORT[aggregate]} aggregation; {out.nobs} rows with all indicators).")
    return new, msg
