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
                   dict(ds.labels if labels is None else labels), ds.source)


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

def outlier_mask(ds: Dataset, col: str, method: str = "iqr", k: float = 1.5,
                 within_unit: bool = False) -> pd.Series:
    """True where `col` is an outlier: IQR rule (outside Q1 − k·IQR, Q3 + k·IQR)
    or z-score rule (|z| > k)."""
    s = ds.df[col]

    def flag(x: pd.Series) -> pd.Series:
        if method == "iqr":
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            return (x < q1 - k * iqr) | (x > q3 + k * iqr)
        z = (x - x.mean()) / x.std()
        return z.abs() > k

    if within_unit and ds.entity:
        m = s.groupby(ds.df[ds.entity]).transform(flag)
    else:
        m = flag(s)
    return m.fillna(False).astype(bool)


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
    if label:
        labels[new] = label
    elif old in ds.labels and new != old:
        labels[new] = ds.labels[old]
    out = _new(ds, ds.df.rename(columns={old: new}), labels,
               time=new if ds.time == old else ds.time,
               entity=new if ds.entity == old else ds.entity)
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
