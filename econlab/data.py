"""The dataset the app works on, file reading/writing, and variable transforms."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    """A table plus what the app needs to know about it.

    `time` is the period column (a year, or a date). `entity` is the column
    that tells units apart (country, firm, state) for panel data, or None for
    a single time series or a cross-section.
    """
    df: pd.DataFrame
    time: str | None
    entity: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    source: str = ""
    # Provenance, for the replication script: where the raw data came from and every
    # step applied since, as code. Filled in by the app; ignored when comparing.
    origin: dict | None = field(default=None, repr=False, compare=False)
    steps: list = field(default_factory=list, repr=False, compare=False)

    @property
    def is_panel(self) -> bool:
        return self.entity is not None and self.df[self.entity].nunique() > 1

    @property
    def id_columns(self) -> list[str]:
        ids = [c for c in (self.entity, self.time) if c]
        if "iso3" in self.df.columns and "iso3" not in ids:
            ids.append("iso3")
        return ids

    def variables(self) -> list[str]:
        """Numeric columns that can go into a model."""
        return [c for c in self.df.columns
                if c not in self.id_columns and pd.api.types.is_numeric_dtype(self.df[c])]

    def label(self, col: str) -> str:
        name = self.labels.get(col)
        return f"{name} [{col}]" if name and name != col else col

    def entities(self) -> list:
        return sorted(self.df[self.entity].dropna().unique()) if self.entity else []

    def series(self, entity_value=None) -> pd.DataFrame:
        """Rows for one entity (or all rows if there is no entity), sorted by time."""
        d = self.df
        if self.entity and entity_value is not None:
            d = d[d[self.entity] == entity_value]
        return d.sort_values(self.time) if self.time else d


# --- Reading and writing files ----------------------------------------------

def read_table(name: str, raw: bytes) -> pd.DataFrame:
    """Read an uploaded CSV, Excel or Stata file."""
    ext = name.lower().rsplit(".", 1)[-1]
    buf = io.BytesIO(raw)
    if ext in ("csv", "txt"):
        return pd.read_csv(buf, sep=None, engine="python")  # sniffs , ; or tab
    if ext in ("xlsx", "xlsm"):
        return pd.read_excel(buf)
    if ext == "dta":
        return pd.read_stata(buf)
    raise ValueError(f"Unsupported file type .{ext}: use CSV, Excel (.xlsx) or Stata (.dta).")


def prepare(df: pd.DataFrame, time: str | None, entity: str | None) -> pd.DataFrame:
    """Clean an uploaded table: numeric-looking text to numbers, time sorted."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if c in (time, entity) or pd.api.types.is_numeric_dtype(df[c]):
            continue
        converted = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(),
                                  errors="coerce")
        if converted.notna().sum() >= 0.9 * df[c].notna().sum() > 0:
            df[c] = converted
    if time:
        if not pd.api.types.is_numeric_dtype(df[time]):
            parsed = pd.to_datetime(df[time], errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[time] = parsed
        sort = [c for c in (entity, time) if c]
        df = df.sort_values(sort).reset_index(drop=True)
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, frame in sheets.items():
            frame.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def to_long(ds: Dataset) -> pd.DataFrame:
    """One row per id and variable: handy for databases and other tools."""
    long = ds.df.melt(id_vars=ds.id_columns, value_vars=ds.variables(),
                      var_name="variable", value_name="value")
    long.insert(long.columns.get_loc("variable") + 1, "variable_name",
                long["variable"].map(lambda c: ds.labels.get(c, c)))
    return long


# --- New variables ------------------------------------------------------------

TRANSFORMS = {
    "log": "Natural log  ln(x)",
    "dlog": "Log difference  ln(x) - ln(x[t-1])",
    "diff": "First difference  x - x[t-1]",
    "pct": "Growth rate (%)  100 * (x / x[t-1] - 1)",
    "lag": "Lag  x[t-k]",
    "lead": "Lead  x[t+k]",
    "sq": "Square  x^2",
    "std": "Standardize  (x - mean) / sd",
}


def transform(ds: Dataset, col: str, kind: str, k: int = 1) -> tuple[pd.Series, str, str]:
    """Build a new variable from `col`. Returns (values, column name, label).

    Lags and differences are taken within each entity, in time order, so one
    country's last year never leaks into the next country's first year.
    """
    d = ds.df
    order = [c for c in (ds.entity, ds.time) if c]
    x = d.sort_values(order)[col] if order else d[col]
    g = x.groupby(d.loc[x.index, ds.entity]) if ds.entity else None

    def shift(n):
        return g.shift(n) if g is not None else x.shift(n)

    with np.errstate(divide="ignore", invalid="ignore"):
        logx = np.log(x.where(x > 0))
        if kind == "log":
            out = logx
        elif kind == "dlog":
            out = logx - (logx.groupby(d.loc[x.index, ds.entity]).shift(1) if g is not None
                          else logx.shift(1))
        elif kind == "diff":
            out = x - shift(1)
        elif kind == "pct":
            out = 100 * (x / shift(1) - 1)
        elif kind == "lag":
            out = shift(k)
        elif kind == "lead":
            out = shift(-k)
        elif kind == "sq":
            out = x ** 2
        elif kind == "std":
            out = (x - x.mean()) / x.std()
        else:
            raise ValueError(kind)
    out = out.replace([np.inf, -np.inf], np.nan).reindex(d.index)

    suffix = {"lag": f"lag{k}", "lead": f"lead{k}"}.get(kind, kind)
    name = f"{suffix}_{col}"
    base = ds.labels.get(col, col)
    label = {
        "log": f"ln {base}", "dlog": f"Δ ln {base}", "diff": f"Δ {base}",
        "pct": f"{base}, growth (%)", "lag": f"{base}, lag {k}", "lead": f"{base}, lead {k}",
        "sq": f"{base}, squared", "std": f"{base}, standardized",
    }[kind]
    return out, name, label


def gaps(times: pd.Series) -> bool:
    """True if integer periods (years) skip a value, which breaks lags."""
    t = pd.Series(times).dropna()
    if not pd.api.types.is_integer_dtype(t) or len(t) < 2:
        return False
    return bool((t.sort_values().diff().dropna() != 1).any())


def longest_run(d: pd.DataFrame, time: str) -> pd.DataFrame:
    """The longest stretch of consecutive integer periods in `d`."""
    if not pd.api.types.is_integer_dtype(d[time]) or d.empty:
        return d
    d = d.sort_values(time)
    block = (d[time].diff() != 1).cumsum()
    best = block.value_counts().idxmax()
    return d[block == best]
