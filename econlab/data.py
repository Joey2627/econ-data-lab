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
    # Data dictionary: {column: {"description", "unit", "source", "notes"}}. Columns
    # without an entry fall back to their label. Carried over when the data change.
    meta: dict = field(default_factory=dict, repr=False, compare=False)
    # The same steps in words, for the methodology draft.
    notes: list = field(default_factory=list, repr=False, compare=False)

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

def read_table(name: str, raw: bytes, sheet: str | int | None = None) -> pd.DataFrame:
    """Read an uploaded CSV, Excel or Stata file."""
    return read_upload(name, raw, sheet)[0]


UPLOAD_TYPES = ["csv", "txt", "tsv", "xlsx", "xlsm", "dta"]
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def excel_sheets(raw: bytes) -> list[str]:
    """Sheet names of an Excel workbook, in order."""
    with pd.ExcelFile(io.BytesIO(raw)) as xl:
        return [str(s) for s in xl.sheet_names]


def _read_csv(raw: bytes) -> pd.DataFrame:
    """CSV or tab-separated text: sniffs the separator and tries common encodings."""
    last = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError as err:
            last = err
    raise ValueError(f"Could not read the text encoding of the file ({last}).")


def read_upload(name: str, raw: bytes, sheet: str | int | None = None
                ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict]]:
    """Read an uploaded file. Returns (table, labels, dictionary entries).

    Stata files keep their variable labels (as labels) and value labels (applied to the
    data, and listed in the dictionary). Excel files can name a sheet (default: the first).
    """
    ext = name.lower().rsplit(".", 1)[-1]
    labels: dict[str, str] = {}
    meta: dict[str, dict] = {}
    if ext in ("csv", "txt", "tsv"):
        df = _read_csv(raw)
    elif ext in ("xlsx", "xlsm"):
        df = pd.read_excel(io.BytesIO(raw), sheet_name=0 if sheet is None else sheet)
    elif ext == "dta":
        with pd.read_stata(io.BytesIO(raw), iterator=True) as rdr:
            var_labels = rdr.variable_labels()
            df = rdr.read()   # value labels become categories
        for c in df.columns:
            if var_labels.get(c):
                labels[str(c)] = str(var_labels[c])
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                cats = [str(v) for v in df[c].cat.categories]
                meta[str(c)] = {"notes": "Value labels: " + "; ".join(cats[:30])
                                + (" …" if len(cats) > 30 else "")}
    else:
        raise ValueError(f"Unsupported file type .{ext}: use CSV, Excel (.xlsx) or Stata (.dta).")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").dropna(axis=1, how="all")
    unnamed = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed and len(unnamed) < len(df.columns):
        df = df.rename(columns={c: f"col{i + 1}" for i, c in enumerate(df.columns)
                                if c.startswith("Unnamed:")})
    if df.empty:
        raise ValueError("The file has no data rows.")
    if df.columns.duplicated().any():
        dup = sorted(set(df.columns[df.columns.duplicated()]))
        raise ValueError("Some column names appear twice: " + ", ".join(dup))
    return df.reset_index(drop=True), labels, meta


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


# --- Combining sources ------------------------------------------------------------

def merge_data(ds: Dataset, new: pd.DataFrame, time: str | None, entity: str | None = None,
               labels: dict | None = None, meta: dict | None = None, how: str = "left",
               source: str = "") -> tuple[Dataset, str]:
    """Add the columns of `new` to the current data, matched by period (and unit).

    Units are matched by ISO3 code when both tables have an `iso3` column (World Bank,
    IMF, OECD), by FIPS code when both have `fips` (US states and counties from BLS, BEA
    and Census), else by the unit column. A table without units (e.g. US series from FRED)
    is matched by period only, so every unit gets the same value: useful for global
    variables such as oil prices or US interest rates.
    how: "left" keeps the current rows; "outer" also adds periods/units only in `new`.
    """
    labels, meta = dict(labels or {}), dict(meta or {})
    if not (ds.time and time):
        raise ValueError("Both tables need a time column to be combined.")
    left, right = ds.df.copy(), new.copy()
    lt, rt = left[ds.time], right[time]
    if pd.api.types.is_datetime64_any_dtype(lt) != pd.api.types.is_datetime64_any_dtype(rt):
        if pd.api.types.is_datetime64_any_dtype(rt) and pd.api.types.is_integer_dtype(lt):
            right[time] = rt.dt.year
            if right.duplicated([c for c in (time, entity) if c]).any():
                raise ValueError("The new data have several values per year: download them as "
                                 "annual data first.")
        else:
            raise ValueError("The periods do not match (years in one table, dates in the other). "
                             "Download the new data at the same frequency as your data.")
    right = right.rename(columns={time: ds.time})
    if "iso3" in left.columns and "iso3" in right.columns:
        keys = ["iso3", ds.time]
    elif "fips" in left.columns and "fips" in right.columns:
        left["fips"] = left["fips"].astype(str)
        right["fips"] = right["fips"].astype(str)
        keys = ["fips", ds.time]
    elif entity and ds.entity:
        right = right.rename(columns={entity: ds.entity})
        keys = [ds.entity, ds.time]
    else:
        keys = [ds.time]
    extra_ids = [c for c in dict.fromkeys((entity, "country", "iso3", "fips", "state",
                                           "state_abbr", "county"))
                 if c and c in right.columns and c not in keys]
    values = [c for c in right.columns if c not in keys and c not in extra_ids]
    clash = [c for c in values if c in left.columns]
    values = [c for c in values if c not in clash]
    if not values:
        raise ValueError("Nothing new to add: every column is already in your data.")
    if right.duplicated(keys).any():
        raise ValueError("The new data have more than one row per " + " and ".join(keys) + ".")
    ids_right = [c for c in extra_ids if c in left.columns]
    out = left.merge(right[keys + ids_right + values], on=keys, how=how,
                     suffixes=("", "__new"))
    for c in ids_right:  # fill names (e.g. country) on rows that came only from `new`
        out[c] = out[c].fillna(out.pop(f"{c}__new"))
    sort = [c for c in (ds.entity, ds.time) if c and c in out.columns]
    out = out.sort_values(sort).reset_index(drop=True)
    matched = int(out[values].notna().any(axis=1).sum())
    new_ds = Dataset(out, ds.time, ds.entity, {**ds.labels, **{c: labels.get(c, c) for c in values}},
                     ds.source + (f" + {source}" if source else ""),
                     meta={**ds.meta, **{c: meta[c] for c in values if c in meta}})
    msg = (f"Added {len(values)} variable(s); {matched:,} of {len(out):,} rows have new values"
           + (f". Skipped (already in your data): {', '.join(clash)}" if clash else "") + ".")
    return new_ds, msg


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
