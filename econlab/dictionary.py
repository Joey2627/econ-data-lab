"""Data dictionary: what every column is, where it came from, and what it contains.

`build` combines what the app knows (labels and source metadata from the World Bank,
IMF, FRED or a Stata file, plus anything the user typed) with what the data show
(type, coverage, range). No Streamlit here.
"""

from __future__ import annotations

import pandas as pd

from econlab.data import Dataset

EDITABLE = ["Label", "Description", "Unit", "Source", "Notes"]
TRANSFORM_WORDS = {"log_": "Natural log of", "dlog_": "Log difference (≈ growth rate) of",
                   "diff_": "First difference of", "pct_": "Growth rate (%) of",
                   "sq_": "Square of", "std_": "Standardized (z-score) value of",
                   "w_": "Winsorized copy of", "outlier_": "0/1 outlier flag for"}


def role(ds: Dataset, col: str) -> str:
    if col == ds.entity:
        return "Unit (entity)"
    if col == ds.time:
        return "Time"
    if col in ds.id_columns:
        return "Identifier"
    if pd.api.types.is_numeric_dtype(ds.df[col]):
        s = ds.df[col].dropna()
        if len(s) and s.isin([0, 1]).all():
            return "Dummy (0/1)"
        return "Numeric variable"
    return "Text / category"


def kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        return "decimal"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "category"
    return "text"


def derived_from(ds: Dataset, col: str) -> str:
    """A description for variables EconLab built (ln_x, lag1_x, ...), from their name."""
    import re
    m = re.match(r"(lag|lead)(\d+)_(.+)", col)
    if m and m.group(3) in ds.df.columns:
        return f"{'Lag' if m.group(1) == 'lag' else 'Lead'} {m.group(2)} of {ds.labels.get(m.group(3), m.group(3))}."
    for pre, words in TRANSFORM_WORDS.items():
        base = col[len(pre):]
        if col.startswith(pre) and base in ds.df.columns:
            return f"{words} {ds.labels.get(base, base)}."
    return ""


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, (pd.Timestamp,)):
        return v.date().isoformat()
    if isinstance(v, float):
        return f"{v:,.4g}"
    return str(v)


def build(ds: Dataset) -> pd.DataFrame:
    """One row per column of the data."""
    rows = []
    n = len(ds.df)
    for c in ds.df.columns:
        s = ds.df[c]
        m = ds.meta.get(c, {})
        num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        present = s.notna()
        row = {
            "Column": c,
            "Label": ds.labels.get(c, ""),
            "Role": role(ds, c),
            "Type": kind(s),
            "Description": m.get("description") or derived_from(ds, c),
            "Unit": m.get("unit", ""),
            "Source": m.get("source", "") or (ds.source if c not in ds.id_columns else ""),
            "Notes": m.get("notes", ""),
            "Observations": int(present.sum()),
            "% missing": 100 * (1 - present.mean()) if n else 0.0,
            "Distinct values": int(s.nunique()),
            "Min": _fmt(s.min()) if (num or pd.api.types.is_datetime64_any_dtype(s)) and present.any() else "",
            "Max": _fmt(s.max()) if (num or pd.api.types.is_datetime64_any_dtype(s)) and present.any() else "",
            "Mean": _fmt(float(s.mean())) if num and present.any() else "",
        }
        if ds.time and c != ds.time:
            t = ds.df.loc[present, ds.time]
            row["First period"] = _fmt(t.min()) if len(t) else ""
            row["Last period"] = _fmt(t.max()) if len(t) else ""
        if not num and present.any():
            top = s.astype(str).value_counts().head(5)
            row["Examples"] = ", ".join(top.index)
        else:
            row["Examples"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def apply_edits(ds: Dataset, edited: pd.DataFrame) -> tuple[dict, dict, list[str]]:
    """New labels and dictionary entries from an edited dictionary table.

    Returns (labels, meta, columns that changed)."""
    labels, meta = dict(ds.labels), {c: dict(v) for c, v in ds.meta.items()}
    old = build(ds).set_index("Column")
    changed = []
    for _, r in edited.iterrows():
        c = r["Column"]
        if c not in old.index:
            continue
        diff = False
        lab = str(r.get("Label") or "").strip()
        if lab != str(old.loc[c, "Label"] or "").strip():
            diff = True
            if lab:
                labels[c] = lab
            else:
                labels.pop(c, None)
        entry = meta.setdefault(c, {})
        for col, key in (("Description", "description"), ("Unit", "unit"),
                         ("Source", "source"), ("Notes", "notes")):
            v = str(r.get(col) or "").strip()
            if v != str(old.loc[c, col] or "").strip():
                entry[key] = v
                diff = True
        if diff:
            changed.append(c)
    return labels, {c: v for c, v in meta.items() if v}, changed


def to_markdown(d: pd.DataFrame, title: str = "Data dictionary") -> str:
    cols = ["Column", "Label", "Role", "Type", "Unit", "Observations", "% missing",
            "Description", "Source"]
    cols = [c for c in cols if c in d.columns]
    esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = [f"{r[c]:.1f}" if c == "% missing" else esc(r[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def codebook_html(d: pd.DataFrame, title: str = "Codebook") -> str:
    """A printable codebook: one block per variable."""
    import html
    e = lambda v: html.escape(str(v or ""))
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{e(title)}</title>"
             "<style>body{font-family:Georgia,serif;max-width:820px;margin:40px auto;color:#111}"
             "h1{font-size:1.6rem}.v{border-top:1px solid #ccc;padding:12px 0}"
             ".v h2{font-family:monospace;font-size:1.05rem;margin:0}"
             ".lab{color:#333;margin:2px 0 8px}table{font-size:.9rem;border-collapse:collapse}"
             "td{padding:2px 14px 2px 0;vertical-align:top}td:first-child{color:#666}</style>"
             f"</head><body><h1>{e(title)}</h1>"]
    keys = ["Role", "Type", "Unit", "Source", "Observations", "% missing", "Distinct values",
            "Min", "Max", "Mean", "First period", "Last period", "Examples", "Notes"]
    for _, r in d.iterrows():
        rows = "".join(f"<tr><td>{k}</td><td>{e(f'{r[k]:.1f}%' if k == '% missing' else r[k])}</td></tr>"
                       for k in keys if k in r.index and str(r[k]) not in ("", "nan"))
        parts.append(f"<div class='v'><h2>{e(r['Column'])}</h2><div class='lab'>{e(r['Label'])}</div>"
                     + (f"<p>{e(r['Description'])}</p>" if r["Description"] else "")
                     + f"<table>{rows}</table></div>")
    parts.append("</body></html>")
    return "".join(parts)
