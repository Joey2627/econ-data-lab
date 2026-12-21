"""BEA (US Bureau of Economic Analysis): national accounts (NIPA tables: GDP, income,
saving, government, trade) and regional data (personal income and GDP by state and
county).

Needs a free API key (https://apps.bea.gov/api/signup/), set as BEA_API_KEY or typed in
the app. Limits: 100 requests and 100 MB a minute per key.

API docs: https://apps.bea.gov/api/_pdf/bea_web_service_api_user_guide.pdf
Plain functions, no Streamlit.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import time

import pandas as pd
import requests

from econlab import usgeo

API = "https://apps.bea.gov/api/data"
TIMEOUT = 60
RETRIES = 3
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)"}

# Shown first; any other table can be typed or picked from the full list.
NIPA_TABLES = {
    "T10101": "Table 1.1.1. Percent change from preceding period in real GDP",
    "T10102": "Table 1.1.2. Contributions to percent change in real GDP",
    "T10104": "Table 1.1.4. Price indexes for GDP",
    "T10105": "Table 1.1.5. Gross domestic product (current dollars)",
    "T10106": "Table 1.1.6. Real GDP, chained dollars",
    "T10107": "Table 1.1.7. Percent change from preceding period in prices for GDP",
    "T11000": "Table 1.10. Gross domestic income by type of income",
    "T20100": "Table 2.1. Personal income and its disposition",
    "T20600": "Table 2.6. Personal income and its disposition, monthly",
    "T30100": "Table 3.1. Government current receipts and expenditures",
    "T40100": "Table 4.1. Foreign transactions in the NIPAs",
    "T50100": "Table 5.1. Saving and investment by sector",
}
REGIONAL_TABLES = {
    "SAINC1": "State personal income summary: personal income, population, per capita income",
    "SAINC4": "State personal income and employment by major component",
    "SAGDP2N": "GDP in current dollars by state and industry",
    "SAGDP9N": "Real GDP by state and industry",
    "SARPP": "Regional price parities by state",
    "CAINC1": "County personal income summary: personal income, population, per capita income",
}
FREQUENCIES = {"A": "Annual", "Q": "Quarterly", "M": "Monthly"}
GEO_LEVELS = {"STATE": "States", "COUNTY": "Counties"}
_MISSING = {"(NA)", "(D)", "(NM)", "(L)", "(S)", "(X)", "(T)", "---", ""}


class BEAError(RuntimeError):
    """The BEA API could not be reached, refused the request or returned no data."""


def api_key(explicit: str | None = None) -> str | None:
    return (explicit or os.environ.get("BEA_API_KEY") or "").strip() or None


def _need_key(key):
    key = api_key(key)
    if not key:
        raise BEAError("The BEA needs a free API key: sign up at https://apps.bea.gov/api/signup/ "
                       "and paste it in the BEA key box (or set BEA_API_KEY).")
    return key


def _error_text(err) -> str:
    if isinstance(err, list):
        err = err[0] if err else {}
    if isinstance(err, dict):
        return str(err.get("APIErrorDescription") or err.get("ErrorDetail", {}).get("Description")
                   or err)
    return str(err)


def _get(params: dict, key: str | None) -> dict:
    """The `Results` part of a BEA answer."""
    key = _need_key(key)
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(2 * attempt)
        try:
            r = requests.get(API, params={"UserID": key, "ResultFormat": "JSON", **params},
                             timeout=TIMEOUT, headers=HEADERS)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err.__class__.__name__
            continue
        if r.status_code == 429:
            last = "too many requests"
            time.sleep(10)
            continue
        if r.status_code >= 500:
            last = f"server error {r.status_code}"
            continue
        try:
            j = r.json().get("BEAAPI", {})
        except ValueError:
            last = f"answered {r.status_code} without data"
            continue
        if "Error" in j:
            raise BEAError(f"The BEA refused the request: {_error_text(j['Error'])}")
        res = j.get("Results", {})
        if isinstance(res, list):
            res = res[0] if res else {}
        if "Error" in res:
            raise BEAError(f"The BEA refused the request: {_error_text(res['Error'])}")
        return res
    raise BEAError(f"The BEA API is not responding right now ({last}). Try again in a few minutes.")


def _number(v) -> float:
    s = str(v).strip()
    if s in _MISSING:
        return float("nan")
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return float("nan")


def _period(p: str):
    """'2019' -> 2019; '2019Q3' -> Timestamp 2019-07-01; '2019M05' -> 2019-05-01."""
    p = str(p)
    m = re.fullmatch(r"(\d{4})(?:([QM])(\d{1,2}))?", p)
    if not m:
        return None
    y, kind, n = m.groups()
    if not kind:
        return int(y)
    return pd.Timestamp(int(y), 3 * int(n) - 2 if kind == "Q" else int(n), 1)


def _unit(cl_unit, mult) -> str:
    m = {"3": "Thousands of ", "6": "Millions of ", "9": "Billions of "}.get(str(mult).strip(), "")
    u = str(cl_unit or "").strip()
    return (m + u[:1].lower() + u[1:]) if m and u else u


# --- lists --------------------------------------------------------------------------------

def nipa_tables(key: str | None = None) -> dict[str, str]:
    res = _get({"method": "GetParameterValues", "DataSetName": "NIPA",
                "ParameterName": "TableName"}, key)
    return {v.get("TableName"): v.get("Description", "") for v in res.get("ParamValue", [])
            if v.get("TableName")}


def regional_tables(key: str | None = None) -> dict[str, str]:
    res = _get({"method": "GetParameterValues", "DataSetName": "Regional",
                "ParameterName": "TableName"}, key)
    return {v.get("Key"): v.get("Desc", "") for v in res.get("ParamValue", []) if v.get("Key")}


def regional_lines(table: str, key: str | None = None) -> dict[str, str]:
    res = _get({"method": "GetParameterValuesFiltered", "DataSetName": "Regional",
                "TargetParameter": "LineCode", "TableName": table}, key)
    return {str(v.get("Key")): v.get("Desc", "") for v in res.get("ParamValue", [])
            if v.get("Key") is not None}


# --- NIPA ---------------------------------------------------------------------------------

def nipa_table(table: str, freq: str = "A", key: str | None = None) -> pd.DataFrame:
    """Every line and period of one NIPA table: line, series, description, period, value, unit."""
    res = _get({"method": "GetData", "DataSetName": "NIPA", "TableName": table.strip().upper(),
                "Frequency": freq, "Year": "ALL"}, key)
    data = res.get("Data", [])
    if not data:
        raise BEAError(f"{table}: the BEA returned no data at this frequency.")
    t = pd.DataFrame(data)
    out = pd.DataFrame({
        "line": pd.to_numeric(t.get("LineNumber"), errors="coerce").astype("Int64"),
        "series": t.get("SeriesCode", pd.Series("", index=t.index)).astype(str),
        "description": t.get("LineDescription", "").astype(str).str.strip(),
        "period": t["TimePeriod"].map(_period),
        "value": t["DataValue"].map(_number),
        "unit": [_unit(u, m) for u, m in zip(t.get("CL_UNIT", ""), t.get("UNIT_MULT", ""))],
    })
    note = ""
    for n in res.get("Notes", []) or []:
        if str(n.get("NoteRef", "")).strip() == table.strip().upper():
            note = str(n.get("NoteText", ""))
            break
    out.attrs["title"] = note.split(" - ")[0] if note else NIPA_TABLES.get(table, table)
    return out.dropna(subset=["period"])


def table_lines(t: pd.DataFrame) -> pd.DataFrame:
    """line, series, description of a downloaded table (for the picker)."""
    return (t.drop_duplicates("line")[["line", "series", "description", "unit"]]
            .sort_values("line").reset_index(drop=True))


def nipa_fetch(table: str, lines: list[int], freq: str = "A", start: int = 1990,
               end: int | None = None, key: str | None = None, table_data=None
               ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """Chosen lines of a NIPA table side by side: `year` for annual data, else `date`."""
    table = table.strip().upper()
    t = table_data if table_data is not None else nipa_table(table, freq, key)
    end = end or dt.date.today().year
    lines = [int(x) for x in lines]
    t = t[t["line"].isin(lines)]
    if t.empty:
        raise BEAError("None of those lines are in the table.")
    yr = t["period"].map(lambda p: p if isinstance(p, int) else p.year)
    t = t[yr.between(int(start), int(end))].copy()
    used, labels, meta = {}, {}, {}
    for line in lines:
        row = t[t["line"] == line]
        if row.empty:
            continue
        r0 = row.iloc[0]
        col = f"BEA_{r0['series']}" if r0["series"] and r0["series"] != "nan" else f"{table}_L{line}"
        col = re.sub(r"[^A-Za-z0-9_]", "_", col)
        if col in used.values():
            col = f"{col}_L{line}"
        used[line] = col
        labels[col] = f"{r0['description']} ({table} line {line})"
        meta[col] = {"description": f"{r0['description']}, {t.attrs.get('title') or table}, "
                                    f"line {line}.",
                     "unit": r0["unit"], "source": "US Bureau of Economic Analysis, NIPA",
                     "code": f"{table} line {line}" + (f" ({r0['series']})" if r0["series"] else ""),
                     "notes": f"{FREQUENCIES.get(freq, freq)} data."}
    t["col"] = t["line"].map(used)
    t = t.dropna(subset=["col"])
    wide = t.pivot_table(index="period", columns="col", values="value", aggfunc="first")
    wide = wide[[c for c in used.values() if c in wide.columns]].reset_index()
    wide.columns.name = None
    if freq == "A":
        wide = wide.rename(columns={"period": "year"}).astype({"year": int})
    else:
        wide = wide.rename(columns={"period": "date"})
        wide["date"] = pd.to_datetime(wide["date"])
    return wide.sort_values(wide.columns[0]).reset_index(drop=True), labels, meta, []


# --- Regional -----------------------------------------------------------------------------

def regional_line(table: str, line: str, geo: str = "STATE", start: int = 2000,
                  end: int | None = None, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    """One line of a regional table: (geo_fips, name, year, value) and its description."""
    end = end or dt.date.today().year
    years = ",".join(str(y) for y in range(int(start), int(end) + 1))
    res = _get({"method": "GetData", "DataSetName": "Regional", "TableName": table,
                "LineCode": str(line), "GeoFips": geo, "Year": years}, key)
    data = res.get("Data", [])
    if not data:
        raise BEAError(f"{table} line {line}: no data for these places and years.")
    t = pd.DataFrame(data)
    out = pd.DataFrame({"geo_fips": t["GeoFips"].astype(str).str.zfill(5),
                        "name": t["GeoName"].astype(str).str.replace("*", "", regex=False).str.strip(),
                        "year": pd.to_numeric(t["TimePeriod"].astype(str).str[:4], errors="coerce"),
                        "value": t["DataValue"].map(_number)}).dropna(subset=["year"])
    out["year"] = out["year"].astype(int)
    unit = _unit(res.get("UnitOfMeasure") or (t["CL_UNIT"].iat[0] if "CL_UNIT" in t else ""),
                 t["UNIT_MULT"].iat[0] if "UNIT_MULT" in t else "")
    info = {"statistic": str(res.get("Statistic") or f"{table} line {line}"), "unit": unit}
    return out, info


def regional_fetch(table: str, lines: list[str], geo: str = "STATE", start: int = 2000,
                   end: int | None = None, key: str | None = None
                   ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """Panel by state (state, state_abbr, fips, year) or county (county, state, fips, year),
    one column per line."""
    if not lines:
        raise ValueError("Pick at least one line.")
    table = table.strip().upper()
    frames, labels, meta, problems = [], {}, {}, []
    for line in lines:
        try:
            t, info = regional_line(table, line, geo, start, end, key)
        except BEAError as err:
            problems.append(str(err))
            continue
        col = re.sub(r"[^A-Za-z0-9_]", "_", f"{table}_{line}")
        frames.append(t.assign(col=col))
        labels[col] = info["statistic"]
        meta[col] = {"description": f"{info['statistic']} (BEA {table}, line {line}).",
                     "unit": info["unit"], "source": "US Bureau of Economic Analysis, Regional",
                     "code": f"{table}-{line}", "notes": ""}
    if not frames:
        raise BEAError("Nothing could be downloaded. " + " ".join(problems))
    long = pd.concat(frames, ignore_index=True)
    if geo == "STATE":
        long = long[long["geo_fips"].str.endswith("000") & (long["geo_fips"] != "00000")]
        long["fips"] = long["geo_fips"].str[:2]
        long = long[long["fips"].isin(list(usgeo.STATES) + list(usgeo.PUERTO_RICO))]
        wide = long.pivot_table(index=["fips", "year"], columns="col", values="value").reset_index()
        wide = usgeo.add_state_columns(wide)
        order = ["state", "state_abbr", "fips", "year"]
    else:
        long = long[~long["geo_fips"].str.endswith("000")]
        names = long.drop_duplicates("geo_fips").set_index("geo_fips")["name"]
        wide = long.pivot_table(index=["geo_fips", "year"], columns="col", values="value").reset_index()
        wide = wide.rename(columns={"geo_fips": "fips"})
        wide.insert(0, "county", wide["fips"].map(names))
        wide.insert(1, "state", wide["fips"].str[:2].map(usgeo.state_name))
        order = ["county", "state", "fips", "year"]
    wide.columns.name = None
    cols = order + [c for c in labels if c in wide.columns]
    wide = wide[cols].sort_values(order[:1] + ["year"]).reset_index(drop=True)
    return wide, labels, meta, problems
