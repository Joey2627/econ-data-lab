"""OECD Data Explorer (SDMX API): productivity, labour, wages, inequality, tax and social
spending, by country and year. No key needed.

Two ways in:
- a curated list of annual country series (SERIES), each one value per country and year.
  A weekly copy is stored in the repo (data/oecd_snapshot.parquet), so they load
  instantly; the live API is used when the copy is missing or older than the years asked;
- any query from the OECD Data Explorer: paste its "Developer API" data URL
  (https://sdmx.oecd.org/public/rest/data/...). Sub-annual data are averaged to years.

The OECD limits how many requests one address can send in a short time (HTTP 429); the
module waits and retries once, then explains.

API docs: https://www.oecd.org/en/data/insights/data-explainers/2024/09/api.html
Plain functions, no Streamlit.
"""

from __future__ import annotations

import functools
import io
import re
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

import pandas as pd
import requests

API = "https://sdmx.oecd.org/public/rest/data"
HOST = "sdmx.oecd.org"
TIMEOUT = 90
RETRIES = 3
MIN_GAP = 1.5            # seconds between requests from this process (OECD rate limit)
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)"}
SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "oecd_snapshot.parquet"

# Dataflow id and the order of its dimensions (the SDMX key is dot-separated in this order).
FLOWS = {
    "NAAG": ("OECD.SDD.NAD,DSD_NAAG@DF_NAAG_I",
             ["FREQ", "REF_AREA", "MEASURE", "UNIT_MEASURE", "CHAPTER"]),
    "PDB": ("OECD.SDD.TPS,DSD_PDB@DF_PDB,2.0",
            ["REF_AREA", "FREQ", "MEASURE", "ACTIVITY", "UNIT_MEASURE", "PRICE_BASE",
             "TRANSFORMATION", "ASSET_CODE", "CONVERSION_TYPE"]),
    "UNE": ("OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M",
            ["REF_AREA", "MEASURE", "UNIT_MEASURE", "TRANSFORMATION", "ADJUSTMENT", "SEX", "AGE",
             "ACTIVITY", "FREQ"]),
    "EMP": ("OECD.SDD.TPS,DSD_LFS@DF_IALFS_EMP_WAP_Q",
            ["REF_AREA", "MEASURE", "UNIT_MEASURE", "TRANSFORMATION", "ADJUSTMENT", "SEX", "AGE",
             "ACTIVITY", "FREQ"]),
    "LF": ("OECD.SDD.TPS,DSD_LFS@DF_IALFS_LF_WAP_Q",
           ["REF_AREA", "MEASURE", "UNIT_MEASURE", "TRANSFORMATION", "ADJUSTMENT", "SEX", "AGE",
            "ACTIVITY", "FREQ"]),
    "WAGE": ("OECD.ELS.SAE,DSD_EARNINGS@AV_AN_WAGE",
             ["REF_AREA", "MEASURE", "UNIT_MEASURE", "PAY_PERIOD", "PRICE_BASE",
              "AGGREGATION_OPERATION", "SEX"]),
    "RMW": ("OECD.ELS.SAE,DSD_EARNINGS@RMW",
            ["REF_AREA", "MEASURE", "UNIT_MEASURE", "PAY_PERIOD", "PRICE_BASE",
             "AGGREGATION_OPERATION", "SEX"]),
    "IDD": ("OECD.WISE.INE,DSD_WISE_IDD@DF_IDD",
            ["REF_AREA", "FREQ", "MEASURE", "STATISTICAL_OPERATION", "UNIT_MEASURE", "AGE",
             "METHODOLOGY", "DEFINITION", "POVERTY_LINE"]),
    "TAX": ("OECD.CTP.TPS,DSD_REV_COMP_OECD@DF_RSOECD",
            ["REF_AREA", "MEASURE", "SECTOR", "STANDARD_REVENUE", "CTRY_SPECIFIC_REVENUE",
             "UNIT_MEASURE", "FREQ"]),
    "SOCX": ("OECD.ELS.SPD,DSD_SOCX_AGG@DF_SOCX_AGG",
             ["REF_AREA", "FREQ", "MEASURE", "UNIT_MEASURE", "EXPEND_SOURCE", "SPENDING_TYPE",
              "PROGRAMME_TYPE", "PRICE_BASE"]),
    "SHA": ("OECD.ELS.HD,DSD_SHA@DF_SHA",
            ["REF_AREA", "FREQ", "MEASURE", "UNIT_MEASURE", "FINANCING_SCHEME",
             "FINANCING_SCHEME_REV", "FUNCTION", "MODE_PROVISION", "PROVIDER",
             "FACTOR_PROVISION", "ASSET_TYPE", "PRICE_BASE"]),
    "CPI": ("OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL",
            ["REF_AREA", "FREQ", "METHODOLOGY", "MEASURE", "UNIT_MEASURE", "EXPENDITURE",
             "ADJUSTMENT", "TRANSFORMATION"]),
}

_IDD_TOTAL = {"AGE": "_T", "DEFINITION": "D_CUR"}
_IDD_PREFER = {"METHODOLOGY": ["METH2012", "METH2011"]}
_LFS = {"FREQ": "A"}
_LFS_PREFER = {"ADJUSTMENT": ["N", "Y"]}

# code: (name, topic, flow, fixed dimensions, preferred values where several remain, note)
SERIES: dict[str, tuple] = {
    "OECD_GDPPC": ("Real GDP per capita (US$ PPP)", "Output and productivity", "NAAG",
                   {"FREQ": "A", "MEASURE": "B1GQ_R_POP", "UNIT_MEASURE": "USD_PPP_PS"}, {}, ""),
    "OECD_GDPGR": ("Real GDP growth (%)", "Output and productivity", "NAAG",
                   {"FREQ": "A", "MEASURE": "B1GQ_R_GR", "UNIT_MEASURE": "PC"}, {}, ""),
    "OECD_GDPHRS": ("GDP per hour worked (US$ PPP, current prices)", "Output and productivity",
                    "PDB", {"FREQ": "A", "MEASURE": "GDPHRS", "ACTIVITY": "_T",
                            "UNIT_MEASURE": "USD_PPP_H", "TRANSFORMATION": "N"},
                    {"PRICE_BASE": ["V", "Q", "LR", "L"]}, ""),
    "OECD_GDPHRS_GR": ("Labour productivity growth, GDP per hour worked (%)",
                       "Output and productivity", "PDB",
                       {"FREQ": "A", "MEASURE": "GDPHRS", "ACTIVITY": "_T", "TRANSFORMATION": "GY"},
                       {"PRICE_BASE": ["LR", "L", "Q"], "UNIT_MEASURE": ["XDC_H"]}, ""),
    "OECD_ULC_GR": ("Unit labour cost growth, hour based (%)", "Output and productivity", "PDB",
                    {"FREQ": "A", "MEASURE": "ULCH", "ACTIVITY": "_T", "TRANSFORMATION": "GY"},
                    {}, ""),
    "OECD_HRSAV": ("Average annual hours worked per person employed", "Labour", "PDB",
                   {"FREQ": "A", "MEASURE": "HRSAV", "ACTIVITY": "_T", "TRANSFORMATION": "N"},
                   {}, ""),
    "OECD_UNR": ("Unemployment rate, 15+ (%)", "Labour", "UNE",
                 {**_LFS, "MEASURE": "UNE_LF_M", "SEX": "_T", "AGE": "Y_GE15"}, _LFS_PREFER, ""),
    "OECD_UNR_YOUTH": ("Youth unemployment rate, 15-24 (%)", "Labour", "UNE",
                       {**_LFS, "MEASURE": "UNE_LF_M", "SEX": "_T", "AGE": "Y15T24"},
                       _LFS_PREFER, ""),
    "OECD_EMPR": ("Employment rate, 15-64 (%)", "Labour", "EMP",
                  {**_LFS, "MEASURE": "EMP_WAP", "SEX": "_T", "AGE": "Y15T64"}, _LFS_PREFER, ""),
    "OECD_LFPR": ("Labour force participation rate, 15-64 (%)", "Labour", "LF",
                  {**_LFS, "SEX": "_T", "AGE": "Y15T64"}, _LFS_PREFER, ""),
    "OECD_LFPR_F": ("Female labour force participation rate, 15-64 (%)", "Labour", "LF",
                    {**_LFS, "SEX": "F", "AGE": "Y15T64"}, _LFS_PREFER, ""),
    "OECD_WAGE": ("Average annual wage (US$ PPP, constant prices)", "Wages", "WAGE",
                  {"UNIT_MEASURE": "USD_PPP", "PRICE_BASE": "Q"}, {}, ""),
    "OECD_MINWAGE": ("Real hourly minimum wage (US$ PPP, constant prices)", "Wages", "RMW",
                     {"UNIT_MEASURE": "USD_PPP", "PAY_PERIOD": "H"}, {}, ""),
    "OECD_GINI": ("Gini coefficient, disposable income", "Inequality and poverty", "IDD",
                  {**_IDD_TOTAL, "MEASURE": "INC_DISP_GINI"}, _IDD_PREFER,
                  "Income definition since 2012 where available, the earlier one before."),
    "OECD_GINI_MKT": ("Gini coefficient, market income (before taxes and transfers)",
                      "Inequality and poverty", "IDD",
                      {**_IDD_TOTAL, "MEASURE": "INC_MRKT_GINI"}, _IDD_PREFER,
                      "Income definition since 2012 where available, the earlier one before."),
    "OECD_POV": ("Poverty rate, 50% of median disposable income (%)", "Inequality and poverty",
                 "IDD", {**_IDD_TOTAL, "MEASURE": "PR_INC_DISP", "POVERTY_LINE": "PL_50"},
                 _IDD_PREFER, "Income definition since 2012 where available, the earlier one before."),
    "OECD_P90P10": ("P90/P10 disposable income ratio", "Inequality and poverty", "IDD",
                    {**_IDD_TOTAL, "MEASURE": "D9_1_INC_DISP"}, _IDD_PREFER,
                    "Income definition since 2012 where available, the earlier one before."),
    "OECD_PALMA": ("Palma ratio, disposable income", "Inequality and poverty", "IDD",
                   {**_IDD_TOTAL, "MEASURE": "PAL_INC_DISP"}, _IDD_PREFER,
                   "Income definition since 2012 where available, the earlier one before."),
    "OECD_TAX": ("Tax revenue, general government (% of GDP)", "Public finance", "TAX",
                 {"SECTOR": "S13", "STANDARD_REVENUE": "_T", "UNIT_MEASURE": "PT_B1GQ"}, {}, ""),
    "OECD_SOCX": ("Public social expenditure (% of GDP)", "Public finance", "SOCX",
                  {"FREQ": "A", "UNIT_MEASURE": "PT_B1GQ", "EXPEND_SOURCE": "ES10",
                   "SPENDING_TYPE": "_T", "PROGRAMME_TYPE": "_T"}, {}, ""),
    "OECD_HEALTH": ("Current health expenditure (% of GDP)", "Public finance", "SHA",
                    {"FREQ": "A", "MEASURE": "EXP_HEALTH", "UNIT_MEASURE": "PT_B1GQ",
                     "FINANCING_SCHEME": "_T", "FUNCTION": "_T", "MODE_PROVISION": "_T",
                     "PROVIDER": "_T"}, {}, ""),
    "OECD_INFL": ("Consumer price inflation (% change over a year)", "Prices", "CPI",
                  {"FREQ": "A", "METHODOLOGY": "N", "MEASURE": "CPI", "EXPENDITURE": "_T",
                   "TRANSFORMATION": "GY"}, {"ADJUSTMENT": ["N", "S"], "UNIT_MEASURE": ["PA", "PC"]},
                  ""),
}

OECD_MEMBERS = {
    "AUS": "Australia", "AUT": "Austria", "BEL": "Belgium", "CAN": "Canada", "CHL": "Chile",
    "COL": "Colombia", "CRI": "Costa Rica", "CZE": "Czechia", "DNK": "Denmark",
    "EST": "Estonia", "FIN": "Finland", "FRA": "France", "DEU": "Germany", "GRC": "Greece",
    "HUN": "Hungary", "ISL": "Iceland", "IRL": "Ireland", "ISR": "Israel", "ITA": "Italy",
    "JPN": "Japan", "KOR": "Korea", "LVA": "Latvia", "LTU": "Lithuania", "LUX": "Luxembourg",
    "MEX": "Mexico", "NLD": "Netherlands", "NZL": "New Zealand", "NOR": "Norway",
    "POL": "Poland", "PRT": "Portugal", "SVK": "Slovak Republic", "SVN": "Slovenia",
    "ESP": "Spain", "SWE": "Sweden", "CHE": "Switzerland", "TUR": "Türkiye",
    "GBR": "United Kingdom", "USA": "United States",
}


class OECDError(RuntimeError):
    """The OECD API could not be reached or returned no data."""


_lock = threading.Lock()
_last = [0.0]


def _throttle():
    with _lock:
        wait = _last[0] + MIN_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()


def _get(url: str, params: dict, patient: bool = False) -> str:
    """patient=True (weekly refresh job): wait out the rate limit instead of giving up."""
    last = None
    for attempt in range(RETRIES + (3 if patient else 0)):
        _throttle()
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT, headers=HEADERS)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err.__class__.__name__
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code in (403, 429) and ("cf_chl" in r.text or "Just a moment" in r.text):
            r.status_code = 429            # Cloudflare's bot check: same as the rate limit
        if r.status_code == 429:
            if patient:            # weekly job: wait for the hourly allowance to come back
                time.sleep(600)
                continue
            if attempt:
                raise OECDError("The OECD is limiting downloads right now: it allows only a few "
                                "dozen requests an hour from one address, shared by everyone "
                                "using this site. Use the stored copy (switch off live "
                                "download) or try again later.")
            time.sleep(min(float(r.headers.get("Retry-After") or 20), 30))
            continue
        if r.status_code == 404 or "NoResultsFound" in r.text[:200]:
            raise OECDError("The OECD returned no data for that query.")
        if r.status_code >= 500:
            last = f"server error {r.status_code}"
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise OECDError(f"The OECD rejected the query ({r.status_code}: {r.text[:160].strip()}).")
        return r.text
    raise OECDError(f"The OECD API is not responding right now ({last}). Try again in a few minutes.")


def _key(flow: str, fixed: dict) -> str:
    return ".".join(fixed.get(d, "") for d in FLOWS[flow][1])


def _read_csv(text: str) -> pd.DataFrame:
    d = pd.read_csv(io.StringIO(text), dtype={"TIME_PERIOD": str}, low_memory=False)
    if "OBS_VALUE" not in d or "REF_AREA" not in d:
        raise OECDError("The OECD answer did not look like data.")
    d["OBS_VALUE"] = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
    return d.dropna(subset=["OBS_VALUE"])


def _label_col(d: pd.DataFrame, dim: str) -> str | None:
    """In csvfilewithlabels each dimension column is followed by its label column."""
    cols = list(d.columns)
    i = cols.index(dim) if dim in cols else -1
    if 0 <= i < len(cols) - 1 and not cols[i + 1].isupper():
        return cols[i + 1]
    return None


def _year(period: pd.Series) -> pd.Series:
    return pd.to_numeric(period.astype(str).str[:4], errors="coerce")


def _pick(d: pd.DataFrame, prefer: dict) -> pd.DataFrame:
    """Keep one row per country and period, using the preferred dimension values."""
    if prefer:
        rank = pd.Series(0, index=d.index)
        for dim, order in prefer.items():
            if dim in d:
                pos = {v: i for i, v in enumerate(order)}
                rank = rank * 100 + d[dim].map(pos).fillna(len(order))
        d = d.assign(_rank=rank).sort_values("_rank")
    return d.drop_duplicates(["REF_AREA", "TIME_PERIOD"])


def _shape(d: pd.DataFrame, code: str) -> tuple[pd.DataFrame, str]:
    """Rows of one curated series out of a dataflow download: (iso3, country, year, value)."""
    name, _, flow, fixed, prefer, _ = SERIES[code]
    for dim, val in fixed.items():
        if dim in d:
            d = d[d[dim].astype(str) == val]
    if d.empty:
        raise OECDError(f"{code}: the OECD returned no values.")
    d = _pick(d, prefer)
    lab = _label_col(d, "REF_AREA")
    ucol = _label_col(d, "UNIT_MEASURE")
    unit = str(d[ucol].mode().iat[0]) if ucol and d[ucol].notna().any() else ""
    if fixed.get("TRANSFORMATION") == "GY":
        unit = "Percentage change over a year"
    out = pd.DataFrame({"iso3": d["REF_AREA"].astype(str),
                        "country": d[lab].astype(str) if lab else d["REF_AREA"].astype(str),
                        "year": _year(d["TIME_PERIOD"]), "value": d["OBS_VALUE"]})
    out = out.dropna(subset=["year"]).astype({"year": int})
    if out.duplicated(["iso3", "year"]).any():
        out = out.groupby(["iso3", "country", "year"], as_index=False)["value"].mean()
    return out.sort_values(["iso3", "year"]).reset_index(drop=True), unit


def _group_key(flow: str, codes: list[str]) -> str:
    """One SDMX key covering several series of a dataflow ('+' joins values; a dimension
    that any series leaves open stays open)."""
    parts = []
    for dim in FLOWS[flow][1]:
        vals = [SERIES[c][3].get(dim) for c in codes]
        parts.append("" if None in vals else "+".join(dict.fromkeys(vals)))
    return ".".join(parts)


def fetch_many(codes: list[str], start: int = 1960, patient: bool = False
               ) -> tuple[dict[str, tuple[pd.DataFrame, str]], list[str]]:
    """Curated series, one request per OECD dataflow (the OECD allows only a few dozen
    requests an hour from one address). Returns {code: (table, unit)} and problems."""
    unknown = [c for c in codes if c not in SERIES]
    out, errors = {}, [f"{c}: not in the OECD list." for c in unknown]
    flows: dict[str, list[str]] = {}
    for c in codes:
        if c in SERIES:
            flows.setdefault(SERIES[c][2], []).append(c)
    for flow, group in flows.items():
        try:
            text = _get(f"{API}/{FLOWS[flow][0]}/{_group_key(flow, group)}",
                        {"startPeriod": str(start), "format": "csvfilewithlabels",
                         "dimensionAtObservation": "AllDimensions"}, patient)
            d = _read_csv(text)
        except OECDError as err:
            errors += [f"{c}: {err}" for c in group]
            continue
        for c in group:
            try:
                out[c] = _shape(d, c)
            except OECDError as err:
                errors.append(str(err))
    return out, errors


def fetch_series(code: str, start: int = 1960, patient: bool = False) -> tuple[pd.DataFrame, str]:
    """One curated series for every country: (iso3, country, year, value) and its unit."""
    got, errors = fetch_many([code], start, patient)
    if code not in got:
        raise OECDError(errors[0].split(": ", 1)[-1] if errors else "no data")
    return got[code]


# --- stored weekly copy -------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_snapshot(path: Path = SNAPSHOT) -> pd.DataFrame | None:
    """code, iso3, country, year, value, unit."""
    if not path.exists():
        return None
    return pd.read_parquet(path)


def snapshot_date(path: Path = SNAPSHOT) -> str | None:
    p = path.with_suffix(".txt")
    return p.read_text().strip() if p.exists() else None


def build_snapshot(codes=None, start: int = 1960) -> tuple[pd.DataFrame, list[str]]:
    """Download the curated series (12 requests, one per dataflow, paced) into one long
    table."""
    global MIN_GAP
    MIN_GAP = max(MIN_GAP, 10.0)
    got, failed = fetch_many(list(codes or SERIES), start, patient=True)
    if not got:
        raise OECDError("Nothing could be downloaded. " + " ".join(failed))
    snap = pd.concat([t.assign(code=c, unit=u) for c, (t, u) in got.items()], ignore_index=True)
    return snap[["code", "iso3", "country", "year", "value", "unit"]], failed


def _cached(code: str):
    snap = load_snapshot()
    if snap is None:
        return None
    t = snap[snap["code"] == code]
    if t.empty:
        return None
    return t[["iso3", "country", "year", "value"]].reset_index(drop=True), str(t["unit"].iat[0])


def get_series(code: str, live: bool = False) -> tuple[pd.DataFrame, str]:
    """The stored copy when there is one (instant), else the live API."""
    if not live:
        hit = _cached(code)
        if hit is not None:
            return hit
    return fetch_series(code)


def countries() -> pd.DataFrame:
    """iso3, name: every area in the stored copy, OECD members first; else the members."""
    snap = load_snapshot()
    names = dict(OECD_MEMBERS)
    if snap is not None:
        extra = snap.drop_duplicates("iso3").set_index("iso3")["country"].to_dict()
        names.update({k: v for k, v in extra.items() if k not in names})
    t = pd.DataFrame({"iso3": list(names), "name": list(names.values())})
    t["member"] = t["iso3"].isin(list(OECD_MEMBERS))
    return t.sort_values(["member", "name"], ascending=[False, True]).reset_index(drop=True)


def fetch(codes: list[str], iso3: list[str], start: int, end: int, live: bool = False,
          fetch_live=None) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """Wide table (country, iso3, year, one column per series), labels, dictionary entries
    and problems. Series come from the stored copy unless `live`; the rest are downloaded
    with `fetch_live(codes)` (the app passes a cached fetch_many)."""
    if not codes or not iso3:
        raise ValueError("Pick at least one country and one OECD series.")
    got, errors = {}, []
    if not live:
        for c in codes:
            hit = _cached(c)
            if hit is not None:
                got[c] = hit
    todo = [c for c in codes if c not in got]
    if todo:
        more, errs = (fetch_live or fetch_many)(todo)
        got.update(more)
        errors += errs
    frames, units = [], {}
    for code in codes:
        if code in got:
            t, units[code] = got[code]
            frames.append(t[t["iso3"].isin(iso3) & t["year"].between(start, end)].assign(series=code))
    if not frames:
        raise OECDError("Nothing could be downloaded. " + " ".join(errors))
    long = pd.concat(frames, ignore_index=True)
    if long.empty:
        raise OECDError("The OECD has no values for those countries and years.")
    names = long.drop_duplicates("iso3").set_index("iso3")["country"]
    wide = long.pivot_table(index=["iso3", "year"], columns="series", values="value",
                            aggfunc="first").reset_index()
    wide.columns.name = None
    wide.insert(0, "country", wide["iso3"].map(names))
    wide = wide.sort_values(["country", "year"]).reset_index(drop=True)
    labels, meta = {}, {}
    for code in codes:
        if code not in wide.columns:
            continue
        name, topic, flow, fixed, _, note = SERIES[code]
        labels[code] = name
        meta[code] = {"description": f"{name}. OECD dataset {FLOWS[flow][0].split(',')[1]} ({topic}).",
                      "unit": units.get(code, ""), "source": "OECD Data Explorer",
                      "code": f"{FLOWS[flow][0]}/{_key(flow, fixed)}", "notes": note}
    return wide, labels, meta, errors


# --- any Data Explorer query -------------------------------------------------------------

def _query_parts(url: str) -> tuple[str, dict]:
    url = url.strip()
    parts = urlsplit(url if "://" in url else "https://" + url)
    if parts.hostname != HOST or not parts.path.startswith("/public/rest/data/"):
        raise OECDError("Paste a data URL from the OECD Data Explorer: it starts with "
                        "https://sdmx.oecd.org/public/rest/data/ (Developer API → Data query).")
    params = {k: v for k, v in parse_qsl(parts.query) if k not in ("format", "dimensionAtObservation")}
    return f"https://{HOST}{parts.path}", params


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").upper()


def fetch_query(url: str) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """Any OECD Data Explorer data query, as a country-year table. Each combination of
    the dimensions that vary (other than country and period) becomes a column."""
    base, params = _query_parts(url)
    text = _get(base, {**params, "format": "csvfilewithlabels",
                       "dimensionAtObservation": "AllDimensions"})
    d = _read_csv(text)
    cols = list(d.columns)
    stop = cols.index("TIME_PERIOD")
    begin = cols.index("ACTION") + 1 if "ACTION" in cols else 0
    dims = [c for c in cols[begin:stop] if c.isupper() and c not in ("REF_AREA", "STRUCTURE",
                                                                       "STRUCTURE_ID")]
    vary = [c for c in dims if d[c].nunique(dropna=True) > 1]
    flow = urlsplit(base).path.split("/")[4].split(",")
    flow_name = str(d["STRUCTURE_NAME"].iat[0]) if "STRUCTURE_NAME" in d else flow[1] if len(flow) > 1 else ""
    if vary:
        d["_code"] = d[vary].astype(str).agg("_".join, axis=1).map(lambda s: "OECD_" + _slug(s))
        labs = [(_label_col(d, c) or c) for c in vary]
        d["_label"] = d[labs].astype(str).agg(", ".join, axis=1)
    else:
        m = str(d["MEASURE"].iat[0]) if "MEASURE" in d else _slug(flow_name)[:20]
        d["_code"] = "OECD_" + _slug(m)
        ml = _label_col(d, "MEASURE")
        d["_label"] = str(d[ml].iat[0]) if ml else flow_name
    period = d["TIME_PERIOD"].astype(str)
    sub_annual = bool(period.str.len().gt(4).any())
    d["year"] = _year(period)
    lab = _label_col(d, "REF_AREA")
    d["country"] = d[lab].astype(str) if lab else d["REF_AREA"].astype(str)
    g = (d.dropna(subset=["year"])
         .groupby(["REF_AREA", "country", "year", "_code"], as_index=False)["OBS_VALUE"].mean())
    wide = g.pivot_table(index=["REF_AREA", "country", "year"], columns="_code",
                         values="OBS_VALUE").reset_index().rename(columns={"REF_AREA": "iso3"})
    wide.columns.name = None
    wide["year"] = wide["year"].astype(int)
    wide = wide[["country", "iso3", "year", *[c for c in wide.columns
                                              if c not in ("country", "iso3", "year")]]]
    wide = wide.sort_values(["country", "year"]).reset_index(drop=True)
    info = d.drop_duplicates("_code").set_index("_code")
    ucol = _label_col(d, "UNIT_MEASURE")
    labels, meta = {}, {}
    for code in wide.columns[3:]:
        labels[code] = str(info.loc[code, "_label"])
        meta[code] = {"description": f"{labels[code]} ({flow_name}).",
                      "unit": str(info.loc[code, ucol]) if ucol else "",
                      "source": "OECD Data Explorer", "code": base.split("/data/", 1)[1],
                      "notes": "Averaged from sub-annual data to years." if sub_annual else ""}
    problems = ([f"The query returned {len(wide.columns) - 3} series; consider narrowing it in "
                 "the Data Explorer."] if len(wide.columns) - 3 > 40 else [])
    return wide, labels, meta, problems
