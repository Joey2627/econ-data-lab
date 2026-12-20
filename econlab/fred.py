"""FRED (Federal Reserve Bank of St. Louis): US and global macro and financial series.

Two ways in:
- with a free API key (https://fred.stlouisfed.org/docs/api/api_key.html), set as the
  FRED_API_KEY environment variable or Streamlit secret: the official API, which also
  gives search, titles, units and notes;
- without a key: the public CSV download, with the ALFRED mirror as a fallback
  (the main site blocks some cloud servers).

Plain functions, no Streamlit: the app wraps them in its own cache.
"""

from __future__ import annotations

import io
import os
import re
import time

import pandas as pd
import requests

API = "https://api.stlouisfed.org/fred"
CSV_URLS = ("https://fred.stlouisfed.org/graph/fredgraph.csv",
            "https://alfred.stlouisfed.org/graph/alfredgraph.csv")
TIMEOUT = 25
RETRIES = 3
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)"}

# Shown first in the picker. (title, units, native frequency)
POPULAR = {
    "GDPC1": ("Real gross domestic product", "Billions of chained 2017 dollars", "Q"),
    "A191RL1Q225SBEA": ("Real GDP growth (annualized)", "Percent change", "Q"),
    "GDPPOT": ("Real potential GDP", "Billions of chained 2017 dollars", "Q"),
    "UNRATE": ("Unemployment rate", "Percent", "M"),
    "PAYEMS": ("All employees, total nonfarm", "Thousands of persons", "M"),
    "CPIAUCSL": ("Consumer price index, all urban consumers", "Index 1982-1984=100", "M"),
    "CPILFESL": ("Core CPI (less food and energy)", "Index 1982-1984=100", "M"),
    "PCEPI": ("PCE price index", "Index 2017=100", "M"),
    "FEDFUNDS": ("Effective federal funds rate", "Percent", "M"),
    "DGS10": ("10-year Treasury yield", "Percent", "D"),
    "DGS2": ("2-year Treasury yield", "Percent", "D"),
    "T10Y2Y": ("10-year minus 2-year Treasury spread", "Percent", "D"),
    "M2SL": ("M2 money stock", "Billions of dollars", "M"),
    "INDPRO": ("Industrial production index", "Index 2017=100", "M"),
    "HOUST": ("Housing starts", "Thousands of units", "M"),
    "UMCSENT": ("University of Michigan consumer sentiment", "Index 1966:Q1=100", "M"),
    "DTWEXBGS": ("Nominal broad US dollar index", "Index Jan 2006=100", "D"),
    "DEXUSEU": ("US dollars to one euro", "US dollars per euro", "D"),
    "DCOILWTICO": ("Crude oil price, WTI", "Dollars per barrel", "D"),
    "DCOILBRENTEU": ("Crude oil price, Brent", "Dollars per barrel", "D"),
    "GFDEGDQ188S": ("Federal debt, % of GDP", "Percent of GDP", "Q"),
    "VIXCLS": ("VIX volatility index", "Index", "D"),
    "SP500": ("S&P 500 index", "Index", "D"),
    "MORTGAGE30US": ("30-year fixed mortgage rate", "Percent", "W"),
    "PCOPPUSDM": ("Global price of copper", "US dollars per metric ton", "M"),
    "PCOCOUSDM": ("Global price of cocoa", "US dollars per metric ton", "M"),
    "PWHEAMTUSDM": ("Global price of wheat", "US dollars per metric ton", "M"),
}

FREQUENCIES = {"A": "Annual", "Q": "Quarterly", "M": "Monthly", "native": "As published"}
AGGREGATIONS = {"mean": "Average over the period", "last": "End of period",
                "sum": "Sum over the period", "first": "Start of period"}


_BLOCKED: set[str] = set()   # CSV hosts that refused us; skipped for the rest of the process


class FredError(RuntimeError):
    """FRED could not be reached, or the series does not exist."""


def api_key(explicit: str | None = None) -> str | None:
    return (explicit or os.environ.get("FRED_API_KEY") or "").strip() or None


def _clean_code(code: str) -> str:
    code = code.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_.]{1,40}", code):
        raise FredError(f"{code!r} is not a FRED series code.")
    return code


def _request(url: str, params: dict) -> requests.Response:
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(1.5 * attempt)
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT, headers=HEADERS)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err.__class__.__name__
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"server error {r.status_code}"
            continue
        return r
    raise FredError(f"FRED is not responding ({last}). Try again in a few minutes.")


def _from_api(code: str, key: str, start: str | None, end: str | None) -> pd.Series:
    params = {"series_id": code, "api_key": key, "file_type": "json"}
    if start:
        params["observation_start"] = start
    if end:
        params["observation_end"] = end
    r = _request(f"{API}/series/observations", params)
    if r.status_code == 400:
        msg = r.json().get("error_message", "") if r.headers.get("content-type", "").startswith(
            "application/json") else r.text[:200]
        raise FredError(f"{code}: {msg or 'not found'}")
    r.raise_for_status()
    obs = r.json().get("observations", [])
    s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs}, dtype="object")
    return pd.to_numeric(s.replace(".", None), errors="coerce").rename(code)


def _from_csv(code: str, start: str | None, end: str | None) -> pd.Series:
    params = {"id": code}
    if start:
        params["cosd"] = start
    if end:
        params["coed"] = end
    problems = []
    urls = [u for u in CSV_URLS if u not in _BLOCKED] or list(CSV_URLS)
    for url in urls:
        try:
            r = _request(url, params)
        except FredError as err:
            problems.append(str(err))
            continue
        if r.status_code == 404:
            raise FredError(f"{code}: no such FRED series.")
        if r.status_code != 200 or not r.text.lstrip().startswith(("observation_date", "DATE", "date")):
            problems.append(f"{url.split('/')[2]} answered {r.status_code}")
            if r.status_code in (401, 403) and url != urls[-1]:
                _BLOCKED.add(url)
            continue
        t = pd.read_csv(io.StringIO(r.text))
        t = t.rename(columns={t.columns[0]: "date"})
        col = t.columns[1]               # ALFRED adds the vintage: UNRATE_20261220
        s = pd.to_numeric(t[col].replace(".", None), errors="coerce")
        s.index = pd.to_datetime(t["date"])
        return s.rename(code)
    raise FredError(f"{code}: FRED could not be reached ({'; '.join(problems)}). "
                    "Adding a free FRED API key usually fixes this.")


def fetch_series(code: str, start: str | None = None, end: str | None = None,
                 key: str | None = None) -> pd.Series:
    """One series at its native frequency, indexed by date."""
    code = _clean_code(code)
    key = api_key(key)
    s = _from_api(code, key, start, end) if key else _from_csv(code, start, end)
    s = s.dropna()
    if s.empty:
        raise FredError(f"{code}: no observations in that period.")
    return s.sort_index()


def native_frequency(s: pd.Series) -> str:
    """D, W, M, Q or A from the spacing of the dates."""
    if len(s) < 3:
        return "A"
    gap = pd.Series(s.index).diff().dt.days.median()
    return "D" if gap < 4 else "W" if gap < 10 else "M" if gap < 40 else "Q" if gap < 120 else "A"


def to_frequency(s: pd.Series, freq: str = "A", how: str = "mean") -> pd.Series:
    """Aggregate to annual, quarterly or monthly ('native' leaves it as is).

    A period is kept only if it has values (an average of one week is still an average,
    but we do not invent a value for an empty quarter)."""
    if freq == "native":
        return s
    rule = {"A": "YS", "Q": "QS", "M": "MS"}[freq]
    g = s.resample(rule)
    out = {"mean": g.mean, "last": g.last, "first": g.first, "sum": g.sum}[how]()
    counts = g.count()
    return out[counts > 0]


def series_info(code: str, key: str | None = None) -> dict:
    """Title, units, frequency and notes (notes need an API key)."""
    code = _clean_code(code)
    key = api_key(key)
    base = POPULAR.get(code)
    info = {"title": base[0] if base else code, "units": base[1] if base else "",
            "frequency": base[2] if base else "", "notes": ""}
    if key:
        try:
            r = _request(f"{API}/series", {"series_id": code, "api_key": key, "file_type": "json"})
            if r.ok:
                rec = (r.json().get("seriess") or [{}])[0]
                info = {"title": rec.get("title", info["title"]),
                        "units": rec.get("units", info["units"]),
                        "frequency": rec.get("frequency_short", info["frequency"]),
                        "notes": " ".join(str(rec.get("notes", "")).split())}
        except FredError:
            pass
    return info


def search(text: str, key: str | None = None, limit: int = 40) -> pd.DataFrame:
    """Full-text search of FRED (needs an API key)."""
    key = api_key(key)
    if not key:
        raise FredError("Searching FRED needs an API key.")
    r = _request(f"{API}/series/search", {"search_text": text, "api_key": key, "file_type": "json",
                                          "limit": limit, "order_by": "popularity",
                                          "sort_order": "desc"})
    r.raise_for_status()
    rows = [{"code": s["id"], "title": s.get("title", ""), "units": s.get("units_short", ""),
             "frequency": s.get("frequency_short", ""),
             "period": f"{s.get('observation_start', '')[:4]}–{s.get('observation_end', '')[:4]}"}
            for s in r.json().get("seriess", [])]
    return pd.DataFrame(rows, columns=["code", "title", "units", "frequency", "period"])


def fetch(codes: list[str], start: str | None = None, end: str | None = None, freq: str = "A",
          how: str = "mean", key: str | None = None
          ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """Several series side by side. Returns (table, labels, dictionary entries, problems).

    A series that fails is reported in `problems` and the rest are still returned.

    Annual data get a `year` column (integers, so they merge with World Bank and IMF
    data); quarterly and monthly data a `date` column.
    """
    codes = list(dict.fromkeys(_clean_code(c) for c in codes if c.strip()))
    if not codes:
        raise ValueError("Pick at least one FRED series.")
    from concurrent.futures import ThreadPoolExecutor
    frames, labels, meta, errors = [], {}, {}, []
    with ThreadPoolExecutor(min(6, len(codes))) as ex:
        futures = {c: ex.submit(fetch_series, c, start, end, key) for c in codes}
    for code in codes:
        try:
            raw = futures[code].result()
        except FredError as err:
            errors.append(str(err))
            continue
        native = native_frequency(raw)
        frames.append(to_frequency(raw, freq, how))
        info = series_info(code, key)
        fq = FREQUENCIES.get(freq, freq)
        labels[code] = info["title"]
        meta[code] = {"description": info["notes"], "unit": info["units"],
                      "source": "FRED, Federal Reserve Bank of St. Louis",
                      "code": code,
                      "notes": (f"Published {FREQ_NAMES.get(native, native).lower()}"
                                + (f"; {AGGREGATIONS[how].lower()} to {fq.lower()} data"
                                   if freq != "native" and native != freq else "") + ".")}
    if not frames:
        raise FredError("Nothing could be downloaded. " + " ".join(errors))
    wide = pd.concat(frames, axis=1).sort_index()
    wide.index.name = "date"
    wide = wide.dropna(how="all").reset_index()
    if freq == "A":
        wide.insert(0, "year", wide.pop("date").dt.year.astype(int))
    return wide, labels, meta, errors


FREQ_NAMES = {"D": "Daily", "W": "Weekly", "M": "Monthly", "Q": "Quarterly", "A": "Annual"}
