"""IMF DataMapper: World Economic Outlook and other IMF datasets, by country and year.

The WEO series include IMF projections for the next five or so years, flagged in the
data dictionary. The API returns every country for an indicator, so one request per
indicator is cached and filtered here. The indicator and country lists are stored in
the repo (data/imf_*.csv) so the picker works even when the API is down.

API docs: https://www.imf.org/external/datamapper/api/help
Plain functions, no Streamlit.
"""

from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://www.imf.org/external/datamapper/api/v1"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDICATORS_FILE = DATA_DIR / "imf_indicators.csv"
COUNTRIES_FILE = DATA_DIR / "imf_countries.csv"
TIMEOUT = 30
RETRIES = 4
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)"}

# World Economic Outlook headline series, shown first.
POPULAR = ["NGDP_RPCH", "NGDPDPC", "PPPPC", "NGDPD", "PCPIPCH", "PCPIEPCH", "LUR",
           "GGXWDG_NGDP", "GGXCNL_NGDP", "BCA_NGDPD", "LP", "PPPSH"]


class IMFError(RuntimeError):
    """The IMF API could not be reached or returned no data."""


def _clean(text) -> str:
    return " ".join(str(text or "").split())


def _get(path: str, params: dict | None = None) -> dict:
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(min(1.5 * 2 ** (attempt - 1), 6))
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=TIMEOUT, headers=HEADERS)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err.__class__.__name__
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"server error {r.status_code}"
            continue
        try:
            return r.json()
        except ValueError:
            last = f"answered {r.status_code} without data"
    raise IMFError(f"The IMF API is not responding right now ({last}). Try again in a few minutes.")


def indicators() -> pd.DataFrame:
    """code, name, description, unit, source, dataset."""
    if INDICATORS_FILE.exists():
        t = pd.read_csv(INDICATORS_FILE, keep_default_na=False)
    else:
        t = download_indicators()
    t["name"] = t["name"].map(_clean)
    return t


def download_indicators() -> pd.DataFrame:
    recs = _get("indicators").get("indicators", {})
    rows = [{"code": k, "name": _clean(v.get("label")), "description": _clean(v.get("description")),
             "unit": _clean(v.get("unit")), "source": _clean(v.get("source")),
             "dataset": _clean(v.get("dataset"))}
            for k, v in recs.items() if k and v and v.get("label")]
    return pd.DataFrame(rows).sort_values("name").reset_index(drop=True)


def countries() -> pd.DataFrame:
    """iso3, name."""
    if COUNTRIES_FILE.exists():
        return pd.read_csv(COUNTRIES_FILE, keep_default_na=False)
    return download_countries()


def download_countries() -> pd.DataFrame:
    recs = _get("countries").get("countries", {})
    return (pd.DataFrame([{"iso3": k, "name": _clean(v.get("label"))}
                          for k, v in recs.items() if v and v.get("label")])
            .sort_values("name").reset_index(drop=True))


def fetch_indicator(code: str) -> pd.DataFrame:
    """Every country and year for one indicator: iso3, year, value."""
    values = _get(code).get("values", {}).get(code)
    if not values:
        raise IMFError(f"{code}: the IMF returned no data for this indicator.")
    rows = [(iso, int(y), v) for iso, series in values.items() for y, v in (series or {}).items()
            if str(y).isdigit()]
    t = pd.DataFrame(rows, columns=["iso3", "year", "value"])
    t["value"] = pd.to_numeric(t["value"], errors="coerce")
    return t.dropna(subset=["value"])


def last_actual_year(source: str) -> int | None:
    """WEO data after the edition's year are projections ('World Economic Outlook (October 2026)')."""
    import re
    m = re.search(r"(19|20)\d{2}", source or "")
    return int(m.group(0)) - 1 if m else None


def fetch(codes: list[str], iso3: list[str], start: int, end: int, fetch_one=None
          ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """Wide table (country, iso3, year, one column per indicator), labels, dictionary
    entries and problems. `fetch_one` lets the app pass a cached fetch_indicator."""
    if not codes or not iso3:
        raise ValueError("Pick at least one country and one indicator.")
    fetch_one = fetch_one or fetch_indicator
    cat = indicators().set_index("code")
    names = countries().set_index("iso3")["name"]
    frames, errors = [], []
    with ThreadPoolExecutor(min(6, len(codes))) as ex:
        futures = {c: ex.submit(fetch_one, c) for c in codes}
    for code, f in futures.items():
        try:
            t = f.result()
        except Exception as err:
            errors.append(str(err))
            continue
        t = t[t["iso3"].isin(iso3) & t["year"].between(start, end)]
        frames.append(t.assign(indicator=code))
    if not frames:
        raise IMFError("Nothing could be downloaded. " + " ".join(errors))
    long = pd.concat(frames, ignore_index=True)
    wide = long.pivot_table(index=["iso3", "year"], columns="indicator", values="value",
                            aggfunc="first").reset_index()
    wide.columns.name = None
    wide.insert(0, "country", wide["iso3"].map(names).fillna(wide["iso3"]))
    wide = wide.sort_values(["country", "year"]).reset_index(drop=True)
    labels, meta = {}, {}
    this_year = dt.date.today().year
    for code in codes:
        if code not in wide.columns:
            continue
        row = cat.loc[code] if code in cat.index else None
        get = (lambda k: str(row[k]) if row is not None and k in row.index else "")
        labels[code] = get("name") or code
        cut = last_actual_year(get("source"))
        proj = (f"Values after {cut} are IMF projections." if cut and cut < this_year + 10 and
                get("dataset") == "WEO" else "")
        meta[code] = {"description": get("description"), "unit": get("unit"),
                      "source": "IMF DataMapper" + (f", {get('source')}" if get("source") else ""),
                      "code": code, "notes": proj}
    return wide, labels, meta, errors
