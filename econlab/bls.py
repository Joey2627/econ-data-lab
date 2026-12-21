"""BLS (US Bureau of Labor Statistics): employment, unemployment, wages, prices and
productivity, nationally and by state.

The public API works without a key (v1: 25 requests a day, 25 series and 10 years per
request) or with a free key (v2: 500 a day, 50 series, 20 years;
https://data.bls.gov/registrationEngine/), set as BLS_API_KEY. Requests are split to fit
the limits. The popular national series and the state unemployment rates are stored in
the repo (data/bls_snapshot.parquet, refreshed weekly) so they load instantly and do not
use up the daily allowance.

API docs: https://www.bls.gov/developers/
Plain functions, no Streamlit.
"""

from __future__ import annotations

import datetime as dt
import functools
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

from econlab import usgeo
from econlab.fred import AGGREGATIONS, FREQ_NAMES, FREQUENCIES, native_frequency, to_frequency

API_V1 = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
API_V2 = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
TIMEOUT = 60
RETRIES = 3
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)",
           "Content-type": "application/json"}
SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "bls_snapshot.parquet"
LIMITS = {False: (25, 10), True: (50, 20)}   # with key?: (series per request, years per request)

# National series shown first. (title, units)
POPULAR = {
    "LNS14000000": ("Unemployment rate (seasonally adjusted)", "Percent"),
    "LNS11300000": ("Labor force participation rate", "Percent"),
    "LNS12300000": ("Employment-population ratio", "Percent"),
    "LNS14000006": ("Unemployment rate, Black or African American", "Percent"),
    "LNS14027662": ("Unemployment rate, bachelor's degree and higher, 25+", "Percent"),
    "CES0000000001": ("All employees, total nonfarm", "Thousands of jobs"),
    "CES3000000001": ("All employees, manufacturing", "Thousands of jobs"),
    "CES0500000003": ("Average hourly earnings, total private", "Dollars per hour"),
    "CES0500000002": ("Average weekly hours, total private", "Hours"),
    "CUUR0000SA0": ("CPI-U, all items (not seasonally adjusted)", "Index 1982-84=100"),
    "CUSR0000SA0": ("CPI-U, all items (seasonally adjusted)", "Index 1982-84=100"),
    "CUUR0000SA0L1E": ("CPI-U, all items less food and energy", "Index 1982-84=100"),
    "WPUFD4": ("PPI, final demand", "Index Nov 2009=100"),
    "CIU1010000000000I": ("Employment Cost Index, total compensation, civilian", "Index Dec 2005=100"),
    "PRS85006092": ("Labor productivity, nonfarm business (output per hour)",
                    "Percent change from previous quarter, annual rate"),
    "PRS85006112": ("Unit labor costs, nonfarm business",
                    "Percent change from previous quarter, annual rate"),
    "JTS000000000000000JOR": ("Job openings rate (JOLTS)", "Percent"),
    "JTS000000000000000QUR": ("Quits rate (JOLTS)", "Percent"),
}

# State panels: measure: (label, series id template with {f} = 2-digit FIPS, unit)
STATE_MEASURES = {
    "BLS_UR": ("Unemployment rate", "LASST{f}0000000000003", "Percent"),
    "BLS_LFPR": ("Labor force participation rate", "LASST{f}0000000000008", "Percent"),
    "BLS_EPOP": ("Employment-population ratio", "LASST{f}0000000000007", "Percent"),
    "BLS_LF": ("Labor force", "LASST{f}0000000000006", "Persons"),
    "BLS_UNEMP": ("Unemployed persons", "LASST{f}0000000000004", "Persons"),
    "BLS_EMP": ("Employed persons", "LASST{f}0000000000005", "Persons"),
    "BLS_PAYROLL": ("All employees, total nonfarm", "SMS{f}000000000000001", "Thousands of jobs"),
    "BLS_AHE": ("Average hourly earnings, total private (not seasonally adjusted, from 2007)",
                "SMU{f}000000500000003", "Dollars per hour"),
}
SNAPSHOT_STATE = ("BLS_UR",)            # always stored; with a key also the next three
SNAPSHOT_STATE_KEY = ("BLS_UR", "BLS_LFPR", "BLS_EPOP", "BLS_PAYROLL")


class BLSError(RuntimeError):
    """The BLS API could not be reached, refused the request, or has no such series."""


def api_key(explicit: str | None = None) -> str | None:
    return (explicit or os.environ.get("BLS_API_KEY") or "").strip() or None


def clean_id(code: str) -> str:
    c = re.sub(r"\s+", "", str(code)).upper()
    if not re.fullmatch(r"[A-Z0-9]{5,30}", c):
        raise BLSError(f"{code!r} does not look like a BLS series ID (e.g. LNS14000000).")
    return c


def _period_date(year, period: str):
    """M01-M12 monthly, Q01-Q04 quarterly, S01-S02 half-yearly, A01 annual.
    M13, Q05 and S03 are annual averages and are skipped (they are recomputed)."""
    p, n = period[:1], int(period[1:] or 0)
    if p == "M" and 1 <= n <= 12:
        return pd.Timestamp(int(year), n, 1)
    if p == "Q" and 1 <= n <= 4:
        return pd.Timestamp(int(year), 3 * n - 2, 1)
    if p == "S" and n in (1, 2):
        return pd.Timestamp(int(year), 1 if n == 1 else 7, 1)
    if p == "A":
        return pd.Timestamp(int(year), 1, 1)
    return None


def _post(ids: list[str], start: int, end: int, key: str | None) -> dict:
    body = {"seriesid": ids, "startyear": str(start), "endyear": str(end)}
    if key:
        body["registrationkey"] = key
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(2 * attempt)
        try:
            r = requests.post(API_V2 if key else API_V1, json=body, headers=HEADERS,
                              timeout=TIMEOUT)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err.__class__.__name__
            continue
        if r.status_code >= 500:
            last = f"server error {r.status_code}"
            continue
        try:
            j = r.json()
        except ValueError:
            last = f"answered {r.status_code} without data"
            continue
        if j.get("status") != "REQUEST_SUCCEEDED":
            msg = " ".join(j.get("message") or []) or str(j.get("status"))
            if "threshold" in msg.lower() or "daily" in msg.lower():
                raise BLSError("The daily BLS download allowance is used up"
                               + (" for this key." if key else
                                  " (25 requests a day without a key). Add a free BLS API key "
                                  "to get 500 a day, or try again tomorrow."))
            raise BLSError(f"The BLS refused the request: {msg}")
        return j
    raise BLSError(f"The BLS API is not responding right now ({last}). Try again in a few minutes.")


def _chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def fetch_live(ids: list[str], start: int, end: int, key: str | None = None
               ) -> tuple[dict[str, pd.Series], list[str]]:
    """Each series as a dated Series; requests split to fit the API limits."""
    key = api_key(key)
    per, span = LIMITS[bool(key)]
    years = [(y, min(y + span - 1, end)) for y in range(start, end + 1, span)]
    points: dict[str, list] = {i: [] for i in ids}
    seen: set[str] = set()
    for group in _chunks(list(ids), per):
        for a, b in years:
            j = _post(group, a, b, key)
            for s in j.get("Results", {}).get("series", []):
                sid = s.get("seriesID")
                for obs in s.get("data", []):
                    d = _period_date(obs.get("year"), str(obs.get("period", "")))
                    v = pd.to_numeric(str(obs.get("value", "")).replace(",", ""), errors="coerce")
                    if d is not None and pd.notna(v):
                        points.setdefault(sid, []).append((d, float(v)))
                        seen.add(sid)
    out, missing = {}, []
    for sid in ids:
        if sid in seen:
            s = pd.Series(dict(points[sid]), name=sid).sort_index()
            s.index.name = "date"
            out[sid] = s[~s.index.duplicated()]
        else:
            missing.append(f"{sid}: no data (check the series ID and the years).")
    return out, missing


# --- stored weekly copy -------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_snapshot(path: Path = SNAPSHOT) -> pd.DataFrame | None:
    """series_id, date, value."""
    if not path.exists():
        return None
    t = pd.read_parquet(path)
    t["date"] = pd.to_datetime(t["date"])
    return t


def snapshot_date(path: Path = SNAPSHOT) -> str | None:
    p = path.with_suffix(".txt")
    return p.read_text().strip() if p.exists() else None


def snapshot_ids(key: str | None = None) -> list[str]:
    states = SNAPSHOT_STATE_KEY if api_key(key) else SNAPSHOT_STATE
    return list(POPULAR) + [STATE_MEASURES[m][1].format(f=f) for m in states
                            for f in usgeo.STATES]


def build_snapshot(key: str | None = None, start: int = 2000) -> tuple[pd.DataFrame, list[str]]:
    """Popular national series and state panels, as one long table. Without a key this
    uses about 12 of the 25 daily requests."""
    end = dt.date.today().year
    got, missing = fetch_live(snapshot_ids(key), start, end, key)
    rows = [pd.DataFrame({"series_id": sid, "date": s.index, "value": s.values})
            for sid, s in got.items()]
    if not rows:
        raise BLSError("Nothing could be downloaded.")
    return pd.concat(rows, ignore_index=True), missing


def get_many(ids: list[str], start: int, end: int, key: str | None = None
             ) -> tuple[dict[str, pd.Series], list[str]]:
    """Stored copy first (when it covers the start year), then the live API."""
    out, todo = {}, []
    snap = load_snapshot()
    for sid in ids:
        t = snap[snap["series_id"] == sid] if snap is not None else None
        if t is not None and not t.empty and t["date"].dt.year.min() <= start:
            s = t.set_index("date")["value"].rename(sid)
            out[sid] = s[(s.index.year >= start) & (s.index.year <= end)]
        else:
            todo.append(sid)
    problems = []
    if todo:
        live, problems = fetch_live(todo, start, end, key)
        out.update(live)
    return out, problems


def fetch(ids: list[str], start: int, end: int | None = None, freq: str = "A",
          how: str = "mean", key: str | None = None
          ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """National (or any) BLS series side by side, like fred.fetch: a `year` column for
    annual data, else `date`. Returns (table, labels, dictionary entries, problems)."""
    ids = list(dict.fromkeys(clean_id(i) for i in ids if str(i).strip()))
    if not ids:
        raise ValueError("Pick at least one BLS series.")
    end = end or dt.date.today().year
    got, problems = get_many(ids, int(start), int(end), key)
    frames, labels, meta = [], {}, {}
    for sid in ids:
        if sid not in got or got[sid].dropna().empty:
            continue
        raw = got[sid]
        native = native_frequency(raw)
        frames.append(to_frequency(raw, freq, how))
        title, unit = POPULAR.get(sid, (sid, ""))
        fq = FREQUENCIES.get(freq, freq)
        labels[sid] = title
        meta[sid] = {"description": title, "unit": unit,
                     "source": "US Bureau of Labor Statistics", "code": sid,
                     "notes": (f"Published {FREQ_NAMES.get(native, native).lower()}"
                               + (f"; {AGGREGATIONS[how].lower()} to {fq.lower()} data"
                                  if freq != "native" and native != freq else "") + ".")}
    if not frames:
        raise BLSError("Nothing could be downloaded. " + " ".join(problems))
    wide = pd.concat(frames, axis=1).sort_index()
    wide.index.name = "date"
    wide = wide.dropna(how="all").reset_index()
    if freq == "A":
        wide.insert(0, "year", wide.pop("date").dt.year.astype(int))
    return wide, labels, meta, problems


def fetch_states(measures: list[str], fips: list[str] | None = None, start: int = 2000,
                 end: int | None = None, key: str | None = None
                 ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """State-year panel (annual averages of the monthly data): state, state_abbr, fips,
    year and one column per measure."""
    if not measures:
        raise ValueError("Pick at least one measure.")
    fips = [str(f).zfill(2) for f in (fips or list(usgeo.STATES))]
    end = end or dt.date.today().year
    want = {STATE_MEASURES[m][1].format(f=f): (m, f) for m in measures for f in fips}
    got, problems = get_many(list(want), int(start), int(end), key)
    rows = []
    for sid, s in got.items():
        m, f = want[sid]
        a = s.groupby(s.index.year).agg(["mean", "size"])
        if native_frequency(s) == "M":     # past years with a gap are kept (e.g. October
            last = a.index.max()           # 2025, lost in the shutdown); the latest year
            a = a[(a["size"] >= 12) | ((a.index < last) & (a["size"] >= 9))]  # once complete
        rows.append(pd.DataFrame({"fips": f, "year": a.index.astype(int), "measure": m,
                                  "value": a["mean"].values}))
    if not rows:
        raise BLSError("Nothing could be downloaded. " + " ".join(problems[:3]))
    long = pd.concat(rows, ignore_index=True)
    wide = long.pivot_table(index=["fips", "year"], columns="measure", values="value").reset_index()
    wide.columns.name = None
    wide = usgeo.add_state_columns(wide).sort_values(["state", "year"]).reset_index(drop=True)
    labels, meta = {}, {}
    for m in measures:
        if m not in wide:
            continue
        lab, tmpl, unit = STATE_MEASURES[m]
        labels[m] = lab
        meta[m] = {"description": f"{lab}, by state.", "unit": unit,
                   "source": "US Bureau of Labor Statistics"
                             + (" (LAUS)" if tmpl.startswith("LA") else " (CES)"),
                   "code": tmpl.replace("{f}", "ss"),
                   "notes": "Annual average of the monthly figures. A past year with a gap "
                            "is averaged over the months available (October 2025 was not "
                            "collected during the federal shutdown); the latest year appears "
                            "once all 12 months are out."}
    if len(problems) > 5:
        problems = problems[:5] + [f"... and {len(problems) - 5} more series without data."]
    return wide, labels, meta, problems
