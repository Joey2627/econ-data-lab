"""US Census Bureau: household survey data from the American Community Survey (ACS) and
business data from County Business Patterns (CBP), by state or county and year.

Needs a free API key (https://api.census.gov/data/key_signup.html), set as
CENSUS_API_KEY or typed in the app.

- ACS 5-year estimates (2009 on; every state and county) or 1-year estimates (2005 on;
  places of 65,000+ people; no standard 2020 release). Ready-made indicators such as the
  poverty rate are computed from the underlying counts; any other ACS variable can be
  added by its code (e.g. B05006_001E).
- CBP (2012 on): establishments, employment and annual payroll, all industries.

The Census marks unavailable estimates with large negative codes (-666666666 etc.);
they become missing values.

API docs: https://www.census.gov/data/developers/guidance/api-user-guide.html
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

API = "https://api.census.gov/data"
TIMEOUT = 60
RETRIES = 3
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)"}
SURVEYS = {"acs5": "ACS 5-year estimates", "acs1": "ACS 1-year estimates"}
FIRST_YEAR = {"acs5": 2009, "acs1": 2005, "cbp": 2012}
GEO_LEVELS = {"state": "States", "county": "Counties"}

# code: (label, numerator variables, denominator variable or None, unit, first year)
ACS_INDICATORS = {
    "ACS_POP": ("Total population", ["B01003_001E"], None, "Persons", 2009),
    "ACS_MEDAGE": ("Median age", ["B01002_001E"], None, "Years", 2009),
    "ACS_MEDINC": ("Median household income", ["B19013_001E"], None,
                   "Dollars (inflation-adjusted to the survey year)", 2009),
    "ACS_PCINC": ("Per capita income", ["B19301_001E"], None,
                  "Dollars (inflation-adjusted to the survey year)", 2009),
    "ACS_GINI": ("Gini index of income inequality", ["B19083_001E"], None, "Index, 0-1", 2009),
    "ACS_POVRATE": ("Poverty rate (%)", ["B17001_002E"], "B17001_001E",
                    "Percent of people whose poverty status is determined", 2009),
    "ACS_UNRATE": ("Unemployment rate, 16+ (%)", ["B23025_005E"], "B23025_003E",
                   "Percent of the civilian labor force", 2011),
    "ACS_LFPR": ("Labor force participation rate, 16+ (%)", ["B23025_002E"], "B23025_001E",
                 "Percent of population 16+", 2011),
    "ACS_BACH": ("Bachelor's degree or higher, 25+ (%)",
                 ["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"], "B15003_001E",
                 "Percent of population 25+", 2012),
    "ACS_FOREIGN": ("Foreign-born population (%)", ["B05002_013E"], "B05002_001E",
                    "Percent of population", 2009),
    "ACS_OWNER": ("Homeownership rate (%)", ["B25003_002E"], "B25003_001E",
                  "Percent of occupied housing units", 2009),
    "ACS_RENT": ("Median gross rent", ["B25064_001E"], None, "Dollars per month", 2009),
    "ACS_HOMEVAL": ("Median home value, owner-occupied", ["B25077_001E"], None, "Dollars", 2009),
}
CBP_VARS = {"CBP_ESTAB": ("ESTAB", "Number of establishments", "Establishments"),
            "CBP_EMP": ("EMP", "Paid employees (mid-March)", "Employees"),
            "CBP_PAYANN": ("PAYANN", "Annual payroll", "Thousands of dollars")}
_VAR = re.compile(r"[A-Z][A-Z0-9]{2,}_\d{3}[A-Z]{1,2}")


class CensusError(RuntimeError):
    """The Census API could not be reached, refused the request or has no data."""


def api_key(explicit: str | None = None) -> str | None:
    return (explicit or os.environ.get("CENSUS_API_KEY") or "").strip() or None


def _need_key(key):
    key = api_key(key)
    if not key:
        raise CensusError("The Census API needs a free key: get one at "
                          "https://api.census.gov/data/key_signup.html and paste it in the "
                          "Census key box (or set CENSUS_API_KEY).")
    return key


def _get(path: str, params: dict, key: str | None) -> pd.DataFrame:
    """A Census API table (first row = header) as a DataFrame of strings."""
    key = _need_key(key)
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(2 * attempt)
        try:
            r = requests.get(f"{API}/{path}", params={**params, "key": key}, timeout=TIMEOUT,
                             headers=HEADERS)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err.__class__.__name__
            continue
        if r.status_code >= 500:
            last = f"server error {r.status_code}"
            continue
        if r.status_code == 204 or not r.text.strip():
            raise CensusError("no data for this selection")
        text = r.text.lstrip()
        if text.startswith("<"):
            if "Invalid Key" in text or "Missing Key" in text:
                raise CensusError("The Census API did not accept the key. Check it, or get one "
                                  "at https://api.census.gov/data/key_signup.html.")
            if r.status_code == 404:
                raise CensusError("not released for this year")
            raise CensusError(f"unexpected answer ({r.status_code})")
        if r.status_code != 200:
            raise CensusError(text[:200].strip())
        try:
            rows = r.json()
        except ValueError:
            raise CensusError(f"unexpected answer: {text[:120]}")
        if not rows or len(rows) < 2:
            raise CensusError("no data for this selection")
        return pd.DataFrame(rows[1:], columns=rows[0])
    raise CensusError(f"The Census API is not responding right now ({last}). Try again later.")


def _numbers(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return v.mask(v <= -111111111)          # annotation codes such as -666666666


def _geo(level: str, states: list[str] | None) -> dict:
    if level == "state":
        return {"for": "state:" + (",".join(states) if states else "*")}
    if level == "county":
        return {"for": "county:*", **({"in": "state:" + ",".join(states)} if states else {})}
    raise ValueError("level must be 'state' or 'county'")


def _ids(t: pd.DataFrame, level: str) -> pd.DataFrame:
    """fips plus names, from the geography columns the API appends."""
    if level == "state":
        out = pd.DataFrame({"fips": t["state"].astype(str).str.zfill(2)})
        return usgeo.add_state_columns(out)
    fips = t["state"].astype(str).str.zfill(2) + t["county"].astype(str).str.zfill(3)
    name = t["NAME"].astype(str) if "NAME" in t else fips   # "Autauga County, Alabama": unique
    return pd.DataFrame({"county": name.values, "state": t["state"].map(usgeo.state_name).values,
                         "fips": fips.values})


def check_codes(codes: list[str]) -> list[str]:
    out = []
    for c in codes:
        c = str(c).strip().upper()
        if c and not _VAR.fullmatch(c):
            raise CensusError(f"{c!r} does not look like an ACS variable code (e.g. B05006_001E).")
        if c:
            out.append(c)
    return out


def variable_label(code: str, year: int, survey: str = "acs5") -> str:
    """The Census label of an ACS variable (no key needed); the code if it can't be read."""
    try:
        r = requests.get(f"{API}/{year}/acs/{survey}/variables/{code}.json", timeout=20,
                         headers=HEADERS)
        j = r.json()
        return (j.get("concept", "").title() + ": " + j.get("label", "").replace("!!", " › ")
                ).strip(": ") or code
    except Exception:
        return code


def acs(indicators: list[str], extra: list[str] | None = None, years: tuple[int, int] = (2015, 2022),
        level: str = "state", states: list[str] | None = None, survey: str = "acs5",
        key: str | None = None
        ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """ACS panel: one row per state (or county) and year."""
    extra = check_codes(extra or [])
    if not indicators and not extra:
        raise ValueError("Pick at least one indicator or type an ACS variable code.")
    raw = sorted({v for i in indicators for v in
                  ACS_INDICATORS[i][1] + ([ACS_INDICATORS[i][2]] if ACS_INDICATORS[i][2] else [])}
                 | set(extra))
    first = max(FIRST_YEAR[survey], int(years[0]))
    frames, problems = [], []
    for year in range(first, int(years[1]) + 1):
        if survey == "acs1" and year == 2020:
            problems.append("2020: no standard ACS 1-year release (pandemic).")
            continue
        parts = []
        try:
            for chunk in [raw[i:i + 45] for i in range(0, len(raw), 45)]:
                parts.append(_get(f"{year}/acs/{survey}",
                                  {"get": ",".join(["NAME", *chunk]), **_geo(level, states)}, key))
        except CensusError as err:
            if "key" in str(err).lower():
                raise
            problems.append(f"{year}: {err}.")
            continue
        t = parts[0]
        for p in parts[1:]:
            t = t.merge(p, on=[c for c in p.columns if c in ("NAME", "state", "county")])
        out = _ids(t, level)
        for i in indicators:
            label, num, den, unit, since = ACS_INDICATORS[i]
            if year < since:
                out[i] = float("nan")
                continue
            n = sum(_numbers(t[v]) for v in num)
            out[i] = (100 * n / _numbers(t[den])).values if den else n.values
        for c in extra:
            out[c] = _numbers(t[c]).values
        frames.append(out.assign(year=year))
    if not frames:
        raise CensusError("Nothing could be downloaded. " + " ".join(problems))
    wide = pd.concat(frames, ignore_index=True)
    order = [c for c in ("state", "state_abbr", "county", "fips") if c in wide] + ["year"]
    wide = wide[order + [c for c in wide.columns if c not in order]]
    wide = wide.sort_values([order[0], "year"]).reset_index(drop=True)
    overlap = ("Each value is a 5-year estimate (e.g. 2022 = 2018-2022), so consecutive years "
               "overlap: use non-overlapping years or allow for this in standard errors."
               if survey == "acs5" else "One-year estimate (places of 65,000+ people).")
    labels, meta = {}, {}
    for i in indicators:
        label, num, den, unit, since = ACS_INDICATORS[i]
        labels[i] = label
        formula = (f"100 × ({' + '.join(num)}) / {den}" if den else num[0])
        meta[i] = {"description": f"{label}. ACS variable(s): {formula}.", "unit": unit,
                   "source": f"US Census Bureau, {SURVEYS[survey]}", "code": formula,
                   "notes": overlap + (f" Available from {since}." if since > FIRST_YEAR[survey]
                                       else "")}
    for c in extra:
        labels[c] = variable_label(c, int(years[1]), survey)
        meta[c] = {"description": labels[c], "unit": "", "code": c, "notes": overlap,
                   "source": f"US Census Bureau, {SURVEYS[survey]}"}
    return wide, labels, meta, problems


# CBP changes its industry variable with each NAICS revision; try them in turn.
_CBP_FILTERS = ({"NAICS2022": "00", "LFO": "001", "EMPSZES": "001"},
                {"NAICS2017": "00", "LFO": "001", "EMPSZES": "001"},
                {"NAICS2017": "00"}, {"NAICS2012": "00"})


def cbp(variables: list[str], years: tuple[int, int] = (2015, 2022), level: str = "state",
        states: list[str] | None = None, key: str | None = None
        ) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict], list[str]]:
    """County Business Patterns, all industries: one row per state (or county) and year."""
    if not variables:
        raise ValueError("Pick at least one variable.")
    get = ",".join(["NAME", *[CBP_VARS[v][0] for v in variables]])
    frames, problems = [], []
    for year in range(max(FIRST_YEAR["cbp"], int(years[0])), int(years[1]) + 1):
        t, err = None, None
        for f in _CBP_FILTERS:
            try:
                t = _get(f"{year}/cbp", {"get": get, **_geo(level, states), **f}, key)
                break
            except CensusError as e:
                if "key" in str(e).lower() and "did not accept" in str(e):
                    raise
                err = e
        if t is None:
            problems.append(f"{year}: {err}.")
            continue
        geo = ["state"] + (["county"] if level == "county" else [])
        t = t.drop_duplicates(geo)
        out = _ids(t, level)
        for v in variables:
            out[v] = _numbers(t[CBP_VARS[v][0]]).values
        frames.append(out.assign(year=year))
    if not frames:
        raise CensusError("Nothing could be downloaded. " + " ".join(problems))
    wide = pd.concat(frames, ignore_index=True)
    order = [c for c in ("state", "state_abbr", "county", "fips") if c in wide] + ["year"]
    wide = wide[order + list(variables)].sort_values([order[0], "year"]).reset_index(drop=True)
    labels = {v: CBP_VARS[v][1] for v in variables}
    meta = {v: {"description": f"{CBP_VARS[v][1]}, all industries.", "unit": CBP_VARS[v][2],
                "source": "US Census Bureau, County Business Patterns", "code": CBP_VARS[v][0],
                "notes": "Establishments with paid employees; excludes most government and "
                         "agricultural production employment."} for v in variables}
    return wide, labels, meta, problems


def latest_year(survey: str = "acs5") -> int:
    """The newest year that is surely out: ACS 1-year estimates come each September, 5-year
    ones each December or January, County Business Patterns about two years after."""
    today = dt.date.today()
    if survey == "acs1":
        return today.year - (1 if today.month >= 10 else 2)
    return today.year - (3 if survey == "cbp" else 2)
