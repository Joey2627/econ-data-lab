"""World Bank World Development Indicators (WDI): a local snapshot plus the live API.

The live API is often slow and sometimes down (502s, hung connections), so:
- the most-used indicators for every economy are kept in a snapshot file in
  the repo (data/wdi_snapshot.parquet, refreshed weekly by a GitHub Action);
- the country list and indicator catalog are stored in the repo too;
- anything else comes from the API, in parallel, with short timeouts and retries.

Plain functions, no Streamlit: the app wraps them in its own cache.
API docs: https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
"""

from __future__ import annotations

import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://api.worldbank.org/v2"
WDI_SOURCE = 2  # World Development Indicators
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SNAPSHOT = DATA_DIR / "wdi_snapshot.parquet"
COUNTRIES_FILE = DATA_DIR / "countries.csv"
CATALOG_FILE = DATA_DIR / "indicators.csv"

# The whole WDI database as one file, served separately from the API (more reliable).
BULK_URL = "https://databankfiles.worldbank.org/public/ddpext_download/WDI_CSV.zip"
TIMEOUT = 25           # seconds per request
RETRIES = 4
PER_PAGE = 10000       # one request for most indicators (all countries, all years)
SMALL_PAGE = 1000      # fallback when a big page times out or fails
BIG_TRIES = 2          # attempts at the big page before falling back
WORKERS = 6
HEADERS = {"User-Agent": "EconLab/1.0 (+https://github.com/Joey2627/econ-data-lab)"}

# Kept in the snapshot (instant), and shown first in the indicator picker.
POPULAR_INDICATORS = {
    # Output and growth
    "NY.GDP.MKTP.KD.ZG": "GDP growth (annual %)",
    "NY.GDP.MKTP.CD": "GDP (current US$)",
    "NY.GDP.MKTP.KD": "GDP (constant 2015 US$)",
    "NY.GDP.PCAP.KD": "GDP per capita (constant 2015 US$)",
    "NY.GDP.PCAP.KD.ZG": "GDP per capita growth (annual %)",
    "NY.GDP.PCAP.PP.KD": "GDP per capita, PPP (constant 2021 international $)",
    "NY.GNP.PCAP.CD": "GNI per capita, Atlas method (current US$)",
    "NE.CON.PRVT.KD": "Households final consumption expenditure (constant 2015 US$)",
    "NE.GDI.TOTL.ZS": "Gross capital formation (% of GDP)",
    "NV.AGR.TOTL.ZS": "Agriculture, forestry, and fishing, value added (% of GDP)",
    "NV.IND.MANF.ZS": "Manufacturing, value added (% of GDP)",
    "NV.SRV.TOTL.ZS": "Services, value added (% of GDP)",
    # Prices, money and finance
    "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)",
    "FP.CPI.TOTL": "Consumer price index (2010 = 100)",
    "NY.GDP.DEFL.KD.ZG": "Inflation, GDP deflator (annual %)",
    "PA.NUS.FCRF": "Official exchange rate (LCU per US$, period average)",
    "FR.INR.LEND": "Lending interest rate (%)",
    "FR.INR.RINR": "Real interest rate (%)",
    "FM.LBL.BMNY.GD.ZS": "Broad money (% of GDP)",
    "FS.AST.PRVT.GD.ZS": "Domestic credit to private sector (% of GDP)",
    "FI.RES.TOTL.CD": "Total reserves (includes gold, current US$)",
    # External sector
    "NE.TRD.GNFS.ZS": "Trade (% of GDP)",
    "NE.EXP.GNFS.ZS": "Exports of goods and services (% of GDP)",
    "NE.IMP.GNFS.ZS": "Imports of goods and services (% of GDP)",
    "BN.CAB.XOKA.GD.ZS": "Current account balance (% of GDP)",
    "BX.KLT.DINV.WD.GD.ZS": "Foreign direct investment, net inflows (% of GDP)",
    "BX.KLT.DINV.CD.WD": "Foreign direct investment, net inflows (BoP, current US$)",
    "BX.TRF.PWKR.CD.DT": "Personal remittances, received (current US$)",
    "BX.TRF.PWKR.DT.GD.ZS": "Personal remittances, received (% of GDP)",
    "ST.INT.RCPT.CD": "International tourism, receipts (current US$)",
    "DT.ODA.ODAT.GN.ZS": "Net ODA received (% of GNI)",
    "DT.DOD.DECT.GN.ZS": "External debt stocks (% of GNI)",
    # Government
    "GC.DOD.TOTL.GD.ZS": "Central government debt, total (% of GDP)",
    "GC.REV.XGRT.GD.ZS": "Revenue, excluding grants (% of GDP)",
    "GC.XPN.TOTL.GD.ZS": "Expense (% of GDP)",
    # People
    "SP.POP.TOTL": "Population, total",
    "SP.POP.GROW": "Population growth (annual %)",
    "SP.URB.TOTL.IN.ZS": "Urban population (% of total population)",
    "SL.UEM.TOTL.ZS": "Unemployment, total (% of total labor force) (modeled ILO estimate)",
    "SL.TLF.CACT.ZS": "Labor force participation rate, total (% of total population ages 15+)",
    "SP.DYN.LE00.IN": "Life expectancy at birth, total (years)",
    "SE.XPD.TOTL.GD.ZS": "Government expenditure on education, total (% of GDP)",
    "SH.XPD.CHEX.GD.ZS": "Current health expenditure (% of GDP)",
    "SI.POV.DDAY": "Poverty headcount ratio at $3.00 a day (2021 PPP) (% of population)",
    "SI.POV.GINI": "Gini index",
    "EG.ELC.ACCS.ZS": "Access to electricity (% of population)",
    "IT.NET.USER.ZS": "Individuals using the Internet (% of population)",
}


class WorldBankError(RuntimeError):
    """The API answered with an error, or could not be reached."""


class WorldBankUnreachable(WorldBankError):
    """No usable answer (timeouts, 5xx, garbage), as opposed to an error message."""


# --- The live API ---------------------------------------------------------------

_local = threading.local()


def _session() -> requests.Session:
    """One keep-alive session per thread: later requests skip the TLS handshake."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        _local.session = s
    return s


def _get(url: str, params: dict, tries: int = RETRIES):
    """GET one page of JSON. Retries quickly on timeouts, dropped connections,
    rate limits and 5xx errors, which the World Bank API produces often."""
    last = None
    for attempt in range(tries):
        if attempt:
            time.sleep(min(1.5 * 2 ** (attempt - 1), 6))
        try:
            r = _session().get(url, params=params, timeout=TIMEOUT)
        except (requests.Timeout, requests.ConnectionError) as err:
            last = f"no answer ({err.__class__.__name__})"
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"server error {r.status_code}"
            continue
        r.raise_for_status()
        try:
            payload = r.json()
        except ValueError:
            last = "the server sent a web page instead of data"
            continue
        # Errors come back as [{"message": [{"id": ..., "value": ...}]}]
        if isinstance(payload, list) and payload and "message" in payload[0]:
            msgs = "; ".join(m.get("value", "") for m in payload[0]["message"])
            raise WorldBankError(msgs or "The World Bank API returned an error.")
        return payload
    raise WorldBankUnreachable(
        f"The World Bank API is not responding right now ({last}). "
        "Try again in a few minutes, or use indicators from the built-in list.")


def _paged(url: str, params: dict) -> list[dict]:
    """Every page of a paged response. Asks for big pages first (usually a single
    request); if the API chokes on them, falls back to small pages."""
    if "per_page" in params:
        return _pages(url, params)
    try:
        return _pages(url, {**params, "per_page": PER_PAGE}, tries=BIG_TRIES)
    except WorldBankUnreachable:
        return _pages(url, {**params, "per_page": SMALL_PAGE})


def _pages(url: str, params: dict, tries: int = RETRIES) -> list[dict]:
    """Page 1 first, then the rest in parallel."""
    base = {"format": "json", **params}
    first = _get(url, {**base, "page": 1}, tries)
    if not isinstance(first, list) or len(first) < 2:
        return []
    meta, records = first[0], list(first[1] or [])
    pages = int(meta.get("pages", 1) or 1)
    if pages > 1:
        with ThreadPoolExecutor(min(WORKERS, pages - 1)) as ex:
            for payload in ex.map(lambda p: _get(url, {**base, "page": p}, tries),
                                  range(2, pages + 1)):
                if isinstance(payload, list) and len(payload) > 1:
                    records.extend(payload[1] or [])
    return records


def parse_records(records: list[dict]) -> pd.DataFrame:
    """Turn raw WDI data records into a long table."""
    rows = [{
        "iso3": r.get("countryiso3code") or r["country"]["id"],
        "country": r["country"]["value"],
        "indicator": r["indicator"]["id"],
        "indicator_name": r["indicator"]["value"],
        "year": int(r["date"]),
        "value": r["value"],
    } for r in records]
    cols = ["iso3", "country", "indicator", "indicator_name", "year", "value"]
    table = pd.DataFrame(rows, columns=cols)
    table["value"] = pd.to_numeric(table["value"], errors="coerce")
    return table.sort_values(["iso3", "indicator", "year"]).reset_index(drop=True)


def fetch_indicator(countries: list[str], code: str, start: int, end: int) -> pd.DataFrame:
    """One indicator from the live API, as a long table."""
    where = "all" if countries == ["all"] else ";".join(countries)
    try:
        recs = _paged(f"{API}/country/{where}/indicator/{code}",
                      {"source": WDI_SOURCE, "date": f"{start}:{end}"})
    except WorldBankError as err:
        raise WorldBankError(f"{code}: {err}") from err
    return parse_records(recs)


def fetch_wdi(countries: list[str], indicators: list[str], start: int, end: int) -> pd.DataFrame:
    """Several indicators from the live API, fetched in parallel."""
    if not countries or not indicators:
        raise ValueError("Pick at least one country and one indicator.")
    with ThreadPoolExecutor(min(WORKERS, len(indicators))) as ex:
        frames = list(ex.map(lambda c: fetch_indicator(countries, c, start, end), indicators))
    return pd.concat(frames, ignore_index=True)


# --- The snapshot ---------------------------------------------------------------

def load_snapshot(path: Path = SNAPSHOT) -> pd.DataFrame | None:
    """The stored long table (iso3, country, indicator, indicator_name, year, value)."""
    if not path.exists():
        return None
    return pd.read_parquet(path)


def from_snapshot(snap: pd.DataFrame, countries: list[str], indicators: list[str],
                  start: int, end: int) -> pd.DataFrame:
    rows = snap[snap["indicator"].isin(indicators) & snap["year"].between(start, end)]
    if countries != ["all"]:
        rows = rows[rows["iso3"].isin(countries)]
    out = rows.astype({"iso3": str, "country": str, "indicator": str, "indicator_name": str})
    return out.reset_index(drop=True)


def snapshot_date(path: Path = SNAPSHOT) -> str | None:
    meta = path.with_suffix(".txt")
    return meta.read_text(encoding="utf-8").strip() if meta.exists() else None


def download_bulk(dest: Path) -> Path:
    """Download the WDI bulk CSV zip (about 300 MB) to `dest`."""
    with requests.get(BULK_URL, stream=True, timeout=120, headers=HEADERS) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    return dest


def snapshot_from_bulk(zip_path: Path, indicators: list[str] | None = None) -> pd.DataFrame:
    """Pull the chosen indicators out of the WDI bulk zip, as a long table."""
    codes = set(indicators or POPULAR_INDICATORS)
    keep = []
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith("wdicsv.csv"))
        with z.open(name) as f:
            for chunk in pd.read_csv(f, chunksize=50_000, encoding="utf-8-sig", low_memory=False):
                chunk = chunk[chunk["Indicator Code"].isin(codes)]
                if len(chunk):
                    keep.append(chunk)
    if not keep:
        raise WorldBankError("None of the indicators were found in the bulk file.")
    wide = pd.concat(keep, ignore_index=True)
    long = wide.melt(id_vars=["Country Name", "Country Code", "Indicator Name", "Indicator Code"],
                     var_name="year", value_name="value").dropna(subset=["value"])
    long = long.rename(columns={"Country Name": "country", "Country Code": "iso3",
                                "Indicator Name": "indicator_name", "Indicator Code": "indicator"})
    long = long[long["year"].astype(str).str.fullmatch(r"\d{4}")]
    long["year"] = long["year"].astype(int)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    return long[["iso3", "country", "indicator", "indicator_name", "year", "value"]].dropna(subset=["value"])


def build_snapshot(start: int = 1960, end: int | None = None,
                   indicators: list[str] | None = None) -> pd.DataFrame:
    """Download the popular indicators for every economy (used by scripts/refresh_data.py)."""
    end = end or pd.Timestamp.today().year
    codes = indicators or list(POPULAR_INDICATORS)
    frames = []
    for code in codes:  # one at a time: gentler on the API for a big job
        frames.append(fetch_indicator(["all"], code, start, end))
        print(f"  {code}: {len(frames[-1]):,} rows")
    long = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    for c in ("iso3", "country", "indicator", "indicator_name"):
        long[c] = long[c].astype("category")
    long["year"] = long["year"].astype("int16")
    return long.reset_index(drop=True)


# --- Shaping ------------------------------------------------------------------------

def to_wide(long: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Pivot a long WDI table to one row per country-year, one column per indicator.

    Returns the wide table and a {code: indicator name} label map.
    """
    long = long.astype({"iso3": str, "country": str, "indicator": str, "indicator_name": str})
    labels = dict(zip(long["indicator"], long["indicator_name"]))
    names = long.drop_duplicates("iso3").set_index("iso3")["country"]
    wide = (long.pivot_table(index=["iso3", "year"], columns="indicator",
                             values="value", aggfunc="first", dropna=False, observed=True)
                .reset_index())
    wide.columns.name = None
    wide.insert(0, "country", wide["iso3"].map(names))
    wide = wide.dropna(subset=list(labels), how="all")  # drop years with no data at all
    wide["year"] = wide["year"].astype(int)
    return wide.sort_values(["country", "year"]).reset_index(drop=True), labels


# --- Countries and indicator catalog ---------------------------------------------

def fetch_countries() -> pd.DataFrame:
    """All WDI economies, with region and income group, and an `aggregate` flag."""
    if COUNTRIES_FILE.exists():
        return pd.read_csv(COUNTRIES_FILE, keep_default_na=False)
    return download_countries()


def download_countries() -> pd.DataFrame:
    recs = _paged(f"{API}/country", {"per_page": 500})
    table = pd.DataFrame([{
        "iso3": r["id"],
        "name": r["name"],
        "region": r["region"]["value"],
        "income": r["incomeLevel"]["value"],
        "aggregate": r["region"]["value"] == "Aggregates",
    } for r in recs])
    return table.sort_values(["aggregate", "name"]).reset_index(drop=True)


def fetch_indicator_catalog() -> pd.DataFrame:
    """Every indicator in the WDI source: code, name and topic."""
    if CATALOG_FILE.exists():
        return pd.read_csv(CATALOG_FILE, keep_default_na=False)
    return download_indicator_catalog()


def download_indicator_catalog() -> pd.DataFrame:
    recs = _paged(f"{API}/source/{WDI_SOURCE}/indicators", {"per_page": 2000})
    return pd.DataFrame([{
        "code": r["id"],
        "name": r["name"],
        "topic": ", ".join(t.get("value", "") for t in r.get("topics") or [] if t.get("value")),
        "description": " ".join(str(r.get("sourceNote") or "").split()),
        "source_org": " ".join(str(r.get("sourceOrganization") or "").split()),
        "unit": r.get("unit") or "",
    } for r in recs]).drop_duplicates("code").sort_values("name").reset_index(drop=True)


def unit_from_name(name: str) -> str:
    """WDI names carry the unit in brackets: 'GDP growth (annual %)' -> 'annual %'."""
    import re
    m = re.findall(r"\(([^()]*)\)", name or "")
    return m[-1] if m else ""


def indicator_meta(codes: list[str], catalog: pd.DataFrame | None = None) -> dict[str, dict]:
    """Data-dictionary entries (description, unit, source) for WDI indicator codes.

    Uses the stored catalog; codes it lacks are looked up live (and skipped quietly
    if the API is down)."""
    if catalog is None:
        try:
            catalog = fetch_indicator_catalog()
        except Exception:
            catalog = pd.DataFrame(columns=["code"])
    cat = catalog.set_index("code") if "code" in catalog.columns else pd.DataFrame()
    out = {}
    for code in codes:
        row = cat.loc[code] if code in cat.index else None
        if row is None:
            try:
                rec = (_get(f"{API}/indicator/{code}", {"format": "json"}) or [None, []])[1][0]
                row = {"name": rec.get("name", ""), "description": rec.get("sourceNote", ""),
                       "source_org": rec.get("sourceOrganization", ""), "unit": rec.get("unit", "")}
            except Exception:
                row = {"name": POPULAR_INDICATORS.get(code, code)}
        get = (lambda k: str(row.get(k, "") or "").strip()) if isinstance(row, dict) else \
              (lambda k: str(row[k]).strip() if k in row.index and pd.notna(row[k]) else "")
        out[code] = {
            "description": " ".join(get("description").split()),
            "unit": get("unit") or unit_from_name(get("name")),
            "source": "World Bank, World Development Indicators"
                      + (f" (original source: {get('source_org')})" if get("source_org") else ""),
            "code": code,
        }
    return out


def country_info(iso3: list[str] | None = None) -> pd.DataFrame:
    """Region and income group by ISO3 code (for grouping and dummies)."""
    c = fetch_countries()[["iso3", "region", "income"]]
    return c if iso3 is None else c[c["iso3"].isin(iso3)]
