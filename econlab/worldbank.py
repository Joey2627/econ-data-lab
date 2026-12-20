"""Download data from the World Bank's World Development Indicators (WDI) API.

Plain functions, no Streamlit: the app wraps them in its own cache.
API docs: https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
"""

from __future__ import annotations

import time

import pandas as pd
import requests

API = "https://api.worldbank.org/v2"
WDI_SOURCE = 2  # World Development Indicators

# A starter list shown first in the indicator picker. Any WDI code also works.
POPULAR_INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "GDP growth (annual %)",
    "NY.GDP.PCAP.KD": "GDP per capita (constant 2015 US$)",
    "NY.GDP.MKTP.CD": "GDP (current US$)",
    "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)",
    "PA.NUS.FCRF": "Official exchange rate (LCU per US$, period average)",
    "BX.TRF.PWKR.CD.DT": "Personal remittances, received (current US$)",
    "BX.TRF.PWKR.DT.GD.ZS": "Personal remittances, received (% of GDP)",
    "BX.KLT.DINV.WD.GD.ZS": "Foreign direct investment, net inflows (% of GDP)",
    "NE.TRD.GNFS.ZS": "Trade (% of GDP)",
    "NE.GDI.TOTL.ZS": "Gross capital formation (% of GDP)",
    "NE.CON.PRVT.KD": "Households final consumption expenditure (constant 2015 US$)",
    "FM.LBL.BMNY.GD.ZS": "Broad money (% of GDP)",
    "FR.INR.LEND": "Lending interest rate (%)",
    "FR.INR.RINR": "Real interest rate (%)",
    "GC.DOD.TOTL.GD.ZS": "Central government debt, total (% of GDP)",
    "SL.UEM.TOTL.ZS": "Unemployment, total (% of total labor force) (modeled ILO estimate)",
    "SP.POP.TOTL": "Population, total",
    "SP.URB.TOTL.IN.ZS": "Urban population (% of total population)",
    "SP.DYN.LE00.IN": "Life expectancy at birth, total (years)",
    "NV.AGR.TOTL.ZS": "Agriculture, forestry, and fishing, value added (% of GDP)",
    "ST.INT.RCPT.CD": "International tourism, receipts (current US$)",
    "DT.ODA.ODAT.GN.ZS": "Net ODA received (% of GNI)",
}


class WorldBankError(RuntimeError):
    """The API answered with an error message instead of data."""


def _get(url: str, params: dict, retries: int = 3, timeout: int = 60):
    """GET one page of JSON, retrying on timeouts and dropped connections."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            payload = r.json()
        except (requests.Timeout, requests.ConnectionError) as err:
            last = err
            time.sleep(2 * attempt)
            continue
        # Errors come back as [{"message": [{"id": ..., "value": ...}]}]
        if isinstance(payload, list) and payload and "message" in payload[0]:
            msgs = "; ".join(m.get("value", "") for m in payload[0]["message"])
            raise WorldBankError(msgs or "The World Bank API returned an error.")
        return payload
    raise WorldBankError(f"Could not reach the World Bank API: {last}")


def _paged(url: str, params: dict) -> list[dict]:
    """Collect every page of a paged API response."""
    params = {"format": "json", "per_page": 10000, **params, "page": 1}
    out: list[dict] = []
    while True:
        payload = _get(url, params)
        if not isinstance(payload, list) or len(payload) < 2:
            break
        meta, records = payload[0], payload[1] or []
        out.extend(records)
        if params["page"] >= int(meta.get("pages", 1)):
            break
        params["page"] += 1
    return out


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


def fetch_wdi(countries: list[str], indicators: list[str], start: int, end: int) -> pd.DataFrame:
    """Download WDI series as a long table (one row per country, indicator, year).

    Indicators are fetched one at a time: a bad code then fails on its own
    with a clear message instead of sinking the whole request.
    """
    if not countries or not indicators:
        raise ValueError("Pick at least one country and one indicator.")
    where = "all" if countries == ["all"] else ";".join(countries)
    frames = []
    for code in indicators:
        try:
            recs = _paged(f"{API}/country/{where}/indicator/{code}",
                          {"source": WDI_SOURCE, "date": f"{start}:{end}"})
        except WorldBankError as err:
            raise WorldBankError(f"{code}: {err}") from err
        frames.append(parse_records(recs))
    return pd.concat(frames, ignore_index=True)


def to_wide(long: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Pivot a long WDI table to one row per country-year, one column per indicator.

    Returns the wide table and a {code: indicator name} label map.
    """
    labels = dict(zip(long["indicator"], long["indicator_name"]))
    wide = (long.pivot_table(index=["country", "iso3", "year"], columns="indicator",
                             values="value", aggfunc="first", dropna=False)
                .reset_index())
    wide.columns.name = None
    wide = wide.dropna(subset=list(labels), how="all")  # drop years with no data at all
    return wide.sort_values(["country", "year"]).reset_index(drop=True), labels


def fetch_countries() -> pd.DataFrame:
    """All WDI economies, with region and income group, and an `aggregate` flag."""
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
    recs = _paged(f"{API}/source/{WDI_SOURCE}/indicators", {"per_page": 2000})
    return pd.DataFrame([{
        "code": r["id"],
        "name": r["name"],
        "topic": ", ".join(t.get("value", "") for t in r.get("topics") or [] if t.get("value")),
    } for r in recs]).drop_duplicates("code").sort_values("name").reset_index(drop=True)
