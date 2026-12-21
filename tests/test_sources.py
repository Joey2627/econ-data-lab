"""The OECD, BLS, BEA and Census sources, offline: every answer is faked in the format
each API documents, so these run without keys or a network."""

import ast

import numpy as np
import pandas as pd
import pytest

from econlab import bea, bls, census, oecd
from econlab import codegen as cg
from econlab.data import Dataset, merge_data
from econlab.methodology import _provider


class FakeResponse:
    def __init__(self, status=200, text="", payload=None, headers=None):
        self.status_code, self._payload = status, payload
        self.text = text if payload is None else "{}"
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(oecd, "MIN_GAP", 0)


# --- OECD ----------------------------------------------------------------------------------

LFS_CSV = """STRUCTURE,STRUCTURE_ID,STRUCTURE_NAME,ACTION,REF_AREA,Reference area,MEASURE,Measure,UNIT_MEASURE,Unit of measure,ADJUSTMENT,Adjustment,FREQ,Frequency of observation,TIME_PERIOD,Time period,OBS_VALUE,Observation value
DATAFLOW,X,Monthly unemployment rates,I,USA,United States,UNE_LF_M,Unemployment rate,PT_LF_SUB,Percentage of labour force,Y,Seasonally adjusted,A,Annual,2019,,3.7
DATAFLOW,X,Monthly unemployment rates,I,USA,United States,UNE_LF_M,Unemployment rate,PT_LF_SUB,Percentage of labour force,N,Not adjusted,A,Annual,2019,,3.6
DATAFLOW,X,Monthly unemployment rates,I,FRA,France,UNE_LF_M,Unemployment rate,PT_LF_SUB,Percentage of labour force,Y,Seasonally adjusted,A,Annual,2019,,8.4
DATAFLOW,X,Monthly unemployment rates,I,FRA,France,UNE_LF_M,Unemployment rate,PT_LF_SUB,Percentage of labour force,N,Not adjusted,A,Annual,2020,,
"""


def test_oecd_series_builds_the_key_and_keeps_one_value_per_country_year(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout, headers):
        seen["url"], seen["params"] = url, params
        return FakeResponse(text=LFS_CSV)
    monkeypatch.setattr(oecd.requests, "get", fake_get)
    t, unit = oecd.fetch_series("OECD_UNR")
    assert seen["url"].endswith("DSD_LFS@DF_IALFS_UNE_M/.UNE_LF_M...._T.Y_GE15..A")
    assert seen["params"]["format"] == "csvfilewithlabels"
    # the not-adjusted value is preferred where both exist; the empty 2020 row is dropped
    assert t.set_index("iso3")["value"].to_dict() == {"FRA": 8.4, "USA": 3.6}
    assert t["country"].tolist() == ["France", "United States"] and unit.startswith("Percentage")


def test_oecd_growth_series_are_labelled_as_percent_changes(monkeypatch):
    csv = LFS_CSV.replace("UNE_LF_M", "GDPHRS").replace("PT_LF_SUB,Percentage of labour force",
                                                         "XDC_H,National currency per hour")
    monkeypatch.setattr(oecd.requests, "get", lambda *a, **k: FakeResponse(text=csv))
    _, unit = oecd.fetch_series("OECD_GDPHRS_GR")
    assert unit == "Percentage change over a year"


def test_oecd_waits_once_on_rate_limit_then_explains(monkeypatch):
    answers = [FakeResponse(429, "Too many requests"), FakeResponse(text=LFS_CSV)]
    monkeypatch.setattr(oecd.requests, "get", lambda *a, **k: answers.pop(0))
    t, _ = oecd.fetch_series("OECD_UNR")
    assert len(t) == 2
    monkeypatch.setattr(oecd.requests, "get", lambda *a, **k: FakeResponse(429, "Too many"))
    with pytest.raises(oecd.OECDError, match="limiting downloads"):
        oecd.fetch_series("OECD_UNR")


def test_oecd_fetch_from_the_stored_copy_merges_with_world_bank_data(monkeypatch):
    snap = pd.DataFrame({"code": ["OECD_GINI"] * 4, "iso3": ["USA", "USA", "FRA", "FRA"],
                         "country": ["United States"] * 2 + ["France"] * 2,
                         "year": [2018, 2019, 2018, 2019], "value": [0.39, 0.395, 0.30, 0.29],
                         "unit": ["0-1 scale"] * 4})
    monkeypatch.setattr(oecd, "load_snapshot", lambda: snap)
    monkeypatch.setattr(oecd.requests, "get", lambda *a, **k: pytest.fail("network used"))
    wide, labels, meta, problems = oecd.fetch(["OECD_GINI"], ["USA", "FRA"], 2018, 2019)
    assert wide.shape == (4, 4) and not problems and meta["OECD_GINI"]["unit"] == "0-1 scale"
    wb = Dataset(pd.DataFrame({"country": ["France", "United States"], "iso3": ["FRA", "USA"],
                               "year": [2019, 2019], "gdp": [1.0, 2.0]}), "year", "country")
    merged, msg = merge_data(wb, wide, "year", "country", labels, meta)
    assert merged.df.set_index("iso3").loc["USA", "OECD_GINI"] == 0.395


QUERY_CSV = """STRUCTURE,STRUCTURE_ID,STRUCTURE_NAME,ACTION,REF_AREA,Reference area,MEASURE,Measure,UNIT_MEASURE,Unit of measure,TIME_PERIOD,Time period,OBS_VALUE,Observation value
DATAFLOW,X,Prices,I,DEU,Germany,CPI,Consumer price index,IX,Index,2019-01,,100
DATAFLOW,X,Prices,I,DEU,Germany,CPI,Consumer price index,IX,Index,2019-02,,102
DATAFLOW,X,Prices,I,DEU,Germany,PPI,Producer price index,IX,Index,2019-01,,90
DATAFLOW,X,Prices,I,DEU,Germany,PPI,Producer price index,IX,Index,2020-01,,95
"""


def test_oecd_any_query_becomes_a_country_year_table(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout, headers):
        seen.update(url=url, params=params)
        return FakeResponse(text=QUERY_CSV)
    monkeypatch.setattr(oecd.requests, "get", fake_get)
    wide, labels, meta, _ = oecd.fetch_query(
        "https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_X@DF_Y,1.0/DEU.M..?"
        "startPeriod=2019&format=jsondata")
    assert seen["params"]["format"] == "csvfilewithlabels" and seen["params"]["startPeriod"] == "2019"
    assert list(wide.columns) == ["country", "iso3", "year", "OECD_CPI", "OECD_PPI"]
    assert wide.loc[wide["year"] == 2019, "OECD_CPI"].item() == 101       # monthly averaged
    assert labels["OECD_PPI"] == "Producer price index"
    assert "Averaged" in meta["OECD_CPI"]["notes"]


def test_oecd_query_only_accepts_oecd_urls():
    with pytest.raises(oecd.OECDError, match="sdmx.oecd.org"):
        oecd.fetch_query("https://example.com/public/rest/data/x/y")


def test_oecd_asks_once_per_dataflow(monkeypatch):
    urls = []

    def fake_get(url, params, timeout, headers):
        urls.append(url)
        two = LFS_CSV + LFS_CSV.splitlines()[1].replace(",Y,Seasonally", ",N,Not").replace(
            "3.7", "9.9").replace("UNE_LF_M,Unemployment rate", "UNE_LF_M,Youth") + "\n"
        return FakeResponse(text=two)
    monkeypatch.setattr(oecd.requests, "get", fake_get)
    got, errors = oecd.fetch_many(["OECD_UNR", "OECD_UNR_YOUTH"])
    assert len(urls) == 1 and urls[0].endswith(".UNE_LF_M...._T.Y_GE15+Y15T24..A")
    assert set(got) == {"OECD_UNR", "OECD_UNR_YOUTH"} and not errors


def test_oecd_series_list_is_consistent():
    for code, (name, topic, flow, fixed, prefer, note) in oecd.SERIES.items():
        dims = oecd.FLOWS[flow][1]
        assert set(fixed) <= set(dims) and set(prefer) <= set(dims), code
        assert "REF_AREA" not in fixed, code


# --- BLS -----------------------------------------------------------------------------------

def _bls_payload(ids, start, end):
    series = []
    for sid in ids:
        data = []
        for y in range(int(start), int(end) + 1):
            data += [{"year": str(y), "period": f"M{m:02d}", "value": str(4 + m / 100)}
                     for m in range(1, 13)]
            data.append({"year": str(y), "period": "M13", "value": "999"})   # annual average
        series.append({"seriesID": sid, "data": data})
    return {"status": "REQUEST_SUCCEEDED", "message": [], "Results": {"series": series}}


def test_bls_splits_requests_to_fit_the_limits_without_a_key(monkeypatch):
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append((url, len(json["seriesid"]), json["startyear"], json["endyear"],
                      "registrationkey" in json))
        return FakeResponse(payload=_bls_payload(json["seriesid"], json["startyear"], json["endyear"]))
    monkeypatch.setattr(bls.requests, "post", fake_post)
    monkeypatch.delenv("BLS_API_KEY", raising=False)
    ids = [f"LASST{f}0000000000003" for f in list(bls.usgeo.STATES)[:30]]
    got, missing = bls.fetch_live(ids, 2000, 2024)
    # 30 series -> 2 groups of at most 25; 25 years -> 3 windows of at most 10
    assert len(calls) == 6 and all(c[0] == bls.API_V1 and not c[4] for c in calls)
    assert {c[1] for c in calls} == {25, 5} and {(c[2], c[3]) for c in calls} == {
        ("2000", "2009"), ("2010", "2019"), ("2020", "2024")}
    s = got[ids[0]]
    assert len(s) == 25 * 12 and s.max() < 999 and not missing       # M13 skipped
    calls.clear()
    bls.fetch_live(ids, 2000, 2024, key="abc")
    assert len(calls) == 2 and all(c[0] == bls.API_V2 and c[4] for c in calls)


def test_bls_explains_the_daily_limit(monkeypatch):
    monkeypatch.setattr(bls.requests, "post", lambda *a, **k: FakeResponse(payload={
        "status": "REQUEST_NOT_PROCESSED",
        "message": ["Request could not be serviced, as the daily threshold for total number "
                    "of requests allocated to the user has been reached."]}))
    with pytest.raises(bls.BLSError, match="25 requests a day"):
        bls.fetch_live(["LNS14000000"], 2020, 2021)


def test_bls_period_codes():
    assert bls._period_date(2020, "M03") == pd.Timestamp(2020, 3, 1)
    assert bls._period_date(2020, "Q04") == pd.Timestamp(2020, 10, 1)
    assert bls._period_date(2020, "S02") == pd.Timestamp(2020, 7, 1)
    assert bls._period_date(2020, "A01") == pd.Timestamp(2020, 1, 1)
    assert bls._period_date(2020, "M13") is None and bls._period_date(2020, "Q05") is None


def test_bls_state_panel_keeps_gappy_past_years_and_drops_an_unfinished_one(monkeypatch):
    def month_series(sid, months):
        idx = pd.DatetimeIndex(months)
        return pd.Series(np.arange(len(idx), dtype=float), index=idx, name=sid)
    y2024 = pd.date_range("2024-01-01", periods=12, freq="MS")
    y2025 = pd.date_range("2025-01-01", periods=12, freq="MS").delete(9)      # no October
    y2026 = pd.date_range("2026-01-01", periods=11, freq="MS")
    ks = "LASST200000000000003"
    monkeypatch.setattr(bls, "get_many", lambda ids, s, e, k: (
        {ks: month_series(ks, y2024.append(y2025).append(y2026))}, []))
    wide, labels, meta, problems = bls.fetch_states(["BLS_UR"], ["20"], 2024, 2026)
    assert wide["year"].tolist() == [2024, 2025]
    assert wide["state"].iat[0] == "Kansas" and wide["fips"].iat[0] == "20"
    assert labels["BLS_UR"] == "Unemployment rate" and "shutdown" in meta["BLS_UR"]["notes"]


def test_bls_rejects_odd_ids():
    with pytest.raises(bls.BLSError):
        bls.clean_id("not an id!")


# --- BEA -----------------------------------------------------------------------------------

def _nipa_payload(freq="A"):
    periods = ["2022", "2023"] if freq == "A" else ["2023Q1", "2023Q2"]
    data = []
    for line, code, desc, vals in [(1, "A191RL", "Gross domestic product", ["1,9", "2.5"]),
                                   (2, "DPCERL", "Personal consumption expenditures", ["(NA)", "2.2"])]:
        for p, v in zip(periods, vals):
            data.append({"TableName": "T10101", "SeriesCode": code, "LineNumber": str(line),
                         "LineDescription": desc, "TimePeriod": p, "METRIC_NAME": "Fisher Quantity Index",
                         "CL_UNIT": "Percent change, annual rate", "UNIT_MULT": "0",
                         "DataValue": v.replace("1,9", "1.9"), "NoteRef": "T10101"})
    return {"BEAAPI": {"Request": {}, "Results": {
        "Statistic": "NIPA Table", "Data": data,
        "Notes": [{"NoteRef": "T10101", "NoteText": "Table 1.1.1. Percent Change From Preceding "
                   "Period in Real Gross Domestic Product - LastRevised: December 19, 2026"}]}}}


def test_bea_nipa_table_to_columns(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout, headers):
        seen.update(params)
        return FakeResponse(payload=_nipa_payload(params["Frequency"]))
    monkeypatch.setattr(bea.requests, "get", fake_get)
    wide, labels, meta, _ = bea.nipa_fetch("t10101", [1, 2], "A", 2000, 2030, key="k")
    assert seen["UserID"] == "k" and seen["TableName"] == "T10101" and seen["Year"] == "ALL"
    assert list(wide.columns) == ["year", "BEA_A191RL", "BEA_DPCERL"]
    assert wide["BEA_A191RL"].tolist() == [1.9, 2.5] and np.isnan(wide["BEA_DPCERL"].iat[0])
    assert "Table 1.1.1" in meta["BEA_A191RL"]["description"]
    q, *_ = bea.nipa_fetch("T10101", [1], "Q", 2000, 2030, key="k")
    assert q["date"].tolist() == [pd.Timestamp(2023, 1, 1), pd.Timestamp(2023, 4, 1)]


def test_bea_errors_and_missing_key(monkeypatch):
    monkeypatch.delenv("BEA_API_KEY", raising=False)
    with pytest.raises(bea.BEAError, match="free API key"):
        bea.nipa_table("T10101")
    monkeypatch.setattr(bea.requests, "get", lambda *a, **k: FakeResponse(payload={
        "BEAAPI": {"Results": {"Error": {"APIErrorCode": "3",
                                         "APIErrorDescription": "Invalid API UserId"}}}}))
    with pytest.raises(bea.BEAError, match="Invalid API UserId"):
        bea.nipa_table("T10101", key="bad")


def test_bea_regional_state_panel(monkeypatch):
    payload = {"BEAAPI": {"Results": {
        "Statistic": "Per capita personal income", "UnitOfMeasure": "Dollars",
        "Data": [{"Code": "SAINC1-3", "GeoFips": g, "GeoName": n, "TimePeriod": y,
                  "CL_UNIT": "Dollars", "UNIT_MULT": "0", "DataValue": v}
                 for g, n, y, v in [("00000", "United States", "2022", "65,423"),
                                    ("01000", "Alabama", "2022", "49,769"),
                                    ("01000", "Alabama", "2023", "(NA)"),
                                    ("20000", "Kansas *", "2022", "61,567"),
                                    ("91000", "New England", "2022", "80,000")]]}}}
    monkeypatch.setattr(bea.requests, "get", lambda *a, **k: FakeResponse(payload=payload))
    wide, labels, meta, problems = bea.regional_fetch("SAINC1", ["3"], "STATE", 2022, 2023, key="k")
    assert wide["state"].unique().tolist() == ["Alabama", "Kansas"]
    assert wide.set_index(["fips", "year"]).loc[("01", 2022), "SAINC1_3"] == 49769
    assert labels["SAINC1_3"] == "Per capita personal income" and meta["SAINC1_3"]["unit"] == "Dollars"


def test_bea_units_with_multipliers():
    assert bea._unit("Dollars", "3") == "Thousands of dollars"
    assert bea._unit("Percent", "0") == "Percent"


# --- Census ----------------------------------------------------------------------------------

def test_census_acs_computes_rates_and_blanks_annotation_codes(monkeypatch):
    seen = []

    def fake_get(url, params, timeout, headers):
        seen.append((url, params))
        cols = ["NAME", *params["get"].split(",")[1:], "state"]
        vals = {"B17001_001E": "1000", "B17001_002E": "150", "B19013_001E": "-666666666"}
        rows = [cols, ["Kansas", *[vals.get(c, "1") for c in cols[1:-1]], "20"]]
        return FakeResponse(payload=rows)
    monkeypatch.setattr(census.requests, "get", fake_get)
    wide, labels, meta, problems = census.acs(["ACS_POVRATE", "ACS_MEDINC"], [], (2021, 2022),
                                              "state", ["20"], key="k")
    assert len(seen) == 2 and seen[0][0].endswith("2021/acs/acs5")
    assert seen[0][1]["for"] == "state:20" and seen[0][1]["key"] == "k"
    assert wide["ACS_POVRATE"].tolist() == [15.0, 15.0]
    assert wide["ACS_MEDINC"].isna().all()                        # -666666666 = not available
    assert wide["state"].iat[0] == "Kansas" and "overlap" in meta["ACS_POVRATE"]["notes"]


def test_census_needs_a_key(monkeypatch):
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)
    with pytest.raises(census.CensusError, match="free key"):
        census.acs(["ACS_POP"], [], (2022, 2022))
    monkeypatch.setattr(census.requests, "get", lambda *a, **k: FakeResponse(
        text="<html><head><title>Invalid Key</title></head></html>"))
    with pytest.raises(census.CensusError, match="did not accept the key"):
        census.acs(["ACS_POP"], [], (2022, 2022), key="bad")


def test_census_cbp_tries_each_industry_variable(monkeypatch):
    tried = []

    def fake_get(url, params, timeout, headers):
        naics = [k for k in params if k.startswith("NAICS")][0]
        tried.append(naics)
        if naics != "NAICS2017" or "LFO" in params:
            return FakeResponse(400, f"error: unknown predicate variable: '{naics}'")
        return FakeResponse(payload=[["NAME", "ESTAB", "EMP", "state", "county"],
                                     ["Douglas County, Kansas", "2500", "40000", "20", "045"]])
    monkeypatch.setattr(census.requests, "get", fake_get)
    wide, labels, meta, problems = census.cbp(["CBP_ESTAB", "CBP_EMP"], (2019, 2019), "county",
                                              ["20"], key="k")
    assert tried == ["NAICS2022", "NAICS2017", "NAICS2017"]
    assert wide.iloc[0][["county", "fips", "CBP_EMP"]].tolist() == ["Douglas County, Kansas",
                                                                      "20045", 40000]


def test_census_rejects_odd_variable_codes():
    with pytest.raises(census.CensusError):
        census.check_codes(["DROP TABLE"])
    assert census.check_codes(["b05006_001e"]) == ["B05006_001E"]


# --- across sources --------------------------------------------------------------------------

def test_county_data_from_bea_and_census_merge_by_fips():
    bea_side = Dataset(pd.DataFrame({"county": ["Douglas, KS"], "state": ["Kansas"],
                                     "fips": ["20045"], "year": [2022], "CAINC1_3": [55000.0]}),
                       "year", "county")
    acs_side = pd.DataFrame({"county": ["Douglas County, Kansas"], "state": ["Kansas"],
                             "fips": ["20045"], "year": [2022], "ACS_POVRATE": [17.0]})
    merged, msg = merge_data(bea_side, acs_side, "year", "county", {"ACS_POVRATE": "Poverty rate"})
    assert merged.df["ACS_POVRATE"].tolist() == [17.0] and "Skipped" not in msg


def test_methodology_names_each_provider():
    assert _provider("OECD Data Explorer") == "oecd"
    assert _provider("US Bureau of Labor Statistics (LAUS)") == "bls"
    assert _provider("US Bureau of Economic Analysis, NIPA") == "bea"
    assert _provider("US Census Bureau, ACS 5-year estimates") == "census"


def test_replication_code_for_new_sources_is_valid_python():
    blocks = [cg.oecd_fetch(["OECD_GINI"], ["USA"], 2000, 2020),
              cg.oecd_query("https://sdmx.oecd.org/public/rest/data/A,B@C,/USA.X"),
              cg.bls_fetch(["LNS14000000"], 2000, None, "A", "mean"),
              cg.bls_states(["BLS_UR"], [], 2000, 2024),
              cg.bea_nipa("T10101", [1, 2], "A", 1990, 2024),
              cg.bea_regional("SAINC1", ["3"], "STATE", 2000, 2024, target="new"),
              cg.census_acs(["ACS_POVRATE"], ["B05006_001E"], (2015, 2022), "county", ["20"], "acs5"),
              cg.census_cbp(["CBP_EMP"], (2015, 2022), "state", [])]
    for b in blocks:
        ast.parse(b)
