"""Data sources (offline: the network is faked), uploads, merging, the data dictionary,
descriptive statistics, and missing-value / outlier analysis."""

import io

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from econlab import cleaning as cl
from econlab import describe as dsc
from econlab import dictionary as dct
from econlab import fred, imf
from econlab.data import Dataset, merge_data, read_upload


class FakeResponse:
    def __init__(self, status=200, text="", payload=None):
        self.status_code, self.text, self._payload = status, text, payload
        self.ok = status == 200
        self.headers = {"content-type": "application/json" if payload is not None else "text/csv"}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


@pytest.fixture
def panel():
    rng = np.random.default_rng(1)
    rows = []
    for i, c in enumerate(["AAA", "BBB", "CCC", "DDD"]):
        for t in range(2000, 2020):
            rows.append({"country": c, "iso3": c, "year": t, "x": i * 10 + rng.normal(),
                         "y": rng.normal() + (5 if t == 2010 and c == "BBB" else 0)})
    df = pd.DataFrame(rows)
    df.loc[(df.country == "CCC") & (df.year < 2005), "x"] = np.nan
    return Dataset(df, "year", "country", {"x": "Ex", "y": "Why"})


# --- FRED ------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def fresh_fred(monkeypatch):
    monkeypatch.setattr(fred, "_BLOCKED", set())
    monkeypatch.delenv("FRED_API_KEY", raising=False)


def test_fred_csv_fallback_and_annual(monkeypatch):
    csv = "observation_date,UNRATE_20261220\n2020-01-01,3.5\n2020-02-01,4.5\n2021-01-01,6\n2021-02-01,.\n"
    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append(url)
        if "//fred.stlouisfed" in url:        # the main site blocks us
            return FakeResponse(403, "<html>Access Denied</html>")
        return FakeResponse(200, csv)

    monkeypatch.setattr(fred.requests, "get", fake_get)
    monkeypatch.setattr(fred, "load_snapshot", lambda: None)   # test the live download
    monkeypatch.setattr(fred, "_BLOCKED", set())
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    wide, labels, meta, problems = fred.fetch(["UNRATE"], freq="A", how="mean")
    assert any("alfred" in u for u in calls)
    assert list(wide["year"]) == [2020, 2021]
    assert wide["UNRATE"].tolist() == [4.0, 6.0]           # '.' is missing, not zero
    assert labels["UNRATE"] == "Unemployment rate" and meta["UNRATE"]["unit"] == "Percent"
    assert problems == []
    import time
    time.sleep(0.2)                                       # both hosts were asked at once
    assert fred._BLOCKED == {fred.CSV_URLS[0]}            # the blocked site is skipped next time


def test_fred_bad_code_is_reported_not_fatal(monkeypatch):
    def fake_get(url, params=None, timeout=None, headers=None):
        if params["id"] == "NOPE":
            return FakeResponse(404, "not found")
        return FakeResponse(200, "observation_date,GDPC1\n2020-01-01,1\n2020-04-01,3\n")

    monkeypatch.setattr(fred.requests, "get", fake_get)
    monkeypatch.setattr(fred, "load_snapshot", lambda: None)
    monkeypatch.setattr(fred, "_BLOCKED", set())
    wide, _, _, problems = fred.fetch(["GDPC1", "NOPE"], freq="A", how="sum")
    assert wide["GDPC1"].tolist() == [4.0]
    assert problems and "NOPE" in problems[0]
    with pytest.raises(fred.FredError):
        fred._clean_code("bad code!")


def test_fred_frequency_helpers():
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    s = pd.Series(range(24), index=idx, dtype=float)
    assert fred.native_frequency(s) == "M"
    q = fred.to_frequency(s, "Q", "last")
    assert len(q) == 8 and q.iloc[0] == 2
    assert fred.to_frequency(s, "native") is s


# --- IMF -------------------------------------------------------------------------------

def test_imf_fetch_filters_and_flags_projections(monkeypatch):
    payload = {"values": {"NGDP_RPCH": {"NGA": {"2019": 2.2, "2020": -1.8, "2031": 4.0},
                                        "GHA": {"2019": 6.5}, "USA": {"2019": 2.3}}}}
    monkeypatch.setattr(imf.requests, "get",
                        lambda url, params=None, timeout=None, headers=None: FakeResponse(200, payload=payload))
    wide, labels, meta, problems = imf.fetch(["NGDP_RPCH"], ["NGA", "GHA"], 2015, 2035)
    assert set(wide["iso3"]) == {"NGA", "GHA"}
    assert wide.loc[wide.iso3 == "NGA", "NGDP_RPCH"].tolist() == [2.2, -1.8, 4.0]
    assert wide.loc[wide.iso3 == "NGA", "country"].iloc[0] == "Nigeria"
    assert labels["NGDP_RPCH"] == "Real GDP growth"
    assert "projections" in meta["NGDP_RPCH"]["notes"]
    assert imf.last_actual_year("World Economic Outlook (October 2026)") == 2025


# --- uploads and merging ---------------------------------------------------------------------

def test_read_upload_csv_encodings_and_stata_labels(tmp_path):
    text = "pays;année;pib\nCôte d'Ivoire;2020;1,5\n".encode("cp1252")
    df, labels, meta = read_upload("x.csv", text)
    assert list(df.columns) == ["pays", "année", "pib"] and df.iloc[0, 0] == "Côte d'Ivoire"

    st = pd.DataFrame({"country": ["A", "B"], "year": [2000, 2001], "gdp": [1.0, 2.0],
                       "region": pd.Categorical(["North", "South"])})
    path = tmp_path / "t.dta"
    st.to_stata(path, write_index=False, variable_labels={"gdp": "GDP per capita"})
    df, labels, meta = read_upload("t.dta", path.read_bytes())
    assert labels["gdp"] == "GDP per capita"
    assert "North" in meta["region"]["notes"]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame({"a": [1]}).to_excel(xw, sheet_name="notes", index=False)
        pd.DataFrame({"year": [2000, 2001], "v": [1, 2]}).to_excel(xw, sheet_name="data", index=False)
    from econlab.data import excel_sheets
    assert excel_sheets(buf.getvalue()) == ["notes", "data"]
    df, _, _ = read_upload("b.xlsx", buf.getvalue(), "data")
    assert list(df.columns) == ["year", "v"]


def test_merge_by_country_year_and_by_year(panel):
    imf_like = pd.DataFrame({"country": ["AAA", "BBB", "EEE"], "iso3": ["AAA", "BBB", "EEE"],
                             "year": [2001, 2001, 2001], "debt": [50.0, 60.0, 70.0]})
    out, msg = merge_data(panel, imf_like, "year", "country", {"debt": "Debt"},
                          {"debt": {"unit": "% of GDP"}}, source="IMF")
    assert len(out.df) == len(panel.df)                            # left: keeps current rows
    assert out.df.loc[(out.df.iso3 == "BBB") & (out.df.year == 2001), "debt"].item() == 60
    assert out.labels["debt"] == "Debt" and out.meta["debt"]["unit"] == "% of GDP"
    outer, _ = merge_data(panel, imf_like, "year", "country", how="outer")
    assert "EEE" in set(outer.df["country"])                       # name filled from new data

    fred_like = pd.DataFrame({"date": pd.to_datetime(["2001-01-01", "2002-01-01"]), "oil": [25.0, 26.0]})
    out2, _ = merge_data(panel, fred_like, "date")                 # dates → years, by year only
    assert out2.df.loc[out2.df.year == 2001, "oil"].eq(25).all()
    with pytest.raises(ValueError, match="Nothing new"):
        merge_data(panel, panel.df[["iso3", "year", "x"]], "year")


# --- data dictionary -------------------------------------------------------------------------

def test_dictionary_build_and_edit(panel):
    ds = Dataset(panel.df.assign(log_x=np.log(panel.df.x.abs())), "year", "country",
                 dict(panel.labels), meta={"x": {"unit": "USD", "source": "Test"}})
    book = dct.build(ds).set_index("Column")
    assert book.loc["country", "Role"] == "Unit (entity)" and book.loc["year", "Role"] == "Time"
    assert book.loc["x", "Unit"] == "USD" and book.loc["x", "Observations"] == 75
    assert book.loc["log_x", "Description"].startswith("Natural log of Ex")
    edited = book.reset_index()
    edited.loc[edited.Column == "y", "Label"] = "Output gap"
    edited.loc[edited.Column == "y", "Unit"] = "% of potential"
    labels, meta, changed = dct.apply_edits(ds, edited)
    assert changed == ["y"] and labels["y"] == "Output gap" and meta["y"]["unit"] == "% of potential"
    assert "| x |" in dct.to_markdown(book.reset_index())
    assert "<h2>x</h2>" in dct.codebook_html(book.reset_index())


# --- descriptive statistics ------------------------------------------------------------------

def test_summary_and_correlations(panel):
    t = dsc.summary(panel.df, ["x", "y"], panel.labels)
    assert t.loc["Ex", "N"] == 75
    assert t.loc["Why", "Mean"] == pytest.approx(panel.df.y.mean())
    assert t.loc["Why", "Skewness"] == pytest.approx(stats.skew(panel.df.y, bias=False))
    r, p, n = dsc.correlation(panel.df, ["x", "y"], "spearman")
    pair = panel.df[["x", "y"]].dropna()
    ref = stats.spearmanr(pair.x, pair.y)
    assert r.loc["x", "y"] == pytest.approx(ref[0]) and p.loc["x", "y"] == pytest.approx(ref[1])
    assert n.loc["x", "y"] == 75
    jt = dsc.correlation_table(r, p, panel.labels)
    assert jt.iloc[0, 1] == "" and jt.iloc[1, 1] == "1"           # lower triangle
    assert "\\toprule" in dsc.to_latex(t)


def test_panel_decomposition_matches_definition(panel):
    dec = dsc.panel_decomposition(panel.df, "country", ["x"])
    x = panel.df.dropna(subset=["x"])
    between = x.groupby("country").x.mean().std()
    within = (x.x - x.groupby("country").x.transform("mean")).std()
    assert dec.iloc[1]["SD"] == pytest.approx(between)
    assert dec.iloc[2]["SD"] == pytest.approx(within)
    assert dsc.within_share(panel.df, "country", "x") < 0.05     # x is almost all between


# --- missing values and outliers ---------------------------------------------------------

def test_missing_analysis(panel):
    assert cl.complete_cases(panel, ["x", "y"]) == 75
    by_t = cl.missing_by_period(panel, ["x"])
    assert by_t.loc[2000, "x"] == 25 and by_t.loc[2010, "x"] == 0
    pat = cl.missing_patterns(panel, ["x", "y"])
    assert pat["Rows"].sum() == 80 and pat.iloc[0]["Rows"] == 75
    mt = cl.missingness_tests(panel, "x", ["y"])
    assert list(mt["Variable"]) == ["Why"]


def test_outlier_rules(panel):
    m = cl.outlier_mask(panel, "y", "mad", 3.5)
    assert m[(panel.df.country == "BBB") & (panel.df.year == 2010)].item()
    spike = cl.outlier_mask(panel, "y", "rolling", 3.0)
    assert spike[(panel.df.country == "BBB") & (panel.df.year == 2010)].item()
    assert cl.outlier_mask(panel, "y", "pct", 5).sum() == 8      # 5% in each tail of 80
    summ = cl.outlier_summary(panel, ["x", "y"], "mad", 3.5)
    assert summ.iloc[0]["Column"] == "y"
    mo = cl.multivariate_outliers(panel, ["x", "y"], 0.001)
    assert mo.iloc[0]["country"] == "BBB" and mo.iloc[0]["year"] == 2010


def test_rename_keeps_dictionary(panel):
    ds = Dataset(panel.df, "year", "country", panel.labels, meta={"x": {"unit": "USD"}})
    out, _ = cl.rename_column(ds, "x", "gdp")
    assert out.meta["gdp"]["unit"] == "USD" and "x" not in out.meta


def test_fred_snapshot_serves_popular_series_offline(monkeypatch):
    """Popular FRED series come from the stored copy without touching the network."""
    from econlab import fred
    if fred.load_snapshot() is None:
        import pytest
        pytest.skip("no FRED snapshot")
    monkeypatch.setattr(fred, "_request", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    wide, labels, meta, problems = fred.fetch(["UNRATE", "CPIAUCSL"], "2000-01-01", "2010-12-31", "A")
    assert list(wide["year"]) == list(range(2000, 2011)) and not problems
    assert 3 < wide["UNRATE"].mean() < 7


def test_worldbank_falls_back_to_small_pages(monkeypatch):
    from econlab import worldbank as wb
    calls = []

    def fake_pages(url, params, tries=wb.RETRIES):
        calls.append(params["per_page"])
        if params["per_page"] == wb.PER_PAGE:
            raise wb.WorldBankUnreachable("timeout")
        return [{"ok": 1}]
    monkeypatch.setattr(wb, "_pages", fake_pages)
    assert wb._paged("u", {"date": "2000:2001"}) == [{"ok": 1}]
    assert calls == [wb.PER_PAGE, wb.SMALL_PAGE]
    # an API error message (bad code) is not retried with small pages
    calls.clear()
    monkeypatch.setattr(wb, "_pages", lambda u, p, tries=0: (calls.append(1), (_ for _ in ()).throw(wb.WorldBankError("bad code")))[1])
    import pytest
    with pytest.raises(wb.WorldBankError):
        wb._paged("u", {})
    assert calls == [1]
