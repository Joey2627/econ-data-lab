"""Check the estimators recover known parameters from simulated data."""

import numpy as np
import pandas as pd
import pytest

from econlab import models
from econlab.data import Dataset, gaps, longest_run, transform
from econlab.worldbank import parse_records, to_wide


@pytest.fixture
def ts():
    """y is cointegrated with x: long-run effect 2, adjustment speed -0.4."""
    rng = np.random.default_rng(0)
    n = 80
    x = np.cumsum(rng.normal(size=n))
    z = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = (y[t - 1] + 0.4 * (2 * x[t - 1] - y[t - 1]) + 0.5 * (x[t] - x[t - 1])
                + 0.3 * z[t] + rng.normal(scale=0.5))
    return pd.DataFrame({"year": range(1940, 1940 + n), "y": y, "x": x, "z": z})


@pytest.fixture
def pnl():
    """Unit effects correlated with x, so FE is consistent and RE is not."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(25):
        a = rng.normal()
        for t in range(2000, 2020):
            x = rng.normal() + 0.8 * a
            w = rng.normal()
            rows.append(dict(country=f"C{i:02d}", year=t, x=x, w=w,
                             y=1 + 2 * x - w + a + rng.normal()))
    return pd.DataFrame(rows)


def test_ols_recovers_slopes(ts):
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    d["y"] = 1 + 3 * d["a"] - 2 * d["b"] + rng.normal(size=500)
    for cov in ("HC1", "HC3", "nonrobust", "HAC"):
        out = models.ols(d, "y", ["a", "b"], cov)
        assert out.table.loc["a", "Coefficient"] == pytest.approx(3, abs=0.15)
        assert out.table.loc["b", "Coefficient"] == pytest.approx(-2, abs=0.15)
    assert set(out.vif["Variable"]) == {"a", "b"}


def test_ols_rejects_bad_input(ts):
    with pytest.raises(ValueError):
        models.ols(ts, "y", [])
    with pytest.raises(ValueError):
        models.ols(ts, "y", ["y"])


def test_unit_root_orders(ts):
    table, summary = models.unit_root_table(ts.set_index("year"), ["x", "z"], ["ADF", "KPSS"])
    s = summary.set_index("Variable")
    assert s.loc["x", "ADF"] == "I(1)"
    assert s.loc["z", "ADF"] == "I(0)"
    assert len(table) == 2 * 2 * 2


def test_zivot_andrews_reports_break_year(ts):
    r = models.za_test(ts.set_index("year")["x"])
    assert r["Note"].startswith("break at 19")


def test_ardl_long_run_and_ecm(ts):
    out = models.ardl(ts, "y", ["x", "z"], maxlag=2, maxorder=2)
    assert out.long_run.loc["x", "Coefficient"] == pytest.approx(2, abs=0.15)
    assert out.ecm.iloc[0]["Coefficient"] == pytest.approx(-0.4, abs=0.12)
    assert out.bounds["verdict"].startswith("Cointegration")
    # Our delta-method SEs match statsmodels' own long-run SEs.
    assert out.long_run.loc["x", "Std. error"] == pytest.approx(out.uecm.ci_bse["x"], rel=1e-6)
    cs = models.cusum(out.ardl)
    assert len(cs) > 10 and {"CUSUM", "lower", "upper"} <= set(cs.columns)


def test_ardl_fixed_order(ts):
    out = models.ardl(ts, "y", ["x"], fixed={"p": 2, "x": 1})
    assert out.order == {"p": 2, "x": 1}


def test_ardl_too_short(ts):
    with pytest.raises(ValueError):
        models.ardl(ts.head(10), "y", ["x"])


def test_panel_fe_beats_pooled(pnl):
    fe = models.panel(pnl, "country", "year", "y", ["x", "w"], "fe", "clustered")
    pooled = models.panel(pnl, "country", "year", "y", ["x", "w"], "pooled", "clustered")
    assert fe.table.loc["x", "Coefficient"] == pytest.approx(2, abs=0.15)
    assert pooled.table.loc["x", "Coefficient"] > 2.3  # biased upward by the unit effects
    for m in models.PANEL_MODELS:
        for c in models.PANEL_COV:
            if (m, c) == ("fd", "twoway"):
                with pytest.raises(ValueError):
                    models.panel(pnl, "country", "year", "y", ["x", "w"], m, c)
                continue
            out = models.panel(pnl, "country", "year", "y", ["x", "w"], m, c)
            assert out.table["Std. error"].notna().all(), (m, c)


def test_hausman_prefers_fe(pnl):
    h = models.hausman(pnl, "country", "year", "y", ["x", "w"])
    assert h["p-value"] < 0.01


def test_panel_rejects_duplicates(pnl):
    with pytest.raises(ValueError):
        models.panel(pd.concat([pnl, pnl.head(3)]), "country", "year", "y", ["x"])


def test_panel_unit_root(pnl):
    res, units = models.panel_unit_root(pnl, "country", "year", "w", maxlag=2)
    assert res["Units used"] == 25
    assert res["p-value (χ²)"] < 0.01  # w is white noise: stationary


def test_transforms_stay_within_units(pnl):
    ds = Dataset(pnl, "year", "country")
    lag, name, _ = transform(ds, "x", "lag", 1)
    assert name == "lag1_x"
    first_rows = pnl.groupby("country").head(1).index
    assert lag.loc[first_rows].isna().all()
    d, _, _ = transform(ds, "x", "diff")
    assert d.notna().sum() == len(pnl) - pnl["country"].nunique()


def test_gaps_and_longest_run():
    d = pd.DataFrame({"year": [2000, 2001, 2002, 2005, 2006], "v": range(5)})
    assert gaps(d["year"])
    assert list(longest_run(d, "year")["year"]) == [2000, 2001, 2002]


def test_worldbank_parsing():
    recs = [{"countryiso3code": "GHA", "country": {"id": "GH", "value": "Ghana"},
             "indicator": {"id": "A.B", "value": "Thing"}, "date": str(y), "value": v}
            for y, v in [(2000, 1.5), (2001, None)]]
    long = parse_records(recs)
    wide, labels = to_wide(long)
    assert labels == {"A.B": "Thing"}
    assert list(wide.columns) == ["country", "iso3", "year", "A.B"]
    assert len(wide) == 1  # the all-missing year is dropped


def test_snapshot_filtering(tmp_path):
    from econlab import worldbank as wb
    long = pd.DataFrame({
        "iso3": ["GHA", "GHA", "NGA", "NGA"], "country": ["Ghana", "Ghana", "Nigeria", "Nigeria"],
        "indicator": ["A", "B", "A", "A"], "indicator_name": ["Aa", "Bb", "Aa", "Aa"],
        "year": [2000, 2000, 2000, 2010], "value": [1.0, 2.0, 3.0, 4.0]})
    for c in ("iso3", "country", "indicator", "indicator_name"):
        long[c] = long[c].astype("category")
    path = tmp_path / "snap.parquet"
    long.to_parquet(path)
    snap = wb.load_snapshot(path)
    got = wb.from_snapshot(snap, ["NGA"], ["A"], 1990, 2005)
    assert got["value"].tolist() == [3.0]
    wide, labels = wb.to_wide(wb.from_snapshot(snap, ["all"], ["A", "B"], 1990, 2020))
    assert labels == {"A": "Aa", "B": "Bb"}
    assert len(wide) == 3 and wide["year"].dtype.kind == "i"


def test_api_retries_then_explains(monkeypatch):
    from econlab import worldbank as wb

    class R:
        status_code = 502
    calls = []
    class S:
        def get(self, *a, **k):
            calls.append(k["params"]["per_page"])
            return R()
    monkeypatch.setattr(wb, "_session", lambda: S())
    monkeypatch.setattr(wb.time, "sleep", lambda s: None)
    with pytest.raises(wb.WorldBankError, match="not responding"):
        wb.fetch_indicator(["GHA"], "X", 2000, 2001)
    # a few tries with big pages, then the full retries with small pages
    assert calls == [wb.PER_PAGE] * wb.BIG_TRIES + [wb.SMALL_PAGE] * wb.RETRIES
