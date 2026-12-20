"""New estimators recover known parameters; cleaning steps do what they say."""

import numpy as np
import pandas as pd
import pytest

from econlab import advanced as adv
from econlab import cleaning as cl
from econlab.data import Dataset


@pytest.fixture
def iv_data():
    rng = np.random.default_rng(0)
    n = 600
    z1, z2, u, w = (rng.normal(size=n) for _ in range(4))
    x = z1 + 0.5 * z2 + u + rng.normal(size=n)
    y = 1 + 2 * x + w + 2 * u
    return pd.DataFrame(dict(y=y, x=x, w=w, z1=z1, z2=z2, g=np.repeat(range(60), 10)))


@pytest.fixture
def did_panel():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(30):
        a = rng.normal()
        for t in range(2000, 2020):
            treated, post = i < 10, t >= 2010
            rows.append(dict(unit=f"U{i:02d}", year=t, c=rng.normal(),
                             y=a + 0.1 * (t - 2000) + 3 * (treated and post) + rng.normal()))
    return pd.DataFrame(rows)


def test_iv_fixes_endogeneity(iv_data):
    out = adv.iv2sls(iv_data, "y", ["x"], ["z1", "z2"], ["w"])
    assert out.table.loc["x", "Coefficient"] == pytest.approx(2, abs=0.15)
    assert out.ols_table.loc["x", "Coefficient"] > 2.3          # OLS is biased upward
    assert out.first_stage["First-stage F"].iloc[0] > 10
    tests = out.tests.set_index("Test")
    assert tests.loc["Wu-Hausman (endogeneity)", "p-value"] < 0.01
    assert tests.loc["Sargan (overidentification)", "p-value"] > 0.05
    clustered = adv.iv2sls(iv_data, "y", ["x"], ["z1"], ["w"], "clustered", "g")
    names = set(clustered.tests["Test"])
    assert not any("overid" in t for t in names)                # just identified: no overid test
    assert "Anderson-Rubin (weak-IV robust)" in names


def test_iv_order_condition(iv_data):
    with pytest.raises(ValueError, match="instrument"):
        adv.iv2sls(iv_data, "y", ["x", "w"], ["z1"])
    with pytest.raises(ValueError):
        adv.iv2sls(iv_data, "y", ["x"], ["x"])


def test_quantile_fans_out():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, 2000)
    y = 1 + x + rng.normal(0, 0.2 + 0.3 * x)                    # spread grows with x
    out = adv.quantile_reg(pd.DataFrame({"y": y, "x": x}), "y", ["x"], (0.1, 0.5, 0.9))
    b = {q: t.loc["x", "Coefficient"] for q, t in out.tables.items()}
    assert b[0.1] < b[0.5] < b[0.9]
    assert b[0.5] == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("method", ["classic", "twfe"])
def test_did_recovers_effect(did_panel, method):
    out = adv.did(did_panel, "unit", "year", "y", treated_units=[f"U{i:02d}" for i in range(10)],
                  start=2010, method=method, window=4)
    assert out.estimate.iloc[0]["Coefficient"] == pytest.approx(3, abs=0.4)
    ev = out.event.set_index("k")
    assert ev.loc[-1, "coef"] == 0
    assert abs(ev.loc[-3, "coef"]) < 1 and ev.loc[2, "coef"] > 2
    assert out.event.attrs["pretrend_p"] > 0.05
    if method == "classic":
        assert out.means.loc["Difference (T − C)", "Change"] == pytest.approx(
            out.estimate.iloc[0]["Coefficient"], abs=1e-8)


def test_did_with_treatment_column(did_panel):
    did_panel["treat"] = ((did_panel["unit"] < "U10") & (did_panel["year"] >= 2010)).astype(int)
    out = adv.did(did_panel, "unit", "year", "y", controls=["c"], treat_col="treat")
    assert out.estimate.iloc[0]["Coefficient"] == pytest.approx(3, abs=0.4)


def test_did_needs_controls_group(did_panel):
    with pytest.raises(ValueError, match="control"):
        adv.did(did_panel, "unit", "year", "y", treated_units=list(did_panel["unit"].unique()),
                start=2010)


def test_var_granger_direction():
    rng = np.random.default_rng(3)
    T = 300
    v = np.zeros((T, 2))
    for t in range(1, T):
        v[t] = [0.5 * v[t - 1, 0] + 0.4 * v[t - 1, 1], 0.4 * v[t - 1, 1]] + rng.normal(size=2)
    out = adv.var_model(pd.DataFrame(v, columns=["a", "b"]), ["a", "b"], maxlags=3)
    g = out.granger.set_index(["Cause (x)", "Effect (y)"])
    assert g.loc[("b", "a"), "p-value"] < 0.01
    assert g.loc[("a", "b"), "p-value"] > 0.05
    assert out.stable
    assert out.fevd.groupby(["variable", "step"])["share"].sum().round(6).eq(1).all()


def test_johansen_ranks():
    rng = np.random.default_rng(4)
    p = rng.normal(size=200).cumsum()
    d = pd.DataFrame({"p": p, "q": 0.8 * p + rng.normal(size=200), "r": rng.normal(size=200).cumsum()})
    assert adv.johansen(d, ["p", "q"])[1] == 1
    assert adv.johansen(d, ["p", "r"])[1] == 0


def test_arima_auto_and_forecast():
    rng = np.random.default_rng(5)
    s = pd.Series(np.cumsum(rng.normal(0.5, 1, 80)), index=range(1945, 2025))
    out = adv.arima(s, steps=4)
    assert out.order[1] == 1                                   # a random walk needs one difference
    assert list(out.forecast["period"]) == [2025, 2026, 2027, 2028]
    assert (out.forecast["low"] < out.forecast["forecast"]).all()
    widths = out.forecast["high"] - out.forecast["low"]
    assert widths.is_monotonic_increasing
    fixed = adv.arima(s, order=(1, 1, 0))
    assert fixed.order == (1, 1, 0)


# --- Cleaning -------------------------------------------------------------------------------

@pytest.fixture
def messy():
    df = pd.DataFrame({
        "country": ["A"] * 5 + ["B"] * 5,
        "year": list(range(2000, 2005)) * 2,
        "x": [1.0, np.nan, 3.0, np.nan, 5.0, 10.0, 11.0, np.nan, 13.0, 100.0],
        "y": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0],
    })
    return Dataset(df, "year", "country", {"x": "Ex"}, "test")


def test_interpolate_within_units(messy):
    ds, msg = cl.fill_missing(messy, ["x"], "interpolate")
    a = ds.df[ds.df.country == "A"]["x"].tolist()
    assert a == [1, 2, 3, 4, 5]
    assert ds.df["x"].isna().sum() == 0 and "Filled 3" in msg


def test_ffill_does_not_cross_units():
    df = pd.DataFrame({"country": ["A", "A", "B", "B"], "year": [1, 2, 1, 2],
                       "x": [1.0, 2.0, np.nan, 4.0]})
    ds, _ = cl.fill_missing(Dataset(df, "year", "country"), ["x"], "ffill")
    assert np.isnan(ds.df.loc[(ds.df.country == "B") & (ds.df.year == 1), "x"]).all()


def test_drop_missing(messy):
    ds, _ = cl.fill_missing(messy, ["x"], "drop")
    assert len(ds.df) == 7


def test_outliers(messy):
    m = cl.outlier_mask(messy, "x", "iqr", 1.5)
    assert m.sum() == 1 and messy.df.loc[m, "x"].iloc[0] == 100
    flagged, _ = cl.treat_outliers(messy, "x", "flag")
    assert flagged.df["outlier_x"].sum() == 1
    w, _ = cl.treat_outliers(messy, "x", "winsorize", pct=0.1)
    assert w.df["w_x"].max() < 100
    dropped, _ = cl.treat_outliers(messy, "x", "drop")
    assert len(dropped.df) == 9


def test_filter_balance_rename(messy):
    f, _ = cl.filter_rows(messy, units=["A"], period=(2001, 2003))
    assert set(f.df.country) == {"A"} and f.df.year.between(2001, 2003).all()
    g, _ = cl.filter_rows(messy, col="y", op=">", value=5)
    assert (g.df.y > 5).all()
    with pytest.raises(ValueError, match="every period"):  # A and B both have gaps in x
        cl.balance_panel(messy, ["x"])
    unb = Dataset(messy.df.iloc[:-1], "year", "country")
    bal, _ = cl.balance_panel(unb)
    assert set(bal.df.country) == {"A"}
    r, _ = cl.rename_column(messy, "x", "remit")
    assert "remit" in r.df.columns and r.labels["remit"] == "Ex"
    r2, _ = cl.rename_column(messy, "year", "t")
    assert r2.time == "t"


def test_reshape_round_trip():
    wide = pd.DataFrame({"Country": ["A", "B"], "1990": [1, 2], "1991 [YR1991]": [3, 4]})
    long = cl.wide_to_long(wide, ["Country"])
    assert list(long.columns) == ["Country", "year", "value"] and long["year"].tolist() == [1990, 1990, 1991, 1991]
    long["var"] = "gdp"
    back = cl.long_to_wide(long, ["Country", "year"], "var", "value")
    assert back.shape == (4, 3)


def test_duplicates_and_dummies(messy):
    dup = Dataset(pd.concat([messy.df, messy.df.iloc[[0]]]), "year", "country")
    assert cl.duplicate_count(dup) == 1
    clean, _ = cl.drop_duplicates(dup)
    assert len(clean.df) == 10
    d, _ = cl.dummies_from_column(messy, "country")
    assert "country_B" in d.df.columns and "country_A" not in d.df.columns
    p, _ = cl.period_dummy(messy, "crisis", 2001, 2002)
    assert p.df["crisis"].sum() == 4
    c, _ = cl.condition_dummy(messy, "y", ">", 5, "big")
    assert c.df["big"].sum() == 5
    i, _ = cl.interaction(messy, "x", "y")
    assert i.df["x_x_y"].iloc[0] == 1.0


def test_to_numeric():
    df = pd.DataFrame({"country": ["A", "A"], "year": [1, 2], "v": ["1,234", ".."]})
    ds, msg = cl.to_numeric(Dataset(df, "year", "country"), ["v"])
    assert ds.df["v"].iloc[0] == 1234 and np.isnan(ds.df["v"].iloc[1])
