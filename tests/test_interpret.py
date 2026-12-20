"""The plain-language readings say what the numbers say."""

import numpy as np
import pandas as pd
import pytest

from econlab import advanced as adv
from econlab import interpret as it
from econlab import models


def text(points):
    return it.as_paragraph(points)


@pytest.fixture
def ts():
    rng = np.random.default_rng(0)
    n = 80
    x = np.cumsum(rng.normal(size=n))
    z = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = (y[t - 1] + 0.4 * (2 * x[t - 1] - y[t - 1]) + 0.5 * (x[t] - x[t - 1])
                + 0.3 * z[t] + rng.normal(scale=0.5))
    return pd.DataFrame({"year": range(1940, 1940 + n), "y": y, "x": x, "z": z})


def test_effect_wording_reads_logs_and_percent():
    labels = {"log_gdp": "ln GDP", "log_inv": "ln investment", "infl": "Inflation (%)",
              "unemp": "Unemployment (%)"}
    assert "1% increase in **ln investment** is associated with a **0.5% rise**" in \
        it.effect(0.5, "log_inv", "log_gdp", labels)
    assert "one-unit increase in **x** is associated with a **10.52% rise**" in \
        it.effect(0.1, "x", "log_gdp", labels)
    assert "**0.3 percentage-point fall** in Unemployment (%)" in \
        it.effect(-0.3, "infl", "unemp", labels)
    assert it.effect(2, "x", "y", None).startswith("A one-unit increase in **x**")


def test_plural():
    assert [it.plural(w) for w in ("country", "unit", "day", "box")] ==         ["countries", "units", "days", "boxes"]


def test_significance_and_numbers():
    assert "1%" in it.significance(0.001)
    assert "weakly" in it.significance(0.07)
    assert it.significance(0.4).startswith("not statistically")
    assert it.num(12345.6) == "12,346" and it.num(2.5) == "2.5" and it.num(0.01234) == "0.0123"


def test_ols_reading():
    rng = np.random.default_rng(3)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n), "noise": rng.normal(size=n)})
    d["y"] = 1 + 2 * d["x"] + rng.normal(size=n)
    out = models.ols(d, "y", ["x", "noise"])
    t = text(it.ols(out, "y"))
    assert "A one-unit increase in x is associated with a 2" in t
    assert "No clear effect of noise" in t
    assert "associations" in t and "**" not in t
    assert it.as_paragraph(["**a** (p < 0.01) <b>b</b> (p > 0.1)"]) == "a (p < 0.01) b (p > 0.1)"


def test_ardl_reading(ts):
    out = models.ardl(ts, "y", ["x", "z"], maxlag=2, maxorder=2)
    t = text(it.ardl(out, "y"))
    assert t.startswith("Long-run relationship found")
    assert "in the long run, a one-unit increase in x" in t.lower()
    assert "half-life" in t


def test_unit_root_recommendation(ts):
    _, summary = models.unit_root_table(ts.set_index("year"), ["x", "z"], ["ADF", "KPSS"])
    t = text(it.unit_root(summary, ["ADF", "KPSS"]))
    assert "z is I(0)" in t or "z: the tests disagree" in t
    assert "ARDL" in t or "stationary" in t


def test_iv_reading():
    rng = np.random.default_rng(0)
    n = 600
    z1, z2, u, w = (rng.normal(size=n) for _ in range(4))
    x = z1 + 0.5 * z2 + u + rng.normal(size=n)
    df = pd.DataFrame(dict(y=1 + 2 * x + w + 2 * u, x=x, w=w, z1=z1, z2=z2))
    out = adv.iv2sls(df, "y", ["x"], ["z1", "z2"], ["w"])
    t = text(it.iv(out, "y", ["x"], ["z1", "z2"]))
    assert "Instruments are strong" in t
    assert "overstate" in t                       # OLS is biased upward here
    assert "the regressor is endogenous" in t
    assert "no evidence against the instruments" in t


def test_did_and_quantile_reading():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(30):
        a = rng.normal()
        for t in range(2000, 2020):
            rows.append(dict(unit=f"U{i:02d}", year=t, y=10 + a + 0.1 * (t - 2000)
                             + 3 * (i < 10 and t >= 2010) + rng.normal()))
    d = pd.DataFrame(rows)
    out = adv.did(d, "unit", "year", "y", treated_units=[f"U{i:02d}" for i in range(10)],
                  start=2010)
    t = text(it.did(out, "y", "year"))
    assert "y in treated units changed by 2.89 more than in control units" in t
    assert "Parallel trends" in t

    x = rng.uniform(0, 10, 2000)
    q = adv.quantile_reg(pd.DataFrame({"y": 1 + x + rng.normal(0, 0.2 + 0.3 * x), "x": x}),
                         "y", ["x"], (0.1, 0.5, 0.9))
    assert "rises clearly across the distribution" in text(it.quantile(q, "y", ["x"]))


def test_var_arima_johansen_reading(ts):
    out = adv.var_model(ts[["y", "x"]].diff().dropna(), ["y", "x"], maxlags=2)
    t = text(it.var(out))
    assert "VAR with" in t and "forecast uncertainty" in t
    a = adv.arima(ts.set_index("year")["x"], steps=3)
    t = text(it.arima(a, "x"))
    assert "Forecast: x goes from" in t and "2022" in t
    assert it.johansen(0, 2)[0].startswith("**No cointegration")
    assert "VECM" in it.johansen(1, 2)[0]
