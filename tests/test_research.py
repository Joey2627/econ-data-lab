"""Research questions are answered correctly; the credibility checker flags what it should."""

import numpy as np
import pandas as pd
import pytest

from econlab import advanced as adv
from econlab import credibility as cred
from econlab import models
from econlab import research as rs


@pytest.fixture
def cross():
    rng = np.random.default_rng(3)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n), "noise": rng.normal(size=n),
                      "year": np.tile(range(2000, 2030), 10),
                      "unit": np.repeat([f"U{i}" for i in range(10)], 30)})
    d["y"] = 1 + 2 * d["x"] + rng.normal(size=n)
    return d


@pytest.fixture
def pnl():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(25):
        a = rng.normal()
        for t in range(2000, 2020):
            x = rng.normal() + 0.8 * a
            rows.append(dict(country=f"C{i:02d}", year=t, x=x, w=rng.normal(),
                             y=1 + 2 * x + a + rng.normal()))
    return pd.DataFrame(rows)


def rq(expected="positive", x="x", y="y", qtype="effect"):
    return {"question": "Q?", "type": qtype, "y": y, "x": x, "expected": expected, "saved_at": 0}


def test_verdicts(cross):
    out = models.ols(cross, "y", ["x", "noise"])
    assert rs.answer(rq("positive"), "ols", out, "y")["status"] == "supported"
    assert rs.answer(rq("negative"), "ols", out, "y")["status"] == "contradicted"
    assert rs.answer(rq("any"), "ols", out, "y")["status"] == "found"
    assert rs.answer(rq("positive", x="noise"), "ols", out, "y")["status"] == "not_supported"
    assert rs.answer(rq(), "ols", out, "noise")["status"] == "na"           # wrong outcome
    assert rs.answer(rq(x="other"), "ols", out, "y")["status"] == "na"      # x not in model
    assert rs.answer(None, "ols", out, "y") is None


def test_hypotheses_and_question_text():
    h0, h1 = rs.hypotheses(rq("negative"), {"x": "Inflation", "y": "Growth"})
    assert h0 == "Inflation has no effect on Growth." and h1 == "Inflation lowers Growth."
    assert "long run" in rs.hypotheses(rq(qtype="longrun"))[1]
    assert rs.default_question(rq(qtype="dynamic")) == "Does x help predict y?"
    assert set(rs.METHODS) == set(rs.QUESTION_TYPES)


def test_answers_for_other_models(pnl):
    did_rows = []
    rng = np.random.default_rng(1)
    for i in range(30):
        for t in range(2000, 2020):
            did_rows.append(dict(unit=f"U{i:02d}", year=t,
                                 y=rng.normal() + 3 * (i < 10 and t >= 2010)))
    d = pd.DataFrame(did_rows)
    out = adv.did(d, "unit", "year", "y", treated_units=[f"U{i:02d}" for i in range(10)], start=2010)
    assert rs.answer(rq("positive", x=None, qtype="causal"), "did", out, "y")["status"] == "supported"
    assert rs.answer(rq("positive"), "did", out, "y")["status"] == "na"    # not a causal question

    s = pd.Series(np.arange(40, dtype=float) + np.random.default_rng(0).normal(size=40),
                  index=range(1980, 2020))
    a = adv.arima(s, steps=3)
    assert rs.answer(rq("positive", qtype="forecast"), "arima", a, "y")["status"] in ("supported", "partial")
    assert rs.answer(rq("positive"), "arima", a, "y")["status"] == "na"

    p = models.panel(pnl, "country", "year", "y", ["x", "w"], "fe")
    assert rs.answer(rq("positive"), "panel", p, "y")["status"] == "supported"


def test_score_and_transparency():
    checks = [cred.Check("Data", "a", "pass", ""), cred.Check("Data", "b", "warn", ""),
              cred.Check("Data", "c", "fail", ""), cred.Check("Data", "d", "info", "")]
    assert cred.score(checks) == (50, "Weak")
    assert cred.score([cred.Check("Data", "a", "pass", "")]) == (100, "Strong")
    # identification counts double: (1*1 + 0*2) / 3
    assert cred.score([cred.Check("Data", "a", "pass", ""),
                       cred.Check("Identification", "b", "fail", "")])[0] == 33
    t = cred.transparency(None, 12, None)
    assert [c.status for c in t] == ["warn", "fail"]
    t = cred.transparency({"y": "y", "saved_at": 10}, 2, first_run=20)
    assert [c.status for c in t] == ["pass", "pass"]
    t = cred.transparency({"y": "y", "saved_at": 30}, 2, first_run=20)
    assert t[0].status == "warn" and "after" in t[0].detail


def test_ols_checks_flag_classical_errors_with_heteroskedasticity():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 10, 400)
    d = pd.DataFrame({"x": x, "y": 1 + x + rng.normal(0, 0.2 + x)})
    bad = {c.name: c.status for c in cred.ols(models.ols(d, "y", ["x"], "nonrobust"), "nonrobust")}
    good = {c.name: c.status for c in cred.ols(models.ols(d, "y", ["x"], "HC1"), "HC1")}
    assert bad["Heteroskedasticity"] == "fail" and good["Heteroskedasticity"] == "pass"
    assert bad["Causal identification"] == "warn"


def test_panel_and_did_checks(pnl):
    pooled = {c.name: c.status for c in cred.panel(models.panel(pnl, "country", "year", "y", ["x"],
                                                                "pooled"), "pooled", "clustered")}
    fe = {c.name: c.status for c in cred.panel(models.panel(pnl, "country", "year", "y", ["x"],
                                                            "twfe"), "twfe", "clustered")}
    assert pooled["Unobserved unit differences"] == "fail"
    assert fe["Unobserved unit differences"] == "pass"
    assert fe["Number of clusters"] == "warn"         # 25 countries


def test_robustness_ols_and_panel(cross, pnl):
    t, chk = cred.robustness_ols(cross, "y", ["x", "noise"], "x", "HC1", "unit", "year")
    assert t.iloc[0]["Specification"] == "Baseline"
    assert (t["Result holds?"] == "Yes").all() and chk.status == "pass"
    assert any("Clustered" in s for s in t["Specification"])
    assert any("half" in s for s in t["Specification"])
    t, chk = cred.robustness_panel(pnl, "country", "year", "y", ["x", "w"], "x", "fe", "clustered")
    assert any("Drop one country" in s for s in t["Specification"])
    assert chk.status in ("pass", "warn")


def test_time_series_checks():
    rng = np.random.default_rng(0)
    n = 80
    x = np.cumsum(rng.normal(size=n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] + 0.4 * (2 * x[t - 1] - y[t - 1]) + rng.normal(scale=0.5)
    ts = pd.DataFrame({"y": y, "x": x})
    names = {c.name: c.status for c in cred.ardl(models.ardl(ts, "y", ["x"], 2, 2))}
    assert names["Error-correction term"] == "pass"
    assert names["Order of integration"] == "pass"
    v = {c.name: c.status for c in cred.var(adv.var_model(ts, ["y", "x"], 2))}
    assert v["Stationarity"] == "warn"                # levels of I(1) series
    a = adv.arima(pd.Series(x), steps=3)
    names = {c.name for c in cred.arima(a, pd.Series(x), 3)}
    assert "Beats a naive forecast (holdout)" in names
