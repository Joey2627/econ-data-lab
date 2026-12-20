"""New diagnostics in the model workflows, and the standard regression table."""

import numpy as np
import pandas as pd
import pytest

from econlab import advanced as adv
from econlab import models
from econlab import publish as pb


@pytest.fixture
def re_panel():
    """Strong unit effects, uncorrelated with x (so RE is right and BP LM rejects)."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(30):
        a = rng.normal(0, 2)
        for t in range(12):
            x = rng.normal()
            rows.append({"id": f"u{i}", "t": 2000 + t, "x": x, "y": 1 + 0.5 * x + a + rng.normal()})
    return pd.DataFrame(rows)


def test_panel_tests(re_panel):
    t = models.panel_tests(re_panel, "id", "t", "y", ["x"]).set_index("Test")
    assert t.loc["Breusch-Pagan LM (random effects)", "p-value"] < 0.01
    assert t.loc["Pesaran CD (cross-sectional dependence)", "p-value"] > 0.01
    assert "Wooldridge (serial correlation in panel)" in t.index


def test_ols_extras():
    rng = np.random.default_rng(3)
    n = 120
    d = pd.DataFrame({"x1": rng.normal(10, 2, n), "x2": rng.normal(size=n)})
    d["y"] = 5 + 2 * d.x1 + d.x2 + rng.normal(size=n)
    d.loc[0, "y"] += 40                                   # one gross outlier
    out = models.ols(d, "y", ["x1", "x2"], time_series=True)
    tests = set(out.diagnostics["Test"])
    assert any(t.startswith("White") for t in tests)
    assert any(t.startswith("Breusch-Godfrey") for t in tests)
    inf, cut = models.influence(out)
    assert inf.index[0] == 0 and inf.iloc[0]["Influential?"] == "Yes"
    sc = models.standardized_coefs(out, "y")
    b = out.table.loc["x1", "Coefficient"]
    assert sc.loc["x1", "Standardized (beta)"] == pytest.approx(b * d.x1.std() / d.y.std(), rel=1e-6)


def test_ardl_extras():
    rng = np.random.default_rng(11)
    n = 80
    x = np.cumsum(rng.normal(size=n))
    y = 0.5 * x + rng.normal(size=n)
    d = pd.DataFrame({"y": y, "x": x})
    chk = models.integration_check(d, ["y", "x"])
    assert set(chk["OK for ARDL?"]) == {"Yes"}
    rank = models.ardl_ranking(d, "y", ["x"], 2, 2)
    assert rank["Model"].iloc[0].startswith("ARDL(") and rank.iloc[0, -1] == 0
    out = models.ardl(d, "y", ["x"], 2, 2)
    cq = models.cusumsq(out.ardl)
    assert cq["CUSUMSQ"].iloc[-1] == pytest.approx(1.0)


def test_iv_estimators_and_first_stage():
    rng = np.random.default_rng(0)
    n = 500
    z1, z2, u = rng.normal(size=(3, n))
    x = 0.8 * z1 + 0.5 * z2 + u + rng.normal(size=n)
    d = pd.DataFrame({"y": 1 + 2 * x + 1.5 * u + rng.normal(size=n), "x": x, "z1": z1, "z2": z2})
    for est in adv.IV_ESTIMATORS:
        out = adv.iv2sls(d, "y", ["x"], ["z1", "z2"], estimator=est)
        assert out.table.loc["x", "Coefficient"] == pytest.approx(2, abs=0.2)
        assert out.estimator == est
    assert out.tests["Test"].str.contains("Hansen J").any()          # GMM overid test
    assert set(out.first_coefs.index.get_level_values(1)) == {"z1", "z2"}
    null = d.assign(y=1 + 1.5 * u + rng.normal(size=n))
    ar = adv.iv2sls(null, "y", ["x"], ["z1", "z2"]).tests.set_index("Test")
    assert ar.loc["Anderson-Rubin (weak-IV robust)", "p-value"] > 0.05


def test_var_extras_and_table():
    rng = np.random.default_rng(5)
    n = 150
    e = rng.normal(size=(n, 2))
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t] = [0.5 * y[t - 1, 0] + 0.2 * y[t - 1, 1], 0.3 * y[t - 1, 1]] + e[t]
    d = pd.DataFrame(y, columns=["a", "b"])
    out = adv.var_model(d, ["a", "b"], 2, lag=1, steps=5)
    assert (out.roots["Modulus"] < 1).all() and out.stable
    assert out.roots["Modulus"].max() == pytest.approx(0.5, abs=0.15)
    assert set(out.forecast["step"]) == set(range(1, 6))
    assert (out.forecast["low"] < out.forecast["high"]).all()
    assert out.block.set_index("Equation").loc["a", "p-value"] < 0.05   # b helps predict a
    cols = [pb.column_from("var", out, {"a": "Alpha"}, equation=c) for c in ["a", "b"]]
    table = pb.regression_table(cols, {"a": "Alpha"})
    labels = [r[0] for r in table.rows]
    assert "Alpha (t−1)" in labels and table.names[0] == "Alpha"


def test_standard_coef_layout():
    from econlab.ui import standard_coefs
    t = pd.DataFrame({"Coefficient": [1.0], "Std. error": [0.5], "p-value": [0.04]}, index=["x"])
    s = standard_coefs(t)
    assert list(s.columns) == ["Coefficient", "Std. error", "t", "p-value", "CI low (95%)",
                               "CI high (95%)", ""]
    assert s.loc["x", "CI low (95%)"] == pytest.approx(1 - 1.96 * 0.5) and s.loc["x", ""] == "**"
