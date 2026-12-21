"""Composite indices: checked against Stata 18 on its auto dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from econlab import cleaning
from econlab import compindex as ci
from econlab.data import Dataset

DATA = Path(__file__).parent / "data" / "stata_auto_index.csv"


@pytest.fixture
def auto():
    order = ["mpg", "weight", "length", "turn", "displacement", "trunk", "headroom"]
    return pd.read_csv(DATA)[order]   # the variable order used in Stata


def test_matches_stata(auto):
    # pca mpg weight length turn displacement trunk headroom
    p = ci.pca(auto)
    assert np.allclose(p.eigen["Eigenvalue"], [5.17108648, 0.83051281, 0.31878034, 0.30155585,
                                               0.22380190, 0.11369837, 0.04056425], atol=1e-7)
    assert np.allclose(p.vectors.loc[["mpg", "weight", "headroom"], "Comp1"],
                       [-0.37205970, 0.42082426, 0.27792495], atol=1e-7)
    # estat kmo
    k, per = ci.kmo(auto)
    assert round(k, 4) == 0.8899 and round(per["mpg"], 4) == 0.9719
    # factor, pf
    val, L = ci.principal_factors(auto)
    assert np.allclose(val[:3], [4.95175, 0.40081, 0.05147], atol=1e-5)
    assert np.allclose(L[:2, 0], [-0.80946366, 0.96754363], atol=1e-7)
    # factor, pf factors(2); rotate, varimax  (and with normalize)
    assert np.allclose(ci.varimax(L[:, :2])[0], [-0.76686971, -0.27849529], atol=1e-6)
    assert np.allclose(ci.varimax(L[:, :2], normalize=True)[0], [-0.73674639, -0.35050468], atol=1e-6)
    # replace mpg = -mpg; alpha ..., std item
    x = auto.assign(mpg=-auto["mpg"])
    assert round(ci.cronbach_alpha(x), 4) == 0.9381
    it = ci.item_rest(x)
    assert round(it.loc["headroom", "Item-rest correlation"], 4) == 0.5544
    assert round(it.loc["headroom", "Alpha if dropped"], 4) == 0.9499


def test_build_options(auto):
    cols = list(auto.columns)
    for w in ("equal", "pca1", "pca", "factor", "entropy"):
        for a in ("arithmetic", "geometric"):
            o = ci.build_index(auto, cols, ["mpg"], "zscore", w, a)
            assert np.isclose(o.weights["Weight"].sum(), 1)
            assert np.isclose(o.index.min(), 0) and np.isclose(o.index.max(), 100)
            # bigger cars score higher on a "size" index
            assert o.index.corr(auto["weight"]) > 0.7
    o = ci.build_index(auto, cols, ["mpg"], weighting="custom", custom={"weight": 1, "length": 1})
    assert set(o.weights.query("Weight > 0").index) == {"weight", "length"}
    g = ci.build_index(auto, cols, ["mpg"], groups={"size": cols[1:5], "space": ["trunk", "headroom", "mpg"]})
    assert list(g.sub.columns) == ["size", "space"] and np.isclose(g.weights["Weight"].sum(), 1)
    with pytest.raises(ValueError):
        ci.build_index(auto, ["mpg"])


def test_panel_sensitivity_and_dataset():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(15):
        f = rng.normal()
        for t in range(2000, 2010):
            rows.append({"country": f"C{i:02d}", "year": t, "a": f + rng.normal(0, .3),
                         "b": f + rng.normal(0, .3), "c": -f + rng.normal(0, .3)})
    df = pd.DataFrame(rows)
    s = ci.sensitivity(df, ["a", "b", "c"], ["c"], entity="country", time="year")
    assert s["variants"]["Spearman ρ with baseline"].min() > 0.8
    assert len(s["units"]) == 15 and s["period"] == 2009 and len(s["drop"]) == 3
    ds = Dataset(df, "year", "country", {}, "test")
    new, msg = cleaning.add_index(ds, "fin_index", ["a", "b", "c"], invert=["c"])
    assert "fin_index" in new.df and new.meta["fin_index"]["index_spec"]["cols"] == ["a", "b", "c"]
    assert "Nardo" in new.meta["fin_index"]["description"]
    with pytest.raises(ValueError):
        cleaning.add_index(new, "fin_index", ["a", "b"])


def test_geometric_keeps_direction_with_negative_weights():
    # Two indicators move together, a third against them: PCA weights have mixed signs.
    rng = np.random.default_rng(0)
    f = rng.normal(size=200)
    df = pd.DataFrame({"a": f + rng.normal(0, .5, 200), "b": f + rng.normal(0, .5, 200),
                       "c": -f + rng.normal(0, 2, 200)})
    ar = ci.build_index(df, ["a", "b", "c"], weighting="pca1").index
    ge = ci.build_index(df, ["a", "b", "c"], weighting="pca1", aggregate="geometric").index
    assert ar.corr(ge, method="spearman") > 0.8
