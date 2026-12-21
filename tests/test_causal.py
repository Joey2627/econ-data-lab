"""Regression discontinuity, synthetic control and staggered DiD reproduce Stata.

Reference numbers come from Stata 18 with rdrobust 11.1.2 / rddensity, synth (Prop. 99
data, smoking.dta), csdid 2.0.3 (analytical, pointwise), bacondecomp and
eventstudyinteract, run on the same CSV files in tests/data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from econlab import causal as ca

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def mpdta():
    return pd.read_csv(DATA / "mpdta.csv")


@pytest.fixture(scope="module")
def smoking():
    return pd.read_csv(DATA / "smoking.csv")


@pytest.fixture(scope="module")
def rdsim():
    # x ~ U(-1, 1), y = 0.5 + 0.8x - 0.3x² + 0.4z + 1·(x ≥ 0) + e; fuzzy: P(d=1) jumps by 0.6
    return pd.read_csv(DATA / "rd_sim.csv")


# --- Regression discontinuity ----------------------------------------------------------

def test_rd_matches_stata_rdrobust(rdsim):
    out = ca.rd(rdsim, "y", "x", balance=["z"])
    e = out.estimate
    assert out.h[0] == pytest.approx(0.31078014, abs=1e-5)
    assert out.b[0] == pytest.approx(0.483264, abs=1e-5)
    assert e.loc["Conventional", "Coefficient"] == pytest.approx(0.94158641, abs=1e-5)
    assert e.loc["Conventional", "Std. error"] == pytest.approx(0.16397573, abs=1e-5)
    assert e.loc["Robust", "Coefficient"] == pytest.approx(0.90230266, abs=1e-5)
    assert e.loc["Robust", "Std. error"] == pytest.approx(0.19331619, abs=1e-5)
    assert e.loc["Robust", "CI low (95%)"] == pytest.approx(0.5234099, abs=1e-5)
    assert e.loc["Robust", "CI high (95%)"] == pytest.approx(1.28119, abs=1e-5)
    # the true jump (1) is inside the robust interval
    assert e.loc["Robust", "CI low (95%)"] < 1 < e.loc["Robust", "CI high (95%)"]
    # density test (rddensity: T = -1.0047, p = 0.3150, h = 0.365 / 0.449)
    dens = out.density.iloc[0]
    assert dens["Statistic"] == pytest.approx(-1.0047, abs=1e-4)
    assert dens["p-value"] == pytest.approx(0.3150, abs=1e-4)
    assert dens["Bandwidth left"] == pytest.approx(0.365, abs=1e-3)
    # sensitivity row at h reproduces the main estimate; five multiples
    sens = out.sensitivity.set_index("Bandwidth multiple")
    assert list(sens.index) == [0.5, 0.75, 1.0, 1.5, 2.0]
    assert sens.loc[1.0, "Estimate"] == pytest.approx(0.94158641, abs=1e-5)
    # placebo cutoffs and balance: nothing significant
    assert len(out.placebo) == 4 and (out.placebo["Robust p-value"] > 0.05).all()
    assert out.balance.loc["z", "Robust p-value"] > 0.05
    # plot data
    assert {"x", "y", "CI low", "CI high", "side"} <= set(out.bins.columns)
    assert set(out.fit["side"]) == {"left", "right"}
    assert set(out.stats.columns) == {"Value"} and len(out.data) == 1000


@pytest.mark.parametrize("kw, h, conv, conv_se, rb, rb_se", [
    (dict(p=2, kernel="uniform"), .26687034, .84706447, .23793483, .79273464, .26246319),
    (dict(kernel="epanechnikov", covariates=["z"]), .24319607, .99236892, .13866228,
     1.0211561, .16612196),
    (dict(cluster="cl"), .30855361, .93952088, .16618482, .89769644, .19525405),
])
def test_rd_options_match_stata(rdsim, kw, h, conv, conv_se, rb, rb_se):
    out = ca.rd(rdsim, "y", "x", diagnostics=False, **kw)
    e = out.estimate
    assert out.h[0] == pytest.approx(h, abs=1e-5)
    assert e.loc["Conventional", "Coefficient"] == pytest.approx(conv, abs=1e-5)
    assert e.loc["Conventional", "Std. error"] == pytest.approx(conv_se, abs=1e-5)
    assert e.loc["Robust", "Coefficient"] == pytest.approx(rb, abs=1e-5)
    assert e.loc["Robust", "Std. error"] == pytest.approx(rb_se, abs=1e-5)


def test_fuzzy_rd_matches_stata(rdsim):
    out = ca.rd(rdsim, "yf", "x", fuzzy="d", diagnostics=False)
    assert out.h[0] == pytest.approx(.18122287, abs=1e-5)
    assert out.estimate.loc["Conventional", "Coefficient"] == pytest.approx(.99359643, abs=1e-5)
    assert out.estimate.loc["Robust", "Std. error"] == pytest.approx(.45081827, abs=1e-5)
    assert out.first_stage.loc["Conventional", "Coefficient"] == pytest.approx(.60681062,
                                                                               abs=1e-5)


def test_rd_errors(rdsim):
    with pytest.raises(ValueError, match="Too few observations"):
        ca.rd(rdsim, "y", "x", cutoff=5)
    with pytest.raises(ValueError, match="Kernel"):
        ca.rd(rdsim, "y", "x", kernel="gaussian")
    with pytest.raises(ValueError, match="not found"):
        ca.rd(rdsim, "y", "nope")
    with pytest.raises(ValueError, match="different"):
        ca.rd(rdsim, "x", "x")


# --- Synthetic control ----------------------------------------------------------------

ADH = dict(predictors=["lnincome", "retprice", "age15to24", ("beer", 1984, 1988)],
           predictor_period=(1980, 1988), outcome_lags=[1975, 1980, 1988])


def test_synth_regression_v_matches_stata(smoking):
    # Stata `synth ... trunit(3) trperiod(1989) xperiod(1980(1)1988)` (regression-based V)
    out = ca.synth(smoking, "state", "year", "cigsale", "California", 1989,
                   v_method="regression", placebos=False, leave_one_out=False, **ADH)
    w = out.weights.set_index("Unit")["Weight"]
    assert w["Colorado"] == pytest.approx(.356, abs=1e-3)
    assert w["Connecticut"] == pytest.approx(.083, abs=1e-3)
    assert w["Nevada"] == pytest.approx(.217, abs=1e-3)
    assert w["Utah"] == pytest.approx(.344, abs=1e-3)
    assert out.pre_rmspe == pytest.approx(2.03785, abs=1e-4)
    assert out.v_weights["cigsale (1975)"] == pytest.approx(.52669053, abs=1e-5)
    assert w.sum() == pytest.approx(1) and (w >= 0).all()


def test_synth_nested_recovers_adh_weights(smoking):
    out = ca.synth(smoking, "state", "year", "cigsale", "California", 1989,
                   placebos=False, leave_one_out=False, **ADH)
    w = out.weights.set_index("Unit")["Weight"]
    published = {"Colorado": .164, "Connecticut": .069, "Montana": .199, "Nevada": .234,
                 "Utah": .334}
    for k, v in published.items():
        assert w[k] == pytest.approx(v, abs=0.01)
    assert w.drop(list(published)).sum() < 0.01
    # at least as good a pre-treatment fit as Stata's nested optimum (RMSPE 1.773)
    assert out.pre_rmspe < 1.775
    bal = out.balance
    assert bal.loc["cigsale (1980)", "Treated"] == pytest.approx(120.2, abs=1e-3)
    assert {"Treated", "Synthetic", "Donor mean", "V weight"} <= set(bal.columns)


def test_synth_inference(smoking):
    out = ca.synth(smoking, "state", "year", "cigsale", "California", 1989,
                   v_method="regression", in_time_start=1980, **ADH)
    # California has the largest post/pre RMSPE ratio of the 39 states: p = 1/39 (ADH 2010)
    t = out.tests.set_index("Test")
    row = t.loc["Permutation test: post/pre RMSPE ratio (all placebos)"]
    assert row["p-value"] == pytest.approx(1 / 39)
    assert out.placebo_table["Unit"].iloc[0] == "California"
    assert out.placebo_gaps["unit"].nunique() == 39
    assert set(out.leave_one_out["dropped"]) == {"Colorado", "Connecticut", "Nevada", "Utah"}
    assert out.path["Gap"].iloc[-1] < -20                  # large fall in sales by 2000
    pre = out.in_time[out.in_time["year"] < 1989]
    assert pre["Gap"].abs().mean() < 5                      # no "effect" at the fake 1980 start


def test_synth_errors(smoking):
    with pytest.raises(ValueError, match="not in"):
        ca.synth(smoking, "state", "year", "cigsale", "Atlantis", 1989)
    with pytest.raises(ValueError, match="two pre-treatment"):
        ca.synth(smoking, "state", "year", "cigsale", "California", 1971)
    with pytest.raises(ValueError, match="donor pool"):
        ca.synth(smoking, "state", "year", "cigsale", "California", 1989, donors=["Utah"])
    with pytest.raises(ValueError, match="Outcome lag"):
        ca.synth(smoking, "state", "year", "cigsale", "California", 1989, outcome_lags=[1995])


# --- Callaway & Sant'Anna --------------------------------------------------------------

def test_cs_never_varying_matches_csdid(mpdta):
    out = ca.callaway_santanna(mpdta, "countyreal", "year", "lemp", first_treat="first_treat")
    g = out.att_gt.set_index(["Group", "Time"])
    assert g.loc[(2004, 2004), "ATT"] == pytest.approx(-.0105032, abs=1e-6)
    assert g.loc[(2004, 2004), "Std. error"] == pytest.approx(.023251, abs=1e-5)
    assert g.loc[(2006, 2004), "ATT"] == pytest.approx(.00652005, abs=1e-6)
    assert g.loc[(2007, 2007), "ATT"] == pytest.approx(-.0260544, abs=1e-6)
    assert g.loc[(2007, 2007), "Std. error"] == pytest.approx(.0166554, abs=1e-6)
    o = out.overall
    assert o.loc["Simple weighted ATT", "Coefficient"] == pytest.approx(-.0399513, abs=1e-6)
    assert o.loc["Simple weighted ATT", "Std. error"] == pytest.approx(.012034, abs=1e-5)
    assert o.loc["Event-study average (e ≥ 0)", "Coefficient"] == pytest.approx(-.0772398,
                                                                                 abs=1e-6)
    assert o.loc["Event-study average (e ≥ 0)", "Std. error"] == pytest.approx(.019965, abs=1e-5)
    assert o.loc["Group-weighted ATT", "Coefficient"] == pytest.approx(-.0310183, abs=1e-6)
    assert o.loc["Group-weighted ATT", "Std. error"] == pytest.approx(.0124461, abs=1e-6)
    assert o.loc["Calendar-time average ATT", "Coefficient"] == pytest.approx(-.0417004,
                                                                              abs=1e-6)
    assert o.loc["Calendar-time average ATT", "Std. error"] == pytest.approx(.0159719, abs=1e-6)
    ev = out.event
    assert ev.loc[0, "ATT"] == pytest.approx(-.0199318, abs=1e-6)
    assert ev.loc[0, "Std. error"] == pytest.approx(.0118264, abs=1e-6)
    assert ev.loc[-2, "ATT"] == pytest.approx(-.0005631, abs=1e-6)
    assert out.by_group.loc[2004, "ATT"] == pytest.approx(-.0797491, abs=1e-6)
    assert out.by_time.loc[2006, "ATT"] == pytest.approx(-.048816, abs=1e-6)
    assert out.by_time.loc[2006, "Std. error"] == pytest.approx(.0201259, abs=1e-6)
    assert out.tests["p-value"].iloc[0] == pytest.approx(0.16812, abs=1e-4)


def test_cs_notyet_universal_and_treat_col(mpdta):
    d = mpdta.assign(D=((mpdta.first_treat > 0) & (mpdta.year >= mpdta.first_treat)).astype(int))
    out = ca.callaway_santanna(d, "countyreal", "year", "lemp", treat_col="D",
                               control="notyet", base_period="universal")
    g = out.att_gt.set_index(["Group", "Time"])
    assert g.loc[(2004, 2004), "ATT"] == pytest.approx(-.0193723, abs=1e-6)
    assert g.loc[(2004, 2004), "Std. error"] == pytest.approx(.0223101, abs=1e-6)
    assert g.loc[(2006, 2003), "ATT"] == pytest.approx(.00450181, abs=1e-6)
    assert g.loc[(2006, 2005), "ATT"] == 0                      # reference period
    assert out.overall.loc["Simple weighted ATT", "Coefficient"] == pytest.approx(-.0397636,
                                                                                  abs=1e-6)
    assert out.overall.loc["Simple weighted ATT", "Std. error"] == pytest.approx(.0120524,
                                                                                 abs=1e-6)
    assert out.event.loc[-3, "ATT"] == pytest.approx(.0269566, abs=1e-6)
    assert out.event.loc[1, "Std. error"] == pytest.approx(.0169464, abs=1e-6)


@pytest.mark.parametrize("method, att, se, simple", [
    ("reg", -.0149112, .0220557, -.0419686),
    ("dr", -.0145296, .0221291, -.0417518),
])
def test_cs_covariates_match_csdid(mpdta, method, att, se, simple):
    out = ca.callaway_santanna(mpdta, "countyreal", "year", "lemp", first_treat="first_treat",
                               covariates=["lpop"], method=method)
    g = out.att_gt.set_index(["Group", "Time"])
    assert g.loc[(2004, 2004), "ATT"] == pytest.approx(att, abs=1e-6)
    assert g.loc[(2004, 2004), "Std. error"] == pytest.approx(se, abs=1e-6)
    assert out.overall.loc["Simple weighted ATT", "Coefficient"] == pytest.approx(simple, abs=1e-6)


def test_cs_bootstrap_bands(mpdta):
    out = ca.callaway_santanna(mpdta, "countyreal", "year", "lemp", first_treat="first_treat",
                               bootstrap=499, seed=1)
    ev = out.event
    assert (ev["Band low"] <= ev["CI low"] + 1e-12).all()        # uniform bands are wider
    assert ev["Bootstrap s.e."].iloc[-1] == pytest.approx(ev["Std. error"].iloc[-1], rel=0.15)


def test_cs_errors(mpdta):
    with pytest.raises(ValueError, match="either"):
        ca.callaway_santanna(mpdta, "countyreal", "year", "lemp")
    nevr = mpdta[mpdta.first_treat > 0]
    with pytest.raises(ValueError, match="no never-treated"):
        ca.callaway_santanna(nevr, "countyreal", "year", "lemp", first_treat="first_treat")
    bad = mpdta.assign(D=(mpdta.year == 2005).astype(int))
    with pytest.raises(ValueError, match="absorbing"):
        ca.callaway_santanna(bad, "countyreal", "year", "lemp", treat_col="D")


# --- Goodman-Bacon and Sun-Abraham -----------------------------------------------------

def test_bacon_matches_bacondecomp(mpdta):
    out = ca.bacon(mpdta, "countyreal", "year", "lemp", first_treat="first_treat")
    assert out.twfe == pytest.approx(-.0365489, abs=1e-6)
    c = out.comparisons
    assert c["Weight"].sum() == pytest.approx(1)
    assert (c["Estimate"] * c["Weight"]).sum() == pytest.approx(out.twfe, abs=1e-10)
    never = out.summary.loc["Treated vs never treated"]
    assert never["Weight"] == pytest.approx(.8627744133, abs=1e-7)
    assert never["Average estimate"] == pytest.approx(-.0407396755, abs=1e-7)
    row = c[(c["Treated group"] == 2004) & (c["Control group"] == 2006)].iloc[0]
    assert row["Estimate"] == pytest.approx(-.0456078239, abs=1e-7)
    assert row["Weight"] == pytest.approx(.0052931759, abs=1e-7)
    row = c[(c["Treated group"] == 2006) & (c["Control group"] == 2004)].iloc[0]
    assert row["Estimate"] == pytest.approx(.0542869382, abs=1e-7)


def test_bacon_needs_balanced_panel(mpdta):
    with pytest.raises(ValueError, match="balanced"):
        ca.bacon(mpdta.iloc[1:], "countyreal", "year", "lemp", first_treat="first_treat")


def test_sun_abraham_matches_eventstudyinteract(mpdta):
    out = ca.sun_abraham(mpdta, "countyreal", "year", "lemp", first_treat="first_treat")
    ev = out.event
    b = {-4: .00330635, -3: .02502181, -2: .02445872, 0: -.01993181, 1: -.05095736,
         2: -.1372587, 3: -.10081137}
    for k, v in b.items():
        assert ev.loc[k, "Estimate"] == pytest.approx(v, abs=1e-7)
    # single-cohort periods: identical s.e.; pooled periods within 1% (Stata adds the
    # sampling variance of the cohort shares)
    assert ev.loc[-4, "Std. error"] == pytest.approx(.0245551, abs=1e-6)
    assert ev.loc[2, "Std. error"] == pytest.approx(.0365895, abs=1e-6)
    assert ev.loc[0, "Std. error"] == pytest.approx(.0118761, rel=0.01)
    w = out.cohort.groupby("Relative period")["Weight"].sum()
    assert np.allclose(w, 1)
    assert out.cohort.set_index(["Cohort", "Relative period"]).loc[(2007, -3), "Weight"] == \
        pytest.approx(.76608187, abs=1e-7)


def test_sun_abraham_last_cohort_control(mpdta):
    out = ca.sun_abraham(mpdta[mpdta.first_treat > 0], "countyreal", "year", "lemp",
                         first_treat="first_treat", control="last")
    assert out.event.index.max() == 2          # periods from 2007 on are dropped
    with pytest.raises(ValueError, match="no never-treated"):
        ca.sun_abraham(mpdta[mpdta.first_treat > 0], "countyreal", "year", "lemp",
                       first_treat="first_treat")
