"""Cointegration/VECM, bootstrap inference and advanced IV against Stata 18.

Reference numbers come from Stata 18 BE: `vec`, `vecrank`, `vecnorm`, `irf`, `fcast`,
`lrtest` (weak exogeneity via aconstraints), `ghansen` and `egranger` (SSC) on
`webuse lutkepohl2`; `boottest` (SSC) on `sysuse auto` and `webuse nlswork`;
`ivreg2`/`ranktest` (SSC) on `webuse hsng2`; `xtivreg, fe` on `webuse nlswork`.
The datasets are stored in tests/data/inference_*.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from econlab import inference as inf

DATA = Path(__file__).parent / "data"
COLS = ["ln_inv", "ln_inc", "ln_consump"]


@pytest.fixture(scope="module")
def lutk():
    return pd.read_csv(DATA / "inference_lutkepohl2.csv")


@pytest.fixture(scope="module")
def hsng():
    return pd.read_csv(DATA / "inference_hsng2.csv")


@pytest.fixture(scope="module")
def vec1(lutk):
    # Stata: vec ln_inv ln_inc ln_consump, rank(1) lags(2)
    return inf.vecm(lutk, COLS, rank=1, k_ar_diff=1, deterministic="co", steps=12)


def close(a, b, rtol=1e-4, atol=0.0):
    assert a == pytest.approx(b, rel=rtol, abs=atol)


# --- VECM ----------------------------------------------------------------------------

def test_vecm_beta_alpha_match_stata(vec1):
    b = vec1.beta
    close(b.loc[("_ce1", "ln_inc"), "Coefficient"], 49.33966)
    close(b.loc[("_ce1", "ln_inc"), "Std. error"], 10.70426)
    close(b.loc[("_ce1", "ln_consump"), "Coefficient"], -52.11718)
    close(b.loc[("_ce1", "ln_consump"), "Std. error"], 11.07419)
    close(b.loc[("_ce1", "const (implied)"), "Coefficient"], 8.150933)
    assert np.isnan(b.loc[("_ce1", "ln_inv"), "Std. error"])
    a = vec1.alpha["Coefficient"].values
    se = vec1.alpha["Std. error"].values
    np.testing.assert_allclose(a, [-.0060958, .0017521, .0055999], rtol=2e-4)
    np.testing.assert_allclose(se, [.0065601, .001736, .0014838], rtol=2e-4)
    g = vec1.short_run.loc[("D.ln_inv", "L1.D.ln_inv")]
    close(g["Coefficient"], -.2326582)
    close(g["Std. error"], .1096894)
    close(vec1.stats.loc["Log-likelihood", "Value"], 746.0348, rtol=1e-6)


def test_vecm_weak_exogeneity_lr_matches_stata_lrtest(vec1):
    lr = vec1.weak_exog[vec1.weak_exog["Test"].str.endswith("(LR)")]
    # lrtest after vec ..., aconstraints([D_x]L._ce1 = 0)
    np.testing.assert_allclose(lr["Statistic"].values, [.6919, .8487, 11.5623], atol=5e-4)
    assert list(lr["Reject H0 at 5%?"]) == ["No", "No", "Yes"]


def test_vecm_diagnostics_irf_forecast(vec1):
    d = vec1.diagnostics.set_index("Test")["Statistic"]
    # vecnorm: per-equation Jarque-Bera and joint
    close(d["Jarque-Bera: equation D.ln_inv (orthogonalised)"], 20.701, rtol=1e-3)
    close(d["Jarque-Bera: equation D.ln_inc (orthogonalised)"], 20.781, rtol=1e-3)
    close(d["Jarque-Bera: equation D.ln_consump (orthogonalised)"], 2.132, rtol=1e-3)
    close(d["Jarque-Bera (joint normality)"], 43.613, rtol=1e-3)
    irf = vec1.irf.set_index(["horizon", "impulse", "response"])["value"]
    close(irf[(12, "ln_inv", "ln_inv")], .03901, rtol=2e-4)     # irf table oirf
    close(irf[(12, "ln_inc", "ln_consump")], .015733, rtol=2e-4)
    close(irf[(0, "ln_inv", "ln_inv")], .044081, rtol=2e-4)
    fc = vec1.forecast.set_index(["step", "variable"])
    close(fc.loc[(1, "ln_inv"), "mean"], 6.7367126, rtol=1e-6)    # fcast compute
    close(fc.loc[(1, "ln_inv"), "se"], .04408086)
    close(fc.loc[(2, "ln_inv"), "se"], .05854668)
    # vecstable: two imposed unit roots, largest free root 0.880658
    assert vec1.stable
    close(vec1.roots["Modulus"].iloc[2], .880658, rtol=1e-5)
    assert len(vec1.long_run) == 9


def test_vecm_other_ranks_and_trends(lutk):
    o = inf.vecm(lutk, COLS, rank=2, k_ar_diff=1, deterministic="co")
    close(o.beta.loc[("_ce1", "ln_consump"), "Coefficient"], -.9175771)
    close(o.beta.loc[("_ce1", "ln_consump"), "Std. error"], .0545727)
    close(o.beta.loc[("_ce2", "ln_consump"), "Std. error"], .0057844)
    close(o.alpha.loc[("D.ln_consump", "_ce2"), "Std. error"] ** 2, .00639835, rtol=1e-3)
    o = inf.vecm(lutk, COLS, rank=1, k_ar_diff=1, deterministic="ci")   # trend(rconstant)
    close(o.beta.loc[("_ce1", "ln_inc"), "Coefficient"], 26.357433)
    close(o.beta.loc[("_ce1", "const"), "Coefficient"], 6.2694287)
    np.testing.assert_allclose(o.alpha["Coefficient"], [-.0016672, .00795133, .01035231],
                               rtol=2e-4)
    close(o.alpha.loc[("D.ln_inv", "_ce1"), "Std. error"] ** 2, .00003174, rtol=1e-3)


def test_rank_and_lag_selection(lutk):
    t, chosen = inf.coint_rank(lutk, COLS, k_ar_diff=1, det_order=0)
    np.testing.assert_allclose(t["Trace"], [32.6777, 10.8534, 3.4594], atol=2e-3)  # vecrank
    np.testing.assert_allclose(t["Max-eigen"][:2], [21.8242, 7.3940], atol=2e-3)
    assert chosen == {"Trace": 1, "Max-eigenvalue": 1}
    sel, best = inf.vecm_lag_order(lutk, COLS, maxlags=4)
    assert set(best) == {"AIC", "BIC", "HQIC", "FPE"} and len(sel) == 5


def test_vecm_errors(lutk):
    with pytest.raises(ValueError, match="rank must be between 1 and 2"):
        inf.vecm(lutk, COLS, rank=3)
    with pytest.raises(ValueError, match="at least 2 variables"):
        inf.vecm(lutk, ["ln_inv"], rank=1)
    with pytest.raises(ValueError, match="Unknown deterministic"):
        inf.vecm(lutk, COLS, deterministic="xyz")
    with pytest.raises(ValueError, match="too few"):
        inf.vecm(lutk.head(15), COLS, rank=1, k_ar_diff=4)


# --- Engle-Granger and Gregory-Hansen ------------------------------------------------

def test_engle_granger_matches_egranger(lutk):
    o = inf.engle_granger(lutk, "ln_consump", ["ln_inc", "ln_inv"], autolag=None, maxlag=0)
    r = o.tests.iloc[0]
    close(r["Statistic"], -4.115, rtol=2e-4)
    np.testing.assert_allclose([r["1% cv"], r["5% cv"], r["10% cv"]],
                               [-4.456, -3.836, -3.521], atol=1e-3)
    o = inf.engle_granger(lutk, "ln_consump", ["ln_inc"], trend="ct", autolag=None, maxlag=2)
    close(o.tests.iloc[0]["Statistic"], -1.852, rtol=5e-4)


@pytest.mark.parametrize("xs, model, lags, maxlag, expected", [
    (["ln_inc"], "C", "aic", 4,
     [(-7.463811405, 66), (-7.505162478, 66), (-69.282997246, 66)]),
    (["ln_inc", "ln_inv"], "C/S", "tstat", 4,
     [(-7.486719503, 63), (-7.477667777, 64), (-69.202245280, 63)]),
    (["ln_inc"], "C/T", "bic", 6,
     [(-7.358581292, 66), (-7.399349367, 66), (-67.978319898, 66)]),
    (["ln_inc", "ln_inv"], "C", "fixed", 2,
     [(-4.764711942, 65), (-7.582154321, 66), (-70.200294007, 66)]),
])
def test_gregory_hansen_matches_ghansen(lutk, xs, model, lags, maxlag, expected):
    o = inf.gregory_hansen(lutk, "ln_consump", xs, model=model, lags=lags, maxlag=maxlag)
    for (_, row), (stat, brk) in zip(o.tests.iterrows(), expected):
        close(row["Statistic"], stat, rtol=1e-5)
        assert row["Break (last obs. of regime 1)"] == brk
    assert o.tests["5% cv"].iloc[0] == inf._GH_CV[(model, len(xs))][0][2]


def test_gregory_hansen_errors(lutk):
    with pytest.raises(ValueError, match="1 to 4 regressors"):
        inf.gregory_hansen(lutk.assign(a=1.0, b=2.0), "ln_consump",
                           ["ln_inc", "ln_inv", "qtr", "a", "b"])
    with pytest.raises(ValueError, match="model must be"):
        inf.gregory_hansen(lutk, "ln_consump", ["ln_inc"], model="X")


# --- Wild cluster bootstrap, pairs bootstrap, randomization inference ----------------

def test_wild_cluster_bootstrap_matches_boottest():
    a = pd.read_csv(DATA / "inference_auto.csv")
    # regress price mpg weight, vce(cluster rep78); boottest mpg (5 clusters: 32 draws)
    r = inf.wild_cluster_bootstrap(a, "price", ["mpg", "weight"], "rep78", "mpg", ci=False)
    assert r["enumerated"] and r["draws"] == 32 and r["clusters"] == 5
    close(r["t"], -.278877832770567, rtol=1e-8)
    assert r["p_value"] == pytest.approx(.8125)
    r = inf.wild_cluster_bootstrap(a, "price", ["mpg", "weight"], "rep78", "weight", ci=False)
    assert r["p_value"] == pytest.approx(.4375)
    r = inf.wild_cluster_bootstrap(a, "price", ["mpg", "weight"], "rep78", "mpg", h0=-100,
                                   ci=False)
    close(r["t"], 1.067200499025675, rtol=1e-8)
    assert r["p_value"] == pytest.approx(.5)


def test_wild_cluster_bootstrap_fe_and_webb():
    n = pd.read_csv(DATA / "inference_nlswork40.csv")
    # xtreg ln_wage tenure age if idcode<=12, fe vce(cluster idcode); boottest tenure
    r = inf.wild_cluster_bootstrap(n[n.idcode <= 12], "ln_wage", ["tenure", "age"], "idcode",
                                   "tenure", fe="idcode")
    assert r["draws"] == 1024
    assert r["p_value"] == pytest.approx(.05859375)
    close(r["coefficient"], .0381786354, rtol=1e-6)
    # boottest CI [-.000736, .077093]: the p-value is a step function, so the edges agree
    # to within one step
    assert -0.0009 < r["ci_low"] < -0.0004 and 0.0769 < r["ci_high"] < 0.0772
    # regress ... vce(cluster idcode), boottest tenure, weight(webb): p = .1263, CI
    # [-.005891, .04653] with 9,999 random draws
    r = inf.wild_cluster_bootstrap(n, "ln_wage", ["tenure", "age"], "idcode", "tenure",
                                   B=1999, weights="webb", seed=7)
    assert not r["enumerated"] and r["clusters"] == 34
    assert abs(r["p_value"] - .1263) < .03
    assert abs(r["ci_low"] + .005891) < .002 and abs(r["ci_high"] - .04653) < .002
    r2 = inf.wild_cluster_bootstrap(n, "ln_wage", ["tenure", "age"], "idcode", "tenure",
                                    B=1999, weights="webb", seed=7)
    assert r2["p_value"] == r["p_value"]          # reproducible with a seed


def test_wild_bootstrap_errors():
    a = pd.read_csv(DATA / "inference_auto.csv")
    with pytest.raises(ValueError, match="not one of the regressors"):
        inf.wild_cluster_bootstrap(a, "price", ["mpg"], "rep78", "weight")
    with pytest.raises(ValueError, match="clusters"):
        inf.wild_cluster_bootstrap(a, "price", ["mpg"], "foreign", "mpg")
    with pytest.raises(ValueError, match="weights must be"):
        inf.wild_cluster_bootstrap(a, "price", ["mpg"], "rep78", "mpg", weights="x")


@pytest.fixture(scope="module")
def staggered():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        start, a = rng.choice([4, 6, 8, np.inf]), rng.normal()
        for t in range(10):
            if i == 3 and t == 0:
                continue                       # unbalanced
            D, x = float(t >= start), rng.normal()
            rows.append(dict(id=i, t=t, D=D, x=x, y=a + .1 * t + .5 * D + .3 * x + rng.normal()))
    return pd.DataFrame(rows)


def test_randomization_inference(staggered):
    from linearmodels.panel import PanelOLS

    p = staggered.set_index(["id", "t"])
    twfe = PanelOLS(p["y"], p[["D", "x"]], entity_effects=True, time_effects=True).fit()
    r = inf.randomization_inference(staggered, "id", "t", "y", "D", ["x"], B=199, seed=1)
    close(r["coefficient"], twfe.params["D"], rtol=1e-9)
    assert r["p_value"] < .05 and r["scheme"].startswith("adoption")
    assert r["B"] == 199 and r["treated_units"] == 30
    # brute force: the first permuted assignment re-estimated with PanelOLS
    d = staggered.sort_values(["id", "t"]).reset_index(drop=True)
    ei, tc = pd.factorize(d["id"])[0], pd.factorize(d["t"], sort=True)[0]
    first = np.full(40, np.inf)
    on = d["D"].values > 0
    np.minimum.at(first, ei[on], tc[on].astype(float))
    d["Dp"] = (tc >= np.random.default_rng(1).permutation(first)[ei]).astype(float)
    q = d.set_index(["id", "t"])
    b = PanelOLS(q["y"], q[["Dp", "x"]], entity_effects=True, time_effects=True).fit()
    close(r["draws"][0], b.params["Dp"], rtol=1e-8)
    null = staggered.assign(y=staggered.y - .5 * staggered.D)
    assert inf.randomization_inference(null, "id", "t", "y", "D", ["x"], B=199)["p_value"] > .1
    with pytest.raises(ValueError, match="0/1 indicator"):
        inf.randomization_inference(staggered.assign(D=staggered.D * 2), "id", "t", "y", "D")


def test_pairs_bootstrap_table(staggered):
    t = inf.bootstrap_table(staggered, "y", ["D", "x"], cluster="id", B=199, seed=3)
    assert list(t.index) == ["const", "D", "x"]
    assert t.attrs["replications"] == 199 and t.attrs["resampled"] == "clusters"
    # bootstrap s.e. close to the analytic clustered s.e.
    ratio = t["Bootstrap s.e."] / t["Analytic s.e. (clustered)"]
    assert ((ratio > .7) & (ratio < 1.4)).all()
    assert (t["Percentile CI low (95%)"] < t["Coefficient"]).all()
    t2 = inf.bootstrap_table(staggered, "y", ["D", "x"], cluster="id", B=199, seed=3)
    pd.testing.assert_frame_equal(t, t2)
    with pytest.raises(ValueError, match="Only 4 clusters"):
        inf.bootstrap_table(staggered[staggered.id < 4], "y", ["x"], cluster="id")


# --- Weak instruments, Fuller LIML, panel IV -----------------------------------------

Z = ["faminc", "reg2", "reg3", "reg4"]


@pytest.mark.parametrize("endog, exog, cov, groups, expected", [
    # ivreg2 rent pcturban (hsngval = faminc reg2 reg3 reg4) [, robust | cluster(division)]
    (["hsngval"], ["pcturban"], "unadjusted", None, [13.29777620697, 27.36418364730]),
    (["hsngval"], ["pcturban"], "robust", None, [13.29777620697, 11.41778025743, 14.41959624411]),
    (["hsngval"], ["pcturban"], "clustered", "division",
     [13.29777620697, 93.05390165287, 4.988354521001]),
    # ivreg2 rent (hsngval pcturban = faminc reg2 reg3 reg4) [, robust]
    (["hsngval", "pcturban"], [], "robust", None, [.9304002778838, 1.118117089819, 4.978453416638]),
    (["hsngval", "pcturban"], [], "unadjusted", None, [.9304002778838, 3.819251652892]),
])
def test_weak_iv_tests_match_ivreg2(hsng, endog, exog, cov, groups, expected):
    t = inf.weak_iv_tests(hsng, "rent", endog, Z, exog, cov, groups)
    np.testing.assert_allclose(t["Statistic"].values, expected, rtol=1e-7)


def test_stock_yogo_table():
    sy = inf.stock_yogo(1, 4).set_index("Critical value for")["Critical value"]
    assert list(sy.values) == [16.85, 10.27, 6.71, 5.34, 24.58, 13.96, 10.26, 8.31]
    assert inf.stock_yogo(2, 4)["Critical value"].tolist()[:2] == [11.04, 7.56]
    assert inf.stock_yogo(1, 4, "liml")["Critical value"].tolist() == [5.44, 3.87, 3.30, 2.98]
    assert inf.stock_yogo(4, 4).empty


def test_fuller_liml_matches_ivreg2(hsng):
    o = inf.fuller_liml(hsng, "rent", ["hsngval"], Z, ["pcturban"], alpha=1, cov="unadjusted")
    t = o.table
    close(t.loc["hsngval", "Coefficient"], .0026216)
    close(t.loc["hsngval", "Std. error"], .0004066, rtol=2e-4)
    close(t.loc["pcturban", "Coefficient"], -.1537452)
    close(t.loc["const", "Std. error"], 16.97557)
    o = inf.fuller_liml(hsng, "rent", ["hsngval"], Z, ["pcturban"], alpha=4, cov="robust")
    close(o.table.loc["hsngval", "Coefficient"], .0024927, rtol=2e-4)
    close(o.table.loc["pcturban", "Std. error"], .4747783)
    assert o.estimator == "fuller" and o.stats.loc["Fuller alpha", "Value"] == 4


@pytest.mark.parametrize("cov, time_effects, expected", [
    # xtivreg ln_wage age age2 not_smsa (tenure = union south), fe [vce(cluster idcode)]
    ("unadjusted", False, {"tenure": (.2507199, .1564072), "age": (-.1508234, .1065603),
                           "const": (4.279778, 1.7987)}),
    ("clustered", False, {"tenure": (.2507199, .1687074), "age": (-.1508234, .1279388),
                          "const": (4.279778, 2.104506)}),
    # ... i.year (tenure = union south), fe
    ("unadjusted", True, {"tenure": (.2204692, .1298147), "age": (-.0746247, .1454483),
                          "const": (2.504493, 2.459271)}),
])
def test_panel_iv_matches_xtivreg(cov, time_effects, expected):
    n = pd.read_csv(DATA / "inference_nlswork_iv.csv")
    o = inf.panel_iv(n, "idcode", "year", "ln_wage", ["tenure"], ["union", "south"],
                     ["age", "age2", "not_smsa"], cov=cov, time_effects=time_effects)
    for v, (b, se) in expected.items():
        close(o.table.loc[v, "Coefficient"], b, rtol=2e-6)
        close(o.table.loc[v, "Std. error"], se, rtol=2e-6)
    assert o.nobs == 1527 and o.stats.loc["Entities", "Value"] == 320
    assert not any(str(i).startswith("_t_") for i in o.table.index)
    if not time_effects and cov == "unadjusted":
        close(o.stats.loc["sigma_e", "Value"], .66442892, rtol=1e-6)
    assert o.tests["Test"].str.contains("Kleibergen-Paap|Cragg-Donald").any()


def test_iv_errors(hsng):
    with pytest.raises(ValueError, match="order condition"):
        inf.weak_iv_tests(hsng, "rent", ["hsngval", "pcturban"], ["faminc"])
    with pytest.raises(ValueError, match="not HAC"):
        inf.weak_iv_tests(hsng, "rent", ["hsngval"], Z, cov="kernel")
    with pytest.raises(ValueError, match="positive"):
        inf.fuller_liml(hsng, "rent", ["hsngval"], Z, alpha=0)
    n = pd.read_csv(DATA / "inference_nlswork_iv.csv").assign(const_by_id=lambda x: x.idcode)
    with pytest.raises(ValueError, match="does not vary within"):
        inf.panel_iv(n, "idcode", "year", "ln_wage", ["tenure"], ["const_by_id", "south"])
