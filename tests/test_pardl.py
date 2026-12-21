"""Panel ARDL (PMG / MG / DFE) against Stata 18 + xtpmg 2.1.1.

Data: the Pesaran, Shin & Smith (1999) OECD consumption panel shipped with
xtpmg (jasa2.dta), years 1961-1993 (1960 has a junk inflation value).
Stata reference runs, e.g.:
    xtpmg d.c d.pi d.y, lr(l.c pi y) ec(ec) full pmg
    xtpmg d.c d.pi d.y, lr(l.c pi y) ec(ec) replace mg
    xtpmg d.c d.pi d.y, lr(l.c pi y) ec(ec) replace dfe cluster(id)
    hausman mg pmg, sigmamore
    hausman mg DFE, sigmamore
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from econlab import pardl

DATA = Path(__file__).parent / "data" / "pss_oecd_consumption.csv"
XS = ["pi", "y"]


@pytest.fixture(scope="module")
def jasa():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def fits111(jasa):
    return pardl.compare(jasa, "id", "year", "c", XS, p=1, q=1, xtpmg_sample=True)


def close(a, b, tol):
    assert np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0), (a, b)


# --- Stata matches ----------------------------------------------------------------------

def test_pmg_matches_xtpmg(fits111):
    o = fits111[0]["pmg"]
    # Stata's ml stops at its default tolerance, so theta agrees to ~5e-6.
    close(o.long_run["Coefficient"], [-.463680315947, .906905076197], 2e-5)
    close(o.long_run["Std. error"], [.056626, .0086058], 2e-6)
    close(o.short_run["Coefficient"], [-.200447741763, -.0184875129282, .326981443737,
                                       .149379053517], 2e-5)
    close(o.short_run["Std. error"], [.0320778, .0277855, .057244, .0208507], 2e-6)
    assert list(o.short_run.index) == ["ECT", "D.pi", "D.y", "const"]
    assert o.stats.loc["Log likelihood", "Value"] == pytest.approx(2327.04058241, abs=1e-3)
    assert o.sigma == pytest.approx(.000220052933784, rel=1e-4)
    # per-unit ECT and its s.e. from the full information matrix (xtpmg, full)
    close(o.units.loc[[111, 122, 124], "ECT"], [-.0382535, -.3387683, -.1756164], 2e-5)
    close(o.units.loc[[111, 122, 124], "Std. error"], [.0242308, .0867151, .0479524], 2e-6)
    assert o.nobs == 767 and o.stats.loc["Units", "Value"] == 24
    assert o.stats.loc["Periods per unit (min)", "Value"] == 31


def test_mg_matches_xtpmg(fits111):
    o = fits111[0]["mg"]
    close(o.long_run["Coefficient"], [-.352909534684, .918134405773], 1e-8)
    close(o.long_run["Std. error"], [.1168025, .0272673], 1e-7)
    close(o.short_run["Coefficient"], [-.306347262733, -.0253642418648, .233758752236,
                                       .208218466952], 1e-8)
    close(o.short_run["Std. error"], [.0301599, .0294774, .0489502, .1089385], 1e-7)
    close(o.units.loc[111, ["ECT", "LR pi", "LR y"]], [-.17445061, -1.0676449, 1.1864762], 1e-7)
    close(o.units.loc[111, ["Std. error", "LR pi s.e.", "LR y s.e."]],
          [.069962101, .39793384, .047254502], 1e-7)
    assert o.sigma == pytest.approx(.000185809502276, rel=1e-8)
    assert o.stats.loc["Log likelihood (sum over units)", "Value"] == pytest.approx(2390.15232808, abs=1e-6)
    cd = o.tests.set_index("Test").filter(like="Pesaran CD", axis=0)["Statistic"].iloc[0]
    assert cd == pytest.approx(6.1878867, abs=1e-6)


def test_dfe_matches_xtpmg(fits111, jasa):
    o = fits111[0]["dfe"]                       # clustered by unit
    close(o.long_run["Coefficient"], [-.266342951503, .912057355338], 1e-8)
    close(o.long_run["Std. error"], [.100945, .0460881], 1e-6)
    close(o.short_run["Coefficient"], [-.179414626113, -.0280826168419, .381194406746,
                                       .125763446132], 1e-8)
    close(o.short_run["Std. error"], [.0427966, .0320664, .0697967, .0793188], 1e-6)
    assert o.sigma == pytest.approx(.0410536871708, rel=1e-8)
    u = pardl.panel_ardl(jasa, "id", "year", "c", XS, estimator="dfe", cov="unadjusted")
    close(u.long_run["Std. error"], [.0682301, .0157853], 1e-6)
    close(u.short_run["Std. error"], [.0154211, .0180963, .025084, .0324454], 1e-6)


def test_hausman_matches_stata(fits111):
    t = fits111[1].set_index("Test")
    h1 = t.loc["Hausman: MG vs PMG (long run)"]
    assert h1["Statistic"] == pytest.approx(.953840166903, abs=2e-4)
    assert h1["df"] == "2" and h1["p-value"] == pytest.approx(.62069213, abs=1e-4)
    assert h1["Reject H0 at 5%?"] == "No"
    assert "homogeneous" in h1["Null hypothesis"]
    h2 = t.loc["Hausman: MG vs DFE (long run)"]
    assert h2["Statistic"] == pytest.approx(.0000117849079566, rel=1e-4)
    assert "almost no power" in h2["Note"]
    plain = pardl.hausman_ardl(fits111[0]["mg"], fits111[0]["dfe"], scale="none")
    assert plain["statistic"] > 0.1 and plain["scale factor"] == 1.0


def test_ardl222_matches_xtpmg(jasa):
    o = pardl.panel_ardl(jasa, "id", "year", "c", XS, p=2, q=2, estimator="pmg",
                         xtpmg_sample=True)
    close(o.long_run["Coefficient"], [-.396071310492, .926553282856], 2e-5)
    close(o.long_run["Std. error"], [.0613987, .0083254], 2e-6)
    assert list(o.short_run.index) == ["ECT", "LD.c", "D.pi", "LD.pi", "D.y", "LD.y", "const"]
    close(o.short_run.loc[["ECT", "LD.c", "const"], "Coefficient"],
          [-.197260295998, .0482176342373, .103207932066], 2e-5)
    assert o.stats.loc["Log likelihood", "Value"] == pytest.approx(2311.03303022, abs=1e-3)
    assert o.nobs == 743


def test_default_pmg_is_the_full_sample_ml(jasa, fits111):
    o = pardl.panel_ardl(jasa, "id", "year", "c", XS, estimator="pmg")
    # The true ML on the full sample (PSS 1999 report 0.904 and -0.466).
    close(o.long_run["Coefficient"], [-.4658439, .9044336], 1e-5)
    ll = o.stats.loc["Log likelihood", "Value"]
    assert ll > fits111[0]["pmg"].stats.loc["Log likelihood", "Value"]
    assert o.stats.loc["Converged", "Value"] == "Yes"


# --- panels, dropping, errors ------------------------------------------------------------

def test_short_unit_dropped_and_recorded(jasa):
    extra = pd.DataFrame({"id": 999, "year": [1990, 1991, 1992, 1993],
                          "c": [1.0, 1.1, 1.2, 1.25], "pi": [.01, .02, .03, .02],
                          "y": [2.0, 2.1, 2.2, 2.3]})
    d = pd.concat([jasa, extra], ignore_index=True)
    o = pardl.panel_ardl(d, "id", "year", "c", XS, estimator="mg")
    assert 999 not in o.units.index and len(o.units) == 24
    assert list(o.dropped["Unit"]) == [999]
    assert "usable periods" in o.dropped["Reason"].iloc[0]
    assert o.notes and "999" in o.notes[0]
    assert o.stats.loc["Units dropped", "Value"] == 1


def test_gaps_are_not_bridged(jasa):
    d = jasa[~((jasa["id"] == 111) & (jasa["year"] == 1975))]
    o = pardl.panel_ardl(d, "id", "year", "c", XS, estimator="mg")
    # losing 1975 also loses 1976 (its lag is missing), not just one row
    assert o.units.loc[111, "Obs"] == 30
    assert o.nobs == 765


def test_unbalanced_and_string_time(jasa):
    d = jasa[~((jasa["id"] == 112) & (jasa["year"] < 1966))].copy()
    d["period"] = d["year"].astype(str)          # non-numeric labels: taken in order
    a = pardl.panel_ardl(d, "id", "year", "c", XS, estimator="dfe")
    b = pardl.panel_ardl(d, "id", "period", "c", XS, estimator="dfe")
    close(a.long_run["Coefficient"], b.long_run["Coefficient"], 1e-12)
    assert a.units.loc[112, "Obs"] == 27


def test_errors(jasa):
    two = jasa[jasa["id"].isin([111, 112])]
    with pytest.raises(ValueError, match="at least 2 units"):
        pardl.panel_ardl(jasa[jasa["id"] == 111], "id", "year", "c", XS)
    with pytest.raises(ValueError, match="at least 2 units"):
        pardl.panel_ardl(two[two["year"] > 1985], "id", "year", "c", XS)
    with pytest.raises(ValueError, match="estimator"):
        pardl.panel_ardl(jasa, "id", "year", "c", XS, estimator="gmm")
    with pytest.raises(ValueError, match="at least 1"):
        pardl.panel_ardl(jasa, "id", "year", "c", XS, p=0)
    with pytest.raises(ValueError, match="Not in the data"):
        pardl.panel_ardl(jasa, "id", "year", "c", ["nope"])
    with pytest.raises(ValueError, match="long-run explanatory"):
        pardl.panel_ardl(jasa, "id", "year", "c", [])
    with pytest.raises(ValueError, match="more than once"):
        pardl.panel_ardl(pd.concat([jasa, jasa.head(2)]), "id", "year", "c", XS)
    with pytest.raises(ValueError, match="cov"):
        pardl.panel_ardl(jasa, "id", "year", "c", XS, estimator="dfe", cov="hac")


def test_half_life():
    assert pardl.half_life(-0.5) == pytest.approx(1.0)
    assert pardl.half_life(-0.2) == pytest.approx(np.log(.5) / np.log(.8))
    assert np.isnan(pardl.half_life(0.1)) and np.isnan(pardl.half_life(-1.5))


def test_output_shapes(fits111):
    fits, tests = fits111
    for k, o in fits.items():
        assert o.estimator == k
        assert {"Coefficient", "Std. error", "z", "p-value"} <= set(o.long_run.columns)
        assert "ECT" in o.short_run.index
        assert list(o.tests.columns) == ["Test", "Statistic", "p-value", "df",
                                         "Null hypothesis", "Reject H0 at 5%?"]
        assert list(o.stats.columns) == ["Value"]
    assert {"Half-life", "ECT", "Obs"} <= set(fits["pmg"].units.columns)
    assert list(tests.columns)[:6] == ["Test", "Statistic", "p-value", "df",
                                       "Null hypothesis", "Reject H0 at 5%?"]
