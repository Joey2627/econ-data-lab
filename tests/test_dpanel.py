"""Dynamic panel GMM against Stata 18 + xtabond2 3.7.2 on the Arellano-Bond data.

Reference numbers come from ``webuse abdata`` (saved as tests/data/abdata.csv) with
``xtset id year``. Time dummies: our year_1978 ... year_1984 equal xtabond2's
``yr1978-yr1984`` regressors with ``iv(yr*)`` (difference) / ``iv(yr*, eq(level))`` (system).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from econlab.dpanel import dynamic_gmm

DATA = Path(__file__).parent / "data" / "abdata.csv"
TOL = 1e-6


@pytest.fixture(scope="module")
def ab():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def ab_gaps(ab):
    """abdata with holes in the time series and a few missing regressor values."""
    d = ab.copy()
    drop = (((d.id == 1) & (d.year == 1980)) | ((d.id == 7) & (d.year == 1979))
            | ((d.id == 20) & (d.year == 1982)) | ((d.id == 33) & (d.year == 1978))
            | ((d.id % 17 == 0) & (d.year == 1981)))
    d = d[~drop].copy()
    d.loc[(d.id == 50) & (d.year == 1983), "w"] = np.nan
    d.loc[(d.id == 60) & (d.year == 1977), "k"] = np.nan
    return d


def _check(out, coefs, tests=None):
    for name, (b, se) in coefs.items():
        assert out.table.loc[name, "Coefficient"] == pytest.approx(b, abs=TOL), name
        assert out.table.loc[name, "Std. error"] == pytest.approx(se, abs=TOL), name
    t = out.tests.set_index("Test")["Statistic"]
    for name, v in (tests or {}).items():
        assert t[name] == pytest.approx(v, rel=1e-6, abs=1e-5), name


AR1 = "Arellano-Bond AR(1) in first differences"
AR2 = "Arellano-Bond AR(2) in first differences"
SARGAN = "Sargan test of overidentifying restrictions"
HANSEN = "Hansen J test of overidentifying restrictions"


def test_difference_gmm_two_step_matches_xtabond2(ab):
    # xtabond2 n L.n w k yr1978-yr1984, gmm(L.n) iv(w k yr*) noleveleq robust twostep
    out = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], method="difference", steps="two",
                      collapse=False)
    assert (out.nobs, out.n_groups, out.n_instruments) == (751, 140, 37)
    _check(out, {"L1.n": (0.261702267519, 0.138420909920),
                 "w": (-0.368114402777, 0.137785080147),
                 "k": (0.284009799171, 0.060674881709),
                 "year_1984": (-0.140042611543, 0.036240452519)},
           {AR1: -0.9088098375, AR2: -0.2754409448, SARGAN: 88.0240484785,
            HANSEN: 40.0904893531})
    assert "const" not in out.table.index
    df = out.tests.set_index("Test")["df"]
    assert df[HANSEN] == "27"


def test_difference_gmm_one_step_robust_and_classical(ab):
    # ... noleveleq robust   /   ... noleveleq
    rob = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], method="difference", steps="one",
                      collapse=False)
    _check(rob, {"L1.n": (0.326669965094, 0.133534133046),
                 "w": (-0.476342061556, 0.167835751409),
                 "k": (0.327129137470, 0.053732798201)},
           {AR1: -2.2589681478, AR2: -0.4803396480})
    cls = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], method="difference", steps="one",
                      collapse=False, robust=False)
    _check(cls, {"L1.n": (0.326669965094, 0.076243499609),
                 "w": (-0.476342061556, 0.052664320986)},
           {AR1: -2.7391095998, AR2: -0.5629656121})


def test_system_gmm_two_step_matches_xtabond2(ab):
    # xtabond2 n L.n w k yr1978-yr1984, gmm(L.n) iv(w k) iv(yr*, eq(level)) robust twostep
    out = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], method="system", steps="two",
                      collapse=False)
    assert (out.nobs, out.n_groups, out.n_instruments) == (891, 140, 45)
    _check(out, {"L1.n": (0.773358493062, 0.056863815648),
                 "w": (-0.175261754086, 0.081059904222),
                 "k": (0.186781545226, 0.043343428423),
                 "year_1981": (-0.130258891166, 0.020411426112),
                 "const": (0.901916402508, 0.304056210882)},
           {AR1: -2.4178547891, AR2: -0.6000838044, SARGAN: 109.4062751496,
            HANSEN: 50.8492524974,
            "Difference-in-Hansen: GMM instruments for levels": 8.95914410,
            "  Hansen excluding GMM instruments for levels": 41.89010840,
            "Difference-in-Hansen: IV: w, k": 0.02189166})
    assert out.table.index[-1] == "const"
    # 45 instruments < 140 groups: no instrument-proliferation warning
    assert not any("more instruments than groups" in w for w in out.warnings)


def test_system_gmm_collapsed_and_one_step(ab):
    # gmm(L.n, collapse) ... robust twostep
    col = dynamic_gmm(ab, "id", "year", "n", ["w", "k"])          # defaults
    assert col.n_instruments == 18
    _check(col, {"L1.n": (0.642744928742, 0.143203188334),
                 "const": (1.208661696604, 0.448454167791)},
           {AR2: -0.3428457975, SARGAN: 11.8151460983, HANSEN: 10.3140009188})
    # one-step, classical SEs
    one = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], steps="one", collapse=False,
                      robust=False)
    _check(one, {"L1.n": (0.769434368505, 0.027787939129),
                 "k": (0.191445963093, 0.022098098256)},
           {AR1: -11.0423949940, AR2: -0.5925074220})


def test_endogenous_predetermined_and_two_lags(ab):
    # gmm(L.n, collapse) gmm(w, lag(2 4) collapse) gmm(k, lag(1 4) collapse)
    # iv(yr*, eq(level)) robust twostep
    out = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], endogenous=["w"],
                      predetermined=["k"], x_max_lag=4)
    assert out.n_instruments == 25
    _check(out, {"L1.n": (0.792670092253, 0.122795674985),
                 "w": (-0.260068404574, 0.229510418747),
                 "k": (0.251045972498, 0.080413251452)},
           {AR1: -2.3964809142, HANSEN: 27.8208434263,
            "Difference-in-Hansen: GMM instruments for levels": 2.66616676})
    # xtabond2 n L.n L2.n w k yr1978-yr1984, gmm(L.n, lag(1 3) collapse) iv(w k)
    #   iv(yr*, eq(level)) robust twostep
    two = dynamic_gmm(ab, "id", "year", "n", ["w", "k"], lags=2, gmm_lags=(2, 4))
    assert (two.nobs, two.n_instruments) == (751, 13)
    _check(two, {"L1.n": (1.071797928251, 0.231207787804),
                 "L2.n": (-0.136782623899, 0.136246748771)},
           {AR1: -3.5245537074, HANSEN: 3.5917001558})


def test_gaps_and_missing_values_match_xtabond2(ab_gaps):
    # Stata: gmm(n, lag(2 .)) (which with gaps differs from gmm(L.n): Stata's L. operator
    # needs the intermediate row to exist; we use every available lag, like lag(2 .))
    dif = dynamic_gmm(ab_gaps, "id", "year", "n", ["w", "k"], method="difference",
                      collapse=False)
    assert (dif.nobs, dif.n_instruments) == (718, 37)
    _check(dif, {"L1.n": (0.244879542213, 0.213073988616),
                 "w": (-0.369804265239, 0.128073093418)},
           {AR1: -0.7435661349, AR2: 0.3635795651, SARGAN: 63.6135474660,
            HANSEN: 39.1224653216})
    sys_ = dynamic_gmm(ab_gaps, "id", "year", "n", ["w", "k"])
    assert (sys_.nobs, sys_.n_instruments) == (866, 18)
    _check(sys_, {"L1.n": (0.666519353449, 0.107134070418),
                  "const": (1.137413087199, 0.358223813789)},
           {AR1: -2.2895939044, HANSEN: 7.1689978521,
            "  Hansen excluding GMM instruments for levels": 6.95110589})
    st = sys_.stats["Value"]
    assert st["Obs per group (min)"] == 4 and st["Obs per group (max)"] == 8
    assert len(sys_.data) == 866 and list(sys_.data.columns) == ["id", "year", "n", "w", "k"]


def test_output_shape_and_proliferation_warning(ab):
    small = ab[ab.id <= 20]
    out = dynamic_gmm(small, "id", "year", "n", ["w", "k"], collapse=False)
    assert out.n_instruments > out.n_groups
    assert any("more instruments than groups" in w for w in out.warnings)
    assert list(out.tests.columns) == ["Test", "Statistic", "p-value", "df", "Null hypothesis",
                                       "Reject H0 at 5%?"]
    assert {"Observations", "Groups", "Instruments", "Method", "Steps"} <= set(out.stats.index)
    assert list(out.table.columns[:4]) == ["Coefficient", "Std. error", "z", "p-value"]
    assert out.vcov.shape == (len(out.table), len(out.table))


def test_recovers_persistence_in_simulated_panel():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(150):
        mu = rng.normal()
        yv, x_prev = mu / 0.5, 0.0
        for t in range(1990, 2010):
            x = 0.5 * x_prev + rng.normal()
            yv = 0.5 * yv + 1.0 * x + mu + rng.normal()
            x_prev = x
            if t >= 1995:
                rows.append(dict(c=f"C{i}", t=t, y=yv, x=x))
    out = dynamic_gmm(pd.DataFrame(rows), "c", "t", "y", ["x"], time_effects=False)
    assert out.table.loc["L1.y", "Coefficient"] == pytest.approx(0.5, abs=0.06)
    assert out.table.loc["x", "Coefficient"] == pytest.approx(1.0, abs=0.06)


@pytest.mark.parametrize("kwargs, msg", [
    (dict(method="levels"), "Unknown method"),
    (dict(steps="three"), "Unknown steps"),
    (dict(xs=["n", "w"]), "dependent variable"),
    (dict(xs=["w", "nope"]), "not in the data"),
    (dict(endogenous=["z"]), "not one of the regressors"),
    (dict(gmm_lags=(1, None)), "2 or deeper"),
    (dict(lags=0), "at least one lag"),
    (dict(method="difference", collapse=True, gmm_lags=(2, 2), iv_vars=[],
          time_effects=False), "Not identified"),
])
def test_user_errors(ab, kwargs, msg):
    kw = dict(xs=["w", "k"])
    kw.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        dynamic_gmm(ab, "id", "year", "n", **kw)


def test_data_errors(ab):
    short = ab[ab.year.isin([1980, 1981])]
    with pytest.raises(ValueError, match="Too few periods"):
        dynamic_gmm(short, "id", "year", "n", ["w"])
    dup = pd.concat([ab, ab.head(3)])
    with pytest.raises(ValueError, match="more than once"):
        dynamic_gmm(dup, "id", "year", "n", ["w"])
    frac = ab.assign(year=ab.year + 0.5)
    with pytest.raises(ValueError, match="whole numbers"):
        dynamic_gmm(frac, "id", "year", "n", ["w"])
    holes = ab[ab.year % 2 == 0]          # no two consecutive years anywhere
    with pytest.raises(ValueError, match="No usable observations"):
        dynamic_gmm(holes, "id", "year", "n", ["w"])
