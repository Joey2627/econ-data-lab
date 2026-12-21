"""Stata and R replication code."""

import numpy as np
import pandas as pd

from econlab import advanced as adv
from econlab import models
from econlab import statar as sr


def _panel():
    rng = np.random.default_rng(2)
    rows = []
    for i in range(12):
        for t in range(2000, 2016):
            x = rng.normal()
            rows.append({"country": f"C{i:02d}", "year": t, "NY.GDP.MKTP.KD.ZG": x,
                         "2nd var": rng.normal(), "y": 1 + 2 * x + rng.normal()})
    return pd.DataFrame(rows)


def test_safe_names():
    m = sr.safe_names(["NY.GDP.MKTP.KD.ZG", "2nd var", "id", "Y", "y", "a" * 40])
    assert m["NY.GDP.MKTP.KD.ZG"] == "ny_gdp_mktp_kd_zg"
    assert m["2nd var"] == "v2nd_var"
    assert m["id"] != "id"                       # reserved in the scripts
    assert m["Y"] != m["y"] and len(set(m.values())) == len(m)
    assert all(len(v) <= 30 and v[0].isalpha() for v in m.values())


def test_event_dummies():
    d = pd.DataFrame({"year": range(2000, 2010), "first_treat": 2005, "treated": 1})
    d, names = sr.event_dummies(d, "year", 3)
    assert "ev_m1" not in names and names[0] == "ev_m3" and names[-1] == "ev_p3"
    assert d.loc[d.year == 2005, "ev_0"].item() == 1
    assert d.loc[d.year == 2000, "ev_m3"].item() == 1   # binned at the window edge


def test_build_files():
    p = _panel()
    o = models.ols(p, "y", ["NY.GDP.MKTP.KD.ZG", "2nd var"], "HC1", None, groups="country")
    did = adv.did(p, "country", "year", "y", [], ["C00", "C01", "C02"], 2008, None, "twfe", 3)
    ols_spec = {"y": "y", "xs": ["NY.GDP.MKTP.KD.ZG", "2nd var"], "cov": "HC1", "hac": 0,
                "constant": True, "entity": "country", "time": "year",
                "ref": sr.reference("ols", o), "nobs": o.nobs}
    did_spec = {"y": "y", "controls": [], "method": "twfe", "window": 3,
                "entity": "country", "time": "year", "ref": sr.reference("did", did)}
    run = {"ols": {"title": "OLS", "spec": ols_spec, "data": p},
           "did": {"title": "DiD", "spec": did_spec, "data": did.data},
           "iv": {"title": "old IV", "spec": None, "data": None}}
    files, skipped = sr.build(run, {"NY.GDP.MKTP.KD.ZG": "GDP growth (annual %)"})
    assert skipped == ["old IV"]
    assert {"analysis.do", "analysis.R", "data/models/ols.csv", "data/models/did.csv"} <= set(files)
    d = pd.read_csv(pd.io.common.StringIO(files["data/models/ols.csv"]))
    assert "ny_gdp_mktp_kd_zg" in d.columns and len(d) == o.nobs
    dd = pd.read_csv(pd.io.common.StringIO(files["data/models/did.csv"]))
    assert {"D", "treated", "post"} <= set(dd.columns) and "ev_0" in dd.columns
    do, r = files["analysis.do"], files["analysis.R"]
    assert "regress y_2 ny_gdp_mktp_kd_zg v2nd_var, vce(robust)" in do
    assert 'label variable ny_gdp_mktp_kd_zg "GDP growth (annual %)"' in do
    assert "xtreg y_2 D i.year, fe vce(cluster id)" in do and "test ev_m" in do
    assert "lm(y_2 ~ ny_gdp_mktp_kd_zg + v2nd_var" in r
    assert "feols(y_2 ~ D | country + year" in r and 'wald(m_event, keep = "^ev_m")' in r
    assert "EconLab (Python) estimates" in do and "EconLab (Python) estimates" in r
    assert f"{o.table.loc['NY.GDP.MKTP.KD.ZG', 'Coefficient']: .6g}".strip() in do


def test_reference_skips_var():
    assert sr.reference("var", object()) == {}
    assert sr.reference("ols", None) == {}


def test_new_models_stata_and_r():
    """Every advanced estimator gets a Stata and an R block with its main command."""
    p = _panel()
    p["policy"] = ((p["country"] < "C04") & (p["year"] >= 2008)).astype(int)
    p["x2"] = p["y"].cumsum()
    base = {"entity": "country", "time": "year", "ref": {}}
    specs = {
        "dpanel": {"y": "y", "xs": ["NY.GDP.MKTP.KD.ZG"], "lags": 1, "method": "system",
                   "steps": "two", "gmm_lags": [2, 4], "collapse": True, "endogenous": [],
                   "predetermined": [], "x_max_lag": 4, "time_effects": True},
        "pardl": {"y": "y", "xs": ["NY.GDP.MKTP.KD.ZG"], "p": 1, "q": 1, "estimator": "pmg",
                  "cov": "clustered"},
        "staggered": {"y": "y", "method": "cs", "control": "never", "covariates": [],
                      "tcol": "policy", "treat_kind": "treat_col"},
        "rdd": {"y": "y", "run": "NY.GDP.MKTP.KD.ZG", "cutoff": 0.0, "p": 1, "kernel": "triangular",
                "bwselect": "mserd", "covariates": None, "cluster": None, "fuzzy": None,
                "balance": None},
        "synth": {"y": "y", "treated": "C00", "start": 2008, "donors": None, "predictors": None,
                  "outcome_lags": None, "in_time_start": None},
        "vecm": {"cols": ["y", "x2"], "rank": 1, "k_ar_diff": 1, "deterministic": "co",
                 "steps": 10, "gh_model": "C"},
    }
    run = {k: {"title": k, "spec": {**base, **s}, "data": p if k != "vecm" else p[p.country == "C00"]}
           for k, s in specs.items()}
    files, skipped = sr.build(run, {})
    assert not skipped
    do, r = files["analysis.do"], files["analysis.R"]
    for cmd in ("xtabond2", "xtpmg", "csdid", "rdrobust", "synth ", "vec "):
        assert cmd in do, cmd
    for cmd in ("pgmm(", "att_gt(", "rdrobust(", "dataprep(", "ca.jo("):
        assert cmd in r, cmd
