"""Publication tables and figures; generated scripts reproduce results."""

import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from econlab import advanced as adv
from econlab import cleaning
from econlab import codegen as cg
from econlab import figures as fg
from econlab import models
from econlab import publish as pb
from econlab.data import Dataset

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def pnl():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(20):
        a = rng.normal()
        for t in range(2000, 2020):
            x = rng.normal() + 0.8 * a
            rows.append(dict(country=f"C{i:02d}", year=t, x=x, w=rng.normal(),
                             y=1 + 2 * x + a + rng.normal()))
    d = pd.DataFrame(rows)
    d.loc[d.sample(15, random_state=0).index, "w"] = np.nan
    return d


def test_columns_and_table(pnl):
    labels = {"x": "Exports (% of GDP)", "y": "Growth"}
    o = models.ols(pnl, "y", ["x", "w"])
    p = models.panel(pnl, "country", "year", "y", ["x", "w"], "twfe")
    cols = [pb.column_from("ols", o, labels, depvar="y", se_note="Robust (HC1)"),
            pb.column_from("panel", p, labels, depvar="y", model="twfe", entity="country",
                           time="year", se_note="Clustered by country")]
    t = pb.regression_table(cols, labels, title="Results")
    f = pb.to_frame(t)
    assert f.index[0] == "Exports (% of GDP)"
    assert f.iloc[0, 0].endswith("***") and f.iloc[1, 0].startswith("(")
    assert list(f.loc["Country fixed effects"]) == ["No", "Yes"]
    assert f.loc["Countries"].iloc[1] == "20"
    assert f.loc["Observations"].iloc[0] == f"{o.nobs:,}"
    assert "Standard errors: (1) Robust (HC1); (2) Clustered by country" in t.notes
    assert pb.to_frame(pb.regression_table(cols, labels, drop=("const",))).index[-1] != "Constant"
    tci = pb.to_frame(pb.regression_table(cols, labels, second="ci"))
    assert tci.iloc[1, 0].startswith("[")


def test_exports(pnl):
    o = models.ols(pnl, "y", ["x"])
    t = pb.regression_table([pb.column_from("ols", o, {"x": "Trade (% of GDP) & more"}, depvar="y")],
                            {"x": "Trade (% of GDP) & more"}, title="T")
    tex = pb.to_latex(t)
    assert r"\toprule" in tex and r"\bottomrule" in tex and r"Trade (\% of GDP) \& more" in tex
    assert "$^{***}$" in tex
    assert "<table" in pb.to_html(t) and "Trade (% of GDP) &amp; more" in pb.to_html(t)
    assert pb.to_markdown(t).startswith("**T**")
    from docx import Document
    doc = Document(io.BytesIO(pb.to_docx(t)))
    assert len(doc.tables) == 1 and doc.tables[0].rows[3].cells[0].text.startswith("Trade")
    assert pb.to_csv(t).startswith(b",(1) OLS")


def test_other_columns():
    rng = np.random.default_rng(0)
    n = 80
    x = np.cumsum(rng.normal(size=n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] + 0.4 * (2 * x[t - 1] - y[t - 1]) + rng.normal(scale=0.5)
    ts = pd.DataFrame({"y": y, "x": x})
    c = pb.column_from("ardl", models.ardl(ts, "y", ["x"], 2, 2), depvar="y")
    assert "Error-correction term" in c.coefs.index and "Bounds F" in c.stats
    q = adv.quantile_reg(ts, "y", ["x"], (0.25, 0.75))
    assert pb.column_from("quantile", q, q=0.75).name == "Q(0.75)"
    a = adv.arima(pd.Series(x), steps=2)
    assert pb.column_from("arima", a).name.startswith("ARIMA")


def test_figures(pnl):
    o = models.ols(pnl, "y", ["x", "w"])
    cols = [pb.column_from("ols", o, depvar="y")]
    with fg.style("Serif (Times-like)", "Grayscale (print)"):
        pdf = fg.save(fg.coef_plot(cols), "pdf")
    assert pdf.startswith(b"%PDF")
    with fg.style("Sans-serif", "Colour"):
        svg = fg.save(fg.series(pnl, "year", "y", "country", ["C00", "C01"]), "svg")
    assert b"<svg" in svg
    with fg.style():
        png = fg.save(fg.event_study(pd.DataFrame({"k": [-2, -1, 0, 1], "coef": [0, 0, 1, 1.2],
                                                   "low": [-.5, 0, .5, .6], "high": [.5, 0, 1.5, 1.8]})),
                      "png", 300)
    assert png[:4] == b"\x89PNG"


def test_literals_and_steps():
    assert cg.lit(np.int64(3)) == "3" and cg.lit((1,)) == "(1,)"
    assert cg.lit([np.float64(0.5), "a"]) == "[0.5, 'a']"
    code = cg.step(cleaning.fill_missing, (["x"], "linear"), {"within_unit": True})
    assert code.startswith("ds, msg = cleaning.fill_missing(ds, cols=['x'], method='linear', "
                           "within_unit=True)")


def test_script_reproduces_results(pnl, tmp_path):
    """Build a script from recorded steps and models, run it in a fresh process, compare."""
    ds = Dataset(pnl.copy(), "year", "country", {"x": "Exports"}, "test")
    ds.origin = {"id": "o1", "raw": pnl.copy(), "source": "test", "time": "year",
                 "entity": "country", "labels": {"x": "Exports"}, "fetch": None}
    ds.steps = []
    step = cg.step(cleaning.fill_missing, (["w"], "interpolate", True, None))
    ds2, _ = cleaning.fill_missing(ds, ["w"], "interpolate", True, None)
    ds2.origin, ds2.steps = ds.origin, [step]

    ols = models.ols(ds2.df, "y", ["x", "w"], "HC1", None, groups="country", constant=True)
    pan = models.panel(ds2.df, "country", "year", "y", ["x", "w"], "fe", "clustered")
    did = adv.did(ds2.df, "country", "year", "y", [], ["C00", "C01", "C02"], 2010, None, "twfe", 4)
    rec = lambda kind, code: {"kind": kind, "title": kind, "code": code, "origin": "o1",
                              "steps": (step,)}
    models_run = {"ols": rec("ols", cg.ols_code(ds2, "y", ["x", "w"], "HC1", 0, True)),
                  "panel": rec("panel", cg.panel_code(ds2, "y", ["x", "w"], "fe", "clustered")),
                  "did": rec("did", cg.did_code(ds2, "y", [], ["C00", "C01", "C02"], 2010, None,
                                                "twfe", 4))}
    pins = [{**models_run["ols"], "cols": [{"depvar": "y", "se_note": "Robust"}]}]
    # A model on undone data is left out, with a note.
    models_run["iv"] = {"kind": "iv", "title": "old IV", "code": "x", "origin": "o1",
                        "steps": ("something undone",)}
    code, notes = cg.script(ds2, models_run, pins, {"title": "T"})
    assert any("old IV" in n for n in notes)
    compile(code, "analysis.py", "exec")

    (tmp_path / "data").mkdir()
    pnl.to_parquet(tmp_path / "data" / "raw_data.parquet", index=False)
    (tmp_path / "analysis.py").write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, "analysis.py"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    res = tmp_path / "output" / "results"
    got = pd.read_csv(res / "ols_table.csv", index_col=0)
    assert np.allclose(got["Coefficient"], ols.table["Coefficient"], rtol=1e-10)
    got = pd.read_csv(res / "panel_table.csv", index_col=0)
    assert np.allclose(got["Coefficient"], pan.table["Coefficient"], rtol=1e-10)
    got = pd.read_csv(res / "did_table.csv", index_col=0)
    assert np.allclose(got["Coefficient"], did.table["Coefficient"], rtol=1e-10)
    for f in ("table.tex", "table.docx", "table.html"):
        assert (tmp_path / "output" / "tables" / f).exists()
    assert (tmp_path / "output" / "figures" / "did.pdf").exists()


def test_requirements_and_readme(pnl):
    req = cg.requirements("abc123")
    assert "econlab @ git+https://github.com/Joey2627/econ-data-lab@abc123" in req
    assert "statsmodels==" in req
    ds = Dataset(pnl, "year", "country")
    ds.origin = {"source": "World Bank", "fetch": "x"}
    text = cg.readme(ds, {"question": "Q?"}, ["note"], ["analysis.py"], "abc123")
    assert "## How to reproduce" in text and "Q?" in text and "- note" in text


def test_pdf_and_excel(pnl):
    o = models.ols(pnl, "y", ["x"])
    t = pb.regression_table([pb.column_from("ols", o, {"x": "Trade"}, depvar="y")], {"x": "Trade"},
                            title="T")
    pdf = pb.to_pdf(t)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 1000
    from openpyxl import load_workbook
    ws = load_workbook(io.BytesIO(pb.to_xlsx(t))).active
    vals = [c.value for row in ws.iter_rows() for c in row if c.value is not None]
    assert "Trade" in vals and any(str(v).startswith("(1)") for v in vals)


def test_script_reproduces_advanced_models(pnl, tmp_path):
    """The replication script re-runs the advanced estimators and gets the same numbers."""
    from econlab import causal, dpanel, inference, pardl
    d = pnl.assign(w=pnl["w"].fillna(0.0))
    d["policy"] = ((d["country"] < "C05") & (d["year"] >= d["country"].str[1:].astype(int) % 3 + 2008)).astype(int)
    d["lvl"] = d.groupby("country")["y"].cumsum()
    d["lx"] = d.groupby("country")["x"].cumsum()
    ds = Dataset(d.copy(), "year", "country", {}, "test")
    ds.origin = {"id": "o1", "raw": d.copy(), "source": "test", "time": "year",
                 "entity": "country", "labels": {}, "fetch": None}
    ds.steps = []
    kw_dp = dict(lags=1, method="system", steps="two", gmm_lags=(2, 3), collapse=True,
                 endogenous=[], predetermined=[], x_max_lag=3, time_effects=True)
    kw_rd = dict(cutoff=0.0, p=1, kernel="triangular", bwselect="mserd", covariates=None,
                 cluster=None, fuzzy=None, balance=None)
    kw_sc = dict(treated="C00", start=2010, donors=None, predictors=None, outcome_lags=None,
                 in_time_start=None)
    out = {
        "dpanel": (dpanel.dynamic_gmm(d, "country", "year", "y", ["x"], **kw_dp),
                   cg.dpanel_code(ds, "y", ["x"], kw_dp), "table", "Coefficient"),
        "pardl": (pardl.panel_ardl(d, "country", "year", "lvl", ["lx"], 1, 1, "mg", "clustered"),
                  cg.pardl_code(ds, "lvl", ["lx"], 1, 1, "mg", "clustered"), "long_run", "Coefficient"),
        "staggered": (causal.callaway_santanna(d, "country", "year", "y", treat_col="policy",
                                               control="never", covariates=None, bootstrap=0),
                      cg.staggered_code(ds, "y", {"treat_col": "policy"}, "never", [], 0),
                      "overall", "Coefficient"),
        "rdd": (causal.rd(d, "y", "x", **kw_rd), cg.rdd_code(ds, "y", "x", kw_rd),
                "estimate", "Coefficient"),
        "synth": (causal.synth(d, "country", "year", "y", **kw_sc), cg.synth_code(ds, "y", kw_sc),
                  "weights", "Weight"),
        "vecm": (inference.vecm(d[d.country == "C00"].sort_values("year")[["lvl", "lx"]]
                                .reset_index(drop=True), ["lvl", "lx"], 1, 1, "co", steps=10),
                 cg.vecm_code(ds, "C00", ["lvl", "lx"], 1, 1, "co", 10), "alpha", "Coefficient"),
        "iv": (inference.panel_iv(d, "country", "year", "y", ["x"], ["w"], [], "clustered",
                                  time_effects=True, estimator="2sls"),
               cg.iv_code(ds, "y", ["x"], ["w"], [], "clustered", fe=True, time_effects=True),
               "table", "Coefficient"),
    }
    rec = lambda kind, code: {"kind": kind, "title": kind, "code": code, "origin": "o1", "steps": ()}
    models_run = {k: rec(k, v[1]) for k, v in out.items()}
    pins = [{**models_run["dpanel"], "cols": [{"depvar": "y"}]},
            {**models_run["pardl"], "cols": [{"depvar": "lvl"}]}]
    code, notes = cg.script(ds, models_run, pins, {"title": "T"})
    compile(code, "analysis.py", "exec")
    (tmp_path / "data").mkdir()
    d.to_parquet(tmp_path / "data" / "raw_data.parquet", index=False)
    (tmp_path / "analysis.py").write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, "analysis.py"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    res = tmp_path / "output" / "results"
    for kind, (o, _, attr, col) in out.items():
        want = getattr(o, attr)
        got = pd.read_csv(res / f"{kind}_{attr}.csv", index_col=0)
        assert np.allclose(got[col].to_numpy(float), want[col].to_numpy(float), rtol=1e-6,
                           equal_nan=True), kind
    for f in ("table.xlsx", "table.pdf"):
        assert (tmp_path / "output" / "tables" / f).exists()
