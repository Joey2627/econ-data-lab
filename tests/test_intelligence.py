"""The advisor, test explanations, methodology drafts and the optional Claude helpers."""

import json
import types

import numpy as np
import pandas as pd
import pytest

from econlab import advisor, ai, explain, interpret, models
from econlab import methodology as meth
from econlab.data import Dataset


def _panel(n=12, t=30, seed=0, treat=True):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, level = rng.normal(), 0.0
        for k, year in enumerate(range(1990, 1990 + t)):
            level += rng.normal()                      # a random walk: I(1)
            d = int(treat and i < n // 2 and year >= 2005)
            x = rng.normal() + 0.5 * a
            rows.append(dict(country=f"C{i:02d}", year=year, x=x, walk=level, policy=d,
                             gdp=np.exp(rng.normal(8, 1)),   # positive, right-skewed
                             y=1 + 2 * x + a + 1.5 * d + rng.normal()))
    return pd.DataFrame(rows)


@pytest.fixture
def pnl():
    return _panel()


@pytest.fixture
def series():
    rng = np.random.default_rng(1)
    t = 60
    x = np.cumsum(rng.normal(size=t))
    return pd.DataFrame({"year": range(1960, 1960 + t), "x": x, "y": 0.5 * x + rng.normal(size=t),
                         "g": rng.normal(size=t)})


LABELS = {"y": "GDP growth (annual %)", "x": "Remittances (% of GDP)", "walk": "Debt stock",
          "policy": "Reform", "gdp": "GDP per capita"}


# --- profile ---------------------------------------------------------------------------

def test_profile_detects_panel_and_variables(pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    assert p.structure == "panel" and p.n_units == 12 and p.n_periods == 30
    assert p.balanced and p.frequency == "annual" and p.long_panel
    v = p.variables
    assert v["policy"].kind == "binary"
    assert v["gdp"].kind == "skewed"
    assert v["walk"].order in ("I(1)", "I(2)")
    assert v["x"].order == "I(0)"
    tr = v["policy"].treatment
    assert tr and len(tr["treated"]) == 6 and len(tr["never"]) == 6 and tr["starts"] == [2005]
    assert not tr["staggered"]
    text = " ".join(p.findings)
    assert "Panel data" in text and "Treatment-like" in text and "12 countries" in text
    assert "balanced panel of 12 countries observed annually over 30 years" in p.sentence()


def test_profile_unbalanced_and_cross_section(pnl):
    p = advisor.profile(pnl.drop(index=[3, 4, 5]), "year", "country")
    assert p.structure == "panel" and not p.balanced and p.gaps == 1
    cs = advisor.profile(pnl[pnl.year == 2000].drop(columns="year"), None, "country")
    assert cs.structure == "cross_section"


def test_profile_time_series(series):
    p = advisor.profile(series, "year", None)
    assert p.structure == "time_series" and p.n_periods == 60
    assert p.variables["g"].order == "I(0)"
    assert p.variables["x"].order == "I(1)"


def test_treatment_pattern_rejects_switching_off(pnl):
    d = pnl.copy()
    d.loc[(d.country == "C00") & (d.year == 2010), "policy"] = 0
    assert advisor.treatment_pattern(d, "policy", "year", "country") is None


def test_frequency():
    assert advisor.frequency(pd.Series(pd.date_range("2000-01-01", periods=20, freq="QS"))) == "quarterly"
    assert advisor.frequency(pd.Series(pd.date_range("2000-01-01", periods=20, freq="MS"))) == "monthly"
    assert advisor.frequency(pd.Series([1990, 1991, 1992])) == "annual"


# --- recommendations -------------------------------------------------------------------

def _rank(recs):
    return [r.kind for r in recs]


def test_panel_effect_question_recommends_panel(pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    recs = advisor.recommend(p, {"type": "effect", "y": "y", "x": "x"})
    assert recs[0].kind == "panel" and recs[0].fit == "Best fit"
    assert any("fixed effects" in w for w in recs[0].why)
    assert all(0 <= r.score <= 100 for r in recs)
    ols = next(r for r in recs if r.kind == "ols")
    assert any("Pooled OLS" in c for c in ols.cautions)


def test_causal_question_with_treatment_recommends_did(pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    recs = advisor.recommend(p, {"type": "causal", "y": "y", "x": "policy"})
    assert recs[0].kind == "did"
    assert any("treatment" in w.lower() for w in recs[0].why)


def test_cross_section_rules_out_time_series_models(pnl):
    cs = advisor.profile(pnl[pnl.year == 2000].drop(columns="year"), None, "country")
    recs = {r.kind: r for r in advisor.recommend(cs, None)}
    for k in ("ardl", "var", "arima", "unit_root", "panel", "did"):
        assert recs[k].score == 0 and recs[k].fit == "Not suitable"
    assert recs["ols"].score > 0


def test_time_series_long_run_question(series):
    p = advisor.profile(series, "year", None)
    recs = advisor.recommend(p, {"type": "longrun", "y": "y", "x": "x"})
    assert recs[0].kind in ("ardl", "var")
    ur = next(r for r in recs if r.kind == "unit_root")
    assert ur.fit == "Do first" and ur.score < recs[0].score
    assert next(r for r in recs if r.kind == "panel").score == 0


def test_binary_outcome_blocks_quantile(pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    q = advisor.fit_for("quantile", p, {"type": "effect", "y": "policy", "x": "x"})
    assert q.score == 0


def test_robustness_plan(pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    plan = advisor.robustness_plan("panel", p, {"y": "gdp"}, spec={"y": "gdp"})
    names = [r["Check"] for r in plan]
    assert "Drop one country at a time" in names and "Log outcome" in names
    assert any(r["Automatic"] for r in plan) and any(not r["Automatic"] for r in plan)
    for kind in ("ols", "iv", "did", "ardl", "var", "quantile", "arima"):
        assert advisor.robustness_plan(kind, p)


def test_suggest_questions_and_feasibility(pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    qs = advisor.suggest_questions(p)
    assert qs and all(q["y"] in pnl.columns for q in qs)
    assert any(q["type"] == "causal" and q["x"] == "policy" for q in qs)
    f = advisor.feasibility(p, {"type": "effect", "y": "y", "x": "x"}, pnl)
    assert f[0][0] == "pass" and any("12 countries" in t for _, t in f)
    f2 = advisor.feasibility(p, {"type": "causal", "y": "y", "x": "x"}, pnl)
    assert any(s == "warn" and "design" in t for s, t in f2)


# --- test explanations -----------------------------------------------------------------

def test_explain_reads_results():
    t = pd.DataFrame({"Test": ["Breusch-Pagan (heteroskedasticity)", "Ramsey RESET (functional form)",
                               "Durbin-Watson (autocorrelation)", "Unknown test"],
                      "Statistic": [10.0, 1.0, 1.1, 0.0], "p-value": [0.001, 0.4, np.nan, 0.5]})
    e = explain.explain(t)
    assert len(e) == 3                         # the unknown test is skipped
    assert e.iloc[0]["Your result"].startswith("**Rejected**") and "robust" in e.iloc[0]["Your result"]
    assert e.iloc[1]["Your result"].startswith("**Not rejected**")
    assert "positive autocorrelation" in e.iloc[2]["Your result"]


def test_explain_guides_cover_app_tests():
    for name in ["Breusch-Pagan LM (random effects)", "White (heteroskedasticity, general form)",
                 "Pesaran CD (cross-sectional dependence)", "Wooldridge (serial correlation in panel)",
                 "Hausman (FE vs RE)", "Wu-Hausman (endogeneity)", "C statistic (endogeneity, GMM)",
                 "Anderson-Rubin (weak-IV robust)", "Sargan (overidentification)",
                 "Hansen J (GMM overidentification)", "ADF", "KPSS", "Zivot-Andrews",
                 "Ljung-Box Q(10) (autocorrelation)", "Breusch-Godfrey LM(2) (serial correlation)",
                 "Jarque-Bera (joint normality)", "Bounds test", "Granger causality",
                 "Joint pre-trend test", "First-stage F", "CUSUM"]:
        assert explain.guide(name) is not None, name
    assert explain.guide("Breusch-Pagan LM (random effects)")["name"].endswith("random effects")
    assert explain.guide("Breusch-Pagan (heteroskedasticity)")["name"] == "Breusch-Pagan test"
    assert explain.guide("ADF")["reject_good"]
    for _, g in explain.TESTS:
        assert g["ref"] in meth.REFS


def test_explain_on_real_ols_output(pnl):
    o = models.ols(pnl, "y", ["x"], "HC1")
    e = explain.explain(o.diagnostics)
    assert len(e) >= 3 and e["Your result"].str.len().gt(10).all()


# --- interpretation: economic size ---------------------------------------------------------

def test_magnitude(pnl):
    o = models.ols(pnl, "y", ["x", "policy"], "HC1")
    pts = interpret.magnitude(o.table, pnl, "y", LABELS)
    assert pts and "Economic size" in pts[0] and "switching it from 0 to 1" in pts[0]
    assert interpret.magnitude(o.table, None, "y", LABELS) == []
    assert any("Economic size" in p for p in interpret.ols(o, "y", LABELS))


# --- methodology -------------------------------------------------------------------------

@pytest.fixture
def analysis(pnl):
    meta = {"y": {"description": "Real GDP growth.", "unit": "%",
                  "source": "World Bank, World Development Indicators (original source: IMF)"},
            "x": {"description": "Remittances.", "unit": "% of GDP",
                  "source": "World Bank, World Development Indicators"}}
    ds = Dataset(pnl, "year", "country", LABELS, "World Bank WDI", meta=meta,
                 origin={"source": "World Bank WDI"})
    ds.notes = ["Kept a balanced panel."]
    o = models.ols(pnl, "y", ["x"], "cluster", groups="country")
    runs = {"ols": {"kind": "ols", "title": "OLS: growth", "data": pnl.loc[o.data.index],
                    "spec": {"y": "y", "xs": ["x"], "cov": "cluster", "entity": "country",
                             "time": "year", "nobs": o.nobs}},
            "panel": {"kind": "panel", "title": "Panel FE: growth", "data": pnl,
                      "spec": {"y": "y", "xs": ["x"], "model": "twfe", "cov": "kernel",
                               "entity": "country", "time": "year"}},
            "ardl": {"kind": "ardl", "title": "ARDL: growth (C00)", "data": pnl[pnl.country == "C00"],
                     "spec": {"y": "y", "xs": ["x"], "order": {"p": 2, "x": 1}, "case": 3,
                              "ic": "aic", "maxlag": 4, "time": "year"}}}
    rq = {"type": "effect", "y": "y", "x": "x", "expected": "positive",
          "question": "Do remittances raise growth?", "context": "12 countries", "saved_at": 0}
    from econlab.credibility import Check
    cred = {"ols": {"title": "OLS: growth", "score": 70, "grade": "Moderate", "answer": None,
                    "checks": [Check("Inference", "Few clusters", "warn", "Only 12 clusters.",
                                     "Use a wild bootstrap.")],
                    "robustness": pd.DataFrame({"Specification": ["Baseline", "HC3", "Winsorized"],
                                                "Result holds?": ["Yes", "Yes", "No"]})}}
    return ds, rq, advisor.profile(pnl, "year", "country", LABELS), runs, cred


def test_draft_uses_actual_decisions(analysis):
    ds, rq, p, runs, cred = analysis
    md, refs = meth.draft(ds, rq, p, runs, cred)
    assert "*Do remittances raise growth?*" in md
    assert "balanced panel of 12 countries observed annually" in md
    assert "standard errors clustered by country (Cameron & Miller, 2015)" in md
    assert "Driscoll-Kraay" in md and "two-way fixed-effects" in md
    assert "ARDL(2, 1)" in md and "AIC criterion from a maximum of 4 lags" in md
    assert "Kept a balanced panel." in md
    assert "Only 12 clusters." in md and "in 1 of 2 alternative specifications" in md
    assert "(World Bank, " in md and "IMF" not in md.split("### Data")[1].split("**Variables")[0]
    # every in-text citation has a reference, and nothing uncited is listed
    cited = {v[0] for k, v in meth.REFS.items() if f"({v[0]}" in md or f"; {v[0]}" in md}
    assert len(refs) >= len(cited) > 5
    assert any(r.startswith("Cameron, A. C., & Miller") for r in refs)
    assert not any(r.startswith("Goodman-Bacon") for r in refs)


def test_decisions_and_facts(analysis):
    ds, rq, p, runs, cred = analysis
    log = meth.decisions(ds, rq, p, runs, cred)
    assert {"Question", "Data", "Model", "Inference", "Specification", "Credibility",
            "Robustness"} <= set(log["Stage"])
    assert log["Justification"].str.len().gt(0).all()
    f = meth.facts(ds, rq, p, runs, cred)
    json.dumps(f)
    assert [m["kind"] for m in f["models"]] == ["ols", "panel", "ardl"]
    assert f["models"][0]["credibility"]["checks"][0]["check"] == "Few clusters"


def test_draft_without_models_and_docx(analysis):
    ds, rq, p, runs, cred = analysis
    md, refs = meth.draft(ds, None, p, {}, {})
    assert "No models have been estimated yet" in md
    md, refs = meth.draft(ds, rq, p, runs, cred)
    b = meth.to_docx(md, refs)
    assert b[:2] == b"PK" and len(b) > 5000


# --- optional AI ----------------------------------------------------------------------------

def test_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ai.api_key(None) is None
    assert ai.api_key({"ANTHROPIC_API_KEY": "k1"}) == "k1"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k2")
    assert ai.api_key({}) == "k2"


def test_rq_schema_restricts_columns():
    s = ai.rq_schema(["y", "x"])
    item = s["properties"]["suggestions"]["items"]
    assert item["properties"]["y"]["enum"] == ["y", "x"]
    assert item["properties"]["x"]["enum"] == ["", "y", "x"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])


class _FakeMessages:
    def __init__(self, text, stop="end_turn"):
        self.text, self.stop, self.kw = text, stop, None

    def create(self, **kw):
        self.kw = kw
        return types.SimpleNamespace(stop_reason=self.stop,
                                     content=[types.SimpleNamespace(type="text", text=self.text)])


def _fake(monkeypatch, text, stop="end_turn"):
    msgs = _FakeMessages(text, stop)
    client = types.SimpleNamespace(beta=types.SimpleNamespace(messages=msgs))
    monkeypatch.setattr(ai, "_client", lambda key: client)
    return msgs


def test_suggest_questions_with_fake_claude(monkeypatch, pnl):
    p = advisor.profile(pnl, "year", "country", LABELS)
    answer = {"comment": "ok", "suggestions": [
        {"question": "Q1", "type": "effect", "y": "y", "x": "x", "expected": "positive",
         "mechanism": "m", "threats": "t", "method": "Panel FE"},
        {"question": "Q2", "type": "forecast", "y": "y", "x": "", "expected": "any",
         "mechanism": "m", "threats": "t", "method": "ARIMA"}]}
    msgs = _fake(monkeypatch, json.dumps(answer))
    out = ai.suggest_questions("key", "remittances and growth", p, LABELS)
    assert out["suggestions"][1]["x"] is None and out["suggestions"][0]["x"] == "x"
    kw = msgs.kw
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "Remittances (% of GDP)" in kw["messages"][0]["content"]
    assert str(pnl["y"].iloc[0]) not in kw["messages"][0]["content"]   # no data values sent


def test_structured_refusal(monkeypatch):
    _fake(monkeypatch, "", stop="refusal")
    with pytest.raises(ai.AIError):
        ai.structured("key", "s", "p", {"type": "object"})
