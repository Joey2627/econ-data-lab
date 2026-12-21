"""Research questions: state what you want to know, then check each result against it.

No Streamlit here. A research question is a plain dict:
    {"question", "type", "y", "x", "expected", "context", "saved_at"}
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from econlab.interpret import _name, num, pval

QUESTION_TYPES = {
    "effect": "How is x related to y? (association)",
    "causal": "What is the causal effect of a policy, shock or treatment?",
    "longrun": "Is there a long-run relationship between x and y?",
    "dynamic": "Does x help predict y over time? (dynamics, feedback)",
    "forecast": "Where is y heading? (forecast)",
}

EXPECTED = {"positive": "x raises y (positive effect)",
            "negative": "x lowers y (negative effect)",
            "any": "No prior expectation about the direction"}

# Which pages answer which kind of question, and why.
METHODS = {
    "effect": [
        ("views/ols.py", "OLS regression", "the baseline: how y moves with x, other things equal"),
        ("views/panel.py", "Panel data", "with countries over years, fixed effects remove "
                                         "everything constant within a country"),
        ("views/quantile.py", "Quantile regression", "whether the relationship differs at the "
                                                     "bottom and top of y"),
    ],
    "causal": [
        ("views/did.py", "Difference-in-differences", "a policy or shock that hit some units "
                                                      "and not others at a known time"),
        ("views/iv.py", "IV / 2SLS", "when x is endogenous and you have an instrument that "
                                     "moves x but affects y only through x"),
        ("views/panel.py", "Panel data", "two-way fixed effects as a first causal approximation"),
    ],
    "longrun": [
        ("views/unit_root.py", "Unit-root tests", "first: are the series I(0) or I(1)?"),
        ("views/ardl.py", "ARDL and bounds test", "long-run relationship with a mix of I(0) "
                                                  "and I(1) variables"),
        ("views/var.py", "VAR and Granger", "the Johansen test when all variables are I(1)"),
    ],
    "dynamic": [
        ("views/unit_root.py", "Unit-root tests", "first: use stationary series in a VAR"),
        ("views/var.py", "VAR and Granger", "Granger causality, impulse responses, feedback"),
        ("views/ardl.py", "ARDL and bounds test", "short- and long-run effects of x on y"),
    ],
    "forecast": [
        ("views/unit_root.py", "Unit-root tests", "decide whether to difference"),
        ("views/arima.py", "ARIMA forecasting", "forecast y from its own past"),
        ("views/var.py", "VAR and Granger", "forecast several series together"),
    ],
}


def hypotheses(rq: dict, labels: dict | None = None) -> tuple[str, str]:
    """Null and alternative hypotheses in words."""
    y, x = _name(rq.get("y") or "y", labels), _name(rq.get("x") or "x", labels)
    t, e = rq.get("type"), rq.get("expected", "any")
    if t == "forecast":
        return (f"{y} follows its past pattern; no change in direction.",
                f"{y} will {'rise' if e == 'positive' else 'fall' if e == 'negative' else 'change'}.")
    if t == "dynamic":
        return (f"Past values of {x} do not help predict {y}.",
                f"Past values of {x} help predict {y}.")
    if t == "longrun":
        return (f"There is no long-run relationship between {x} and {y}.",
                f"{x} and {y} move together in the long run"
                + (f", with {x} {'raising' if e == 'positive' else 'lowering'} {y}." if e != "any"
                   else "."))
    if t == "causal":
        x = x if rq.get("x") else "the treatment"
    direction = {"positive": "raises", "negative": "lowers"}.get(e, "affects")
    return f"{x} has no effect on {y}.", f"{x} {direction} {y}."


def default_question(rq: dict, labels: dict | None = None) -> str:
    y, x = _name(rq.get("y") or "y", labels), _name(rq.get("x") or "x", labels)
    return {
        "effect": f"How is {x} related to {y}?",
        "causal": f"What is the causal effect of {x} on {y}?",
        "longrun": f"Is there a long-run relationship between {x} and {y}?",
        "dynamic": f"Does {x} help predict {y}?",
        "forecast": f"Where is {y} heading over the next few years?",
    }.get(rq.get("type"), f"How does {x} affect {y}?")


# --- answering ------------------------------------------------------------------------

def _verdict(b: float, p: float, expected: str) -> str:
    """supported / partial / not_supported / contradicted / found / none."""
    if not np.isfinite(p):
        return "na"
    if expected == "any":
        return "found" if p < 0.05 else "partial" if p < 0.10 else "none"
    right = (b > 0) == (expected == "positive")
    if p < 0.05:
        return "supported" if right else "contradicted"
    if p < 0.10:
        return "partial" if right else "contradicted"
    return "not_supported"


HEADLINE = {
    "supported": "Hypothesis supported",
    "partial": "Weak support (significant only at 10%)",
    "not_supported": "Hypothesis not supported: no significant effect",
    "contradicted": "Result contradicts the hypothesis",
    "found": "Significant effect found",
    "none": "No significant effect",
    "na": "Cannot answer with this model",
}


def _coef_answer(rq, b, p, what: str, labels) -> dict:
    v = _verdict(b, p, rq.get("expected", "any"))
    sign = "positive" if b > 0 else "negative"
    return {"status": v, "headline": HEADLINE[v],
            "detail": f"The {what} of {_name(rq['x'], labels)} on {_name(rq['y'], labels)} is "
                      f"**{sign}** ({num(b)}, {pval(p)})."}


def answer(rq: dict | None, kind: str, out, y_used: str | None = None,
           labels: dict | None = None) -> dict | None:
    """How a result answers the research question. None if no question is set."""
    if not rq or not rq.get("y"):
        return None
    na = lambda msg: {"status": "na", "headline": HEADLINE["na"], "detail": msg}
    y, x = rq["y"], rq.get("x")
    if y_used is not None and y_used != y:
        return na(f"This model explains {_name(y_used, labels)}, but your research question is "
                  f"about {_name(y, labels)}. Pick {_name(y, labels)} as the dependent variable.")

    if kind == "did" and rq.get("type") != "causal":
        return na("Difference-in-differences estimates the effect of a treatment or policy. Set "
                  "the question type to 'causal effect' to have it answer your question.")
    if kind == "arima" and rq.get("type") != "forecast":
        return na("ARIMA forecasts y from its own past, so it cannot test the effect of "
                  f"{_name(x or 'x', labels)}. Use it for a forecast question.")
    if kind == "did":
        e = out.estimate.iloc[0]
        a = _coef_answer({**rq, "x": x or "treatment"}, e["Coefficient"], e["p-value"],
                         "estimated effect", {**(labels or {}), "treatment": "the treatment"})
        return a

    if kind == "arima":
        last, end = out.fitted["actual"].iloc[-1], out.forecast.iloc[-1]
        rising = end["forecast"] > last
        lo, hi = end["low"], end["high"]
        exp = rq.get("expected", "any")
        sure = (lo > last) if rising else (hi < last)
        if exp == "any":
            st = "found" if sure else "none"
        elif rising == (exp == "positive"):
            st = "supported" if sure else "partial"
        else:
            st = "contradicted" if sure else "not_supported"
        heads = {**HEADLINE, "found": "Clear direction in the forecast",
                 "none": "No clear direction: the interval includes today's level",
                 "partial": "Forecast points the expected way, but the interval includes today's level"}
        return {"status": st, "headline": heads[st],
                "detail": f"{_name(y, labels)} is forecast to {'rise' if rising else 'fall'} from "
                          f"{num(last)} to **{num(end['forecast'])}** by {end['period']} "
                          f"(interval {num(lo)} to {num(hi)})."}

    if not x:
        return na("Set a key variable (x) in your research question to get an answer here.")

    if kind == "var":
        g = out.granger
        row = g[(g["Cause (x)"] == x) & (g["Effect (y)"] == y)]
        if row.empty:
            return na(f"Include both {_name(x, labels)} and {_name(y, labels)} in the VAR.")
        p = float(row["p-value"].iloc[0])
        ir = out.irf[(out.irf["response"] == y) & (out.irf["impulse"] == x)]
        b = float(ir["value"].sum()) if len(ir) else np.nan
        v = _verdict(b, p, rq.get("expected", "any"))
        return {"status": v, "headline": HEADLINE[v],
                "detail": f"{_name(x, labels)} {'does' if p < 0.05 else 'does **not**'} Granger-cause "
                          f"{_name(y, labels)} ({pval(p)}); the cumulative response of "
                          f"{_name(y, labels)} to a shock in {_name(x, labels)} is "
                          f"**{'positive' if b > 0 else 'negative'}** ({num(b)})."}

    if kind == "ardl":
        b = out.bounds
        lo, hi = b["5% bounds"]
        if x not in out.long_run.index:
            return na(f"{_name(x, labels)} is not among this model's regressors.")
        r = out.long_run.loc[x]
        if b["F statistic"] < lo:
            st = "not_supported" if rq.get("type") == "longrun" or rq.get("expected") != "any" else "none"
            return {"status": st, "headline": "No long-run relationship",
                    "detail": f"The bounds test finds no cointegration (F = {num(b['F statistic'])} "
                              f"< {num(lo)}), so there is no long-run effect of "
                              f"{_name(x, labels)} to report."}
        a = _coef_answer(rq, r["Coefficient"], r["p-value"], "long-run effect", labels)
        if b["F statistic"] <= hi:
            a["detail"] += " The bounds test is inconclusive, so treat this as tentative."
            if a["status"] == "supported":
                a["status"], a["headline"] = "partial", "Tentative support (bounds test inconclusive)"
        return a

    if kind == "vecm":
        cols = list(out.data.columns)
        if y not in cols or (x and x not in cols):
            return na("Include both variables of your research question in the VECM.")
        b = out.beta.xs("_ce1", level="Relation") if "_ce1" in out.beta.index.get_level_values(0) else None
        if b is None or not x or cols[0] != y or x not in b.index:
            return na(f"Put {_name(y, labels)} first (it is normalised to 1) and include "
                      f"{_name(x or 'x', labels)} to read its long-run effect.")
        r = b.loc[x]
        return _coef_answer(rq, -float(r["Coefficient"]), float(r["p-value"]), "long-run effect", labels)
    if kind == "staggered":
        o = out.overall.iloc[0]
        return _coef_answer({**rq, "x": x or "treatment"}, o["Coefficient"], o["p-value"],
                            "average effect on the treated", {**(labels or {}), "treatment": "the treatment"})
    if kind == "rdd":
        e, r = out.estimate.loc["Conventional"], out.estimate.loc["Robust"]
        return _coef_answer({**rq, "x": x or "treatment"}, e["Coefficient"], r["p-value"],
                            "effect at the cutoff", {**(labels or {}), "treatment": "crossing the cutoff"})
    if kind == "synth":
        post = out.path[out.path.iloc[:, 0] >= out.start]
        gap = float(post["Gap"].mean())
        return _coef_answer({**rq, "x": x or "treatment"}, gap, float(out.tests["p-value"].iloc[0]),
                            f"average post-treatment gap in {out.treated}",
                            {**(labels or {}), "treatment": "the treatment"})
    if kind == "pardl":
        if x not in out.long_run.index:
            return na(f"{_name(x, labels)} is not among this model's long-run regressors.")
        r = out.long_run.loc[x]
        a = _coef_answer(rq, r["Coefficient"], r["p-value"], "long-run effect", labels)
        if "ECT" in out.short_run.index and out.short_run.loc["ECT", "Coefficient"] >= 0:
            a["detail"] += " The error-correction term is not negative, so the long run is not reliable."
        return a

    if kind == "quantile":
        t = out.tables[min(out.tables, key=lambda q: abs(q - 0.5))]
        if x not in t.index:
            return na(f"{_name(x, labels)} is not among this model's regressors.")
        return _coef_answer(rq, t.loc[x, "Coefficient"], t.loc[x, "p-value"],
                            "median (50th percentile) effect", labels)

    table = out.table
    if x not in table.index:
        return na(f"{_name(x, labels)}, your key variable, is not in this model. Add it as a "
                  "regressor" + (" (endogenous or exogenous)." if kind == "iv" else "."))
    what = {"iv": "2SLS (causal) effect", "panel": "estimated effect"}.get(kind, "estimated effect")
    return _coef_answer(rq, table.loc[x, "Coefficient"], table.loc[x, "p-value"], what, labels)
