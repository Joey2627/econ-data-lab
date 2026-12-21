"""Stata and R versions of the replication code.

Each model's exact estimation sample is saved as data/models/<kind>.csv with
Stata/R-safe variable names, and the do-file and R script estimate the same model
with each language's standard commands. Coefficients should match the Python
results; standard errors can differ slightly where packages apply different
small-sample corrections (noted in the code). No Streamlit here.
"""

from __future__ import annotations

import datetime as dt
import math
import re

import numpy as np
import pandas as pd

from econlab import statar_extra as X

# --- names and data ------------------------------------------------------------------------

def safe_names(cols, maxlen: int = 30) -> dict:
    """Original column -> name valid in both Stata and R (lower case, letters/digits/_)."""
    out, used = {}, set()
    for c in cols:
        n = re.sub(r"[^0-9a-zA-Z_]", "_", str(c)).strip("_").lower() or "v"
        n = re.sub(r"_+", "_", n)
        if n[0].isdigit():
            n = "v" + n
        n = n[:maxlen]
        base, i = n, 2
        while n in used or n in RESERVED:
            n = f"{base[:maxlen - len(str(i)) - 1]}_{i}"
            i += 1
        used.add(n)
        out[c] = n
    return out


RESERVED = {"if", "in", "for", "_n", "_t", "id", "t", "trend", "byte", "int", "long", "float",
            "double", "str", "function", "true", "false", "null", "na", "inf", "nan", "next",
            "break", "repeat", "while", "else", "d", "data", "obs", "forecast", "mse", "lower",
            "upper", "y", "fc", "m", "v", "s", "pkgs", "missing", "treated", "post",
            "first_treat"}
KEEP = {"D", "treated", "post", "first_treat"}   # difference-in-differences columns, used as is


def event_dummies(d: pd.DataFrame, time: str, window: int) -> tuple[pd.DataFrame, list[str]]:
    """Leads/lags of treatment exactly as in EconLab's event study (period −1 left out)."""
    rel = (d[time] - d["first_treat"]).where(d["treated"] == 1).clip(-window, window)
    ks = [int(k) for k in sorted(rel.dropna().unique()) if k != -1]
    names = []
    for k in ks:
        n = f"ev_m{-k}" if k < 0 else f"ev_p{k}" if k > 0 else "ev_0"
        d[n] = (rel == k).astype(int)
        names.append(n)
    return d, names


def model_data(spec: dict, data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The estimation sample with safe names, and the name map."""
    d = data.copy()
    if spec["kind"] == "did":
        d, ev = event_dummies(d, spec["time"], spec["window"])
        spec["events"] = ev
    fixed = {c: c for c in d.columns if c in KEEP or str(c).startswith("ev_")}
    names = {**safe_names([c for c in d.columns if c not in fixed]), **fixed}
    return d.rename(columns=names).reset_index(drop=True), names


# --- shared bits ---------------------------------------------------------------------------

def _ref_lines(spec: dict, names: dict, comment: str) -> list[str]:
    ref = spec.get("ref") or {}
    if not ref:
        return []
    out = [f"{comment} EconLab (Python) estimates, for comparison:"]
    for term, (b, se) in list(ref.items())[:12]:
        out.append(f"{comment}   {names.get(term, term):<28} {b: .6g}  (s.e. {se:.6g})")
    return out


def _labels(names: dict, labels: dict) -> dict:
    return {names[c]: labels[c] for c in names if c in labels}


def _hac_lag(spec) -> int:
    n = spec.get("nobs") or 0
    return int(spec.get("hac") or math.floor(4 * (n / 100) ** (2 / 9)))


# --- Stata ---------------------------------------------------------------------------------

def _st_q(s: str) -> str:
    return '"' + str(s).replace('"', "'")[:80] + '"'


def stata_block(spec: dict, names: dict, labels: dict) -> list[str]:
    k = spec["kind"]
    n = lambda c: names.get(c, c)
    lines = [f'import delimited using "data/models/{k}.csv", clear case(preserve) asdouble']
    for v, lab in _labels(names, labels).items():
        lines.append(f"label variable {v} {_st_q(lab)}")
    ent, tim = (n(spec["entity"]) if spec.get("entity") else None), \
        (n(spec["time"]) if spec.get("time") else None)
    if ent:
        lines.append(f"capture confirm numeric variable {ent}")
        lines.append(f"if _rc encode {ent}, generate(id)")
        lines.append(f"else generate id = {ent}")
    lines += _ref_lines(spec, names, "*")

    if k == "ols":
        y, xs = n(spec["y"]), " ".join(n(x) for x in spec["xs"])
        nc = "" if spec.get("constant", True) else " noconstant"
        cov = spec["cov"]
        if cov == "HAC":
            lines += ["generate long obs = _n", "tsset obs",
                      f"newey {y} {xs}{', noconstant' if nc else ','} lag({_hac_lag(spec)})",
                      "* newey scales by N/(N-K); statsmodels' HAC does not, so s.e. differ slightly."]
        else:
            vce = {"HC1": "vce(robust)", "HC3": "vce(hc3)", "cluster": "vce(cluster id)",
                   "nonrobust": ""}[cov]
            opts = ", ".join(o for o in (nc.strip(), vce) if o)
            lines.append(f"regress {y} {xs}" + (f", {opts}" if opts else ""))
        lines.append(f"estimates store m_{k}")

    elif k == "panel":
        y, xs = n(spec["y"]), " ".join(n(x) for x in spec["xs"])
        m, cov = spec["model"], spec["cov"]
        lines.append(f"xtset id {tim}")
        vce = {"clustered": "vce(cluster id)", "robust": "vce(robust)", "unadjusted": ""}.get(cov)
        if cov == "twoway":
            lines += ["capture which reghdfe",
                      "if _rc ssc install reghdfe, replace",
                      "capture which ftools", "if _rc ssc install ftools, replace"]
            absorb = {"fe": "id", "twfe": f"id {tim}", "te": tim}.get(m, "id")
            lines.append(f"reghdfe {y} {xs}, absorb({absorb}) vce(cluster id {tim})")
        elif cov == "kernel":
            lines += ["capture which xtscc", "if _rc ssc install xtscc, replace"]
            extra = {"fe": ", fe", "twfe": f" i.{tim}, fe", "te": f" i.{tim}"}.get(m, "")
            lines.append(f"xtscc {y} {xs}{extra}")
        else:
            o = f", {vce}" if vce else ""
            if m == "fe":
                lines.append(f"xtreg {y} {xs}, fe{(' ' + vce) if vce else ''}")
            elif m == "twfe":
                lines.append(f"xtreg {y} {xs} i.{tim}, fe{(' ' + vce) if vce else ''}")
                lines.append("* xtreg's constant uses a different normalisation of the year "
                             "effects, so it differs from EconLab's; the slopes match.")
            elif m == "re":
                lines.append(f"xtreg {y} {xs}, re{(' ' + vce) if vce else ''}")
            elif m == "te":
                lines.append(f"regress {y} {xs} i.{tim}{o}")
            elif m == "pooled":
                lines.append(f"regress {y} {xs}{o}")
            elif m == "between":
                lines.append(f"xtreg {y} {xs}, be")
                lines.append("* xtreg, be has no robust option; EconLab uses robust s.e. here.")
            elif m == "fd":
                dx = " ".join(f"D.{n(x)}" for x in spec["xs"])
                lines.append(f"regress D.{y} {dx}, noconstant{(' ' + vce) if vce else ''}")
        if cov in ("clustered", "robust"):
            lines.append("* Stata scales clustered s.e. by G/(G-1); linearmodels does not by "
                         "default, so s.e. differ slightly. Coefficients match.")
        lines.append(f"estimates store m_{k}")

    elif k == "iv":
        y = n(spec["y"])
        endog = " ".join(n(x) for x in spec["endog"])
        instr = " ".join(n(x) for x in spec["instr"])
        exog = " ".join(n(x) for x in spec["exog"])
        cov = spec["cov"]
        if cov == "kernel":
            lines += ["generate long obs = _n", "tsset obs"]
        vce = {"robust": ", vce(robust)", "unadjusted": "", "clustered": ", vce(cluster id)",
               "kernel": ", vce(hac nwest)"}[cov]
        est = spec.get("estimator", "2sls")
        if spec.get("fe"):
            vce = {"clustered": ", fe vce(cluster id)", "robust": ", fe vce(cluster id)"}.get(cov, ", fe")
            te = f" i.{tim}" if spec.get("time_effects") else ""
            meth = {"2sls": "", "liml": " * xtivreg has no LIML; this is 2SLS", "gmm": " * xtivreg has no GMM; this is 2SLS"}
            lines += [f"xtset id {tim}",
                      f"xtivreg {y} {exog}{te} ({endog} = {instr}){vce}".replace("  ", " ")
                      + meth.get(est, ""),
                      f"estimates store m_{k}",
                      "capture which xtivreg2", "if _rc ssc install xtivreg2, replace",
                      "capture which ivreg2", "if _rc ssc install ivreg2, replace",
                      "capture which ranktest", "if _rc ssc install ranktest, replace",
                      f"capture noisily xtivreg2 {y} {exog} ({endog} = {instr}), fe cluster(id) first "
                      "// Kleibergen-Paap weak-IV statistics (drops singleton groups)"]
            return lines
        if est.startswith("fuller"):
            a = est.replace("fuller", "") or "1"
            vce2 = {"robust": " robust", "clustered": " cluster(id)", "unadjusted": ""}.get(cov, " robust")
            lines += ["capture which ivreg2", "if _rc ssc install ivreg2, replace",
                      "capture which ranktest", "if _rc ssc install ranktest, replace",
                      f"ivreg2 {y} {exog} ({endog} = {instr}), fuller({a}){vce2} first".replace("  ", " "),
                      f"estimates store m_{k}"]
            return lines
        if est == "gmm":
            wm = {"clustered": "wmatrix(cluster id)", "kernel": "wmatrix(hac nwest)"}.get(cov, "wmatrix(robust)")
            vce = (vce + " " + wm) if vce else f", {wm}"
        lines.append(f"ivregress {est} {y} {exog} ({endog} = {instr}){vce}".replace("  ", " "))
        lines.append(f"estimates store m_{k}")
        lines += ["estat firststage", "estat endogenous"]
        if len(spec["instr"]) > len(spec["endog"]):
            lines.append("estat overid")
        if cov != "kernel":
            vce2 = {"robust": " robust", "clustered": " cluster(id)", "unadjusted": ""}[cov]
            lines += ["* Cragg-Donald and Kleibergen-Paap weak-instrument statistics with Stock-Yogo values:",
                      "capture which ivreg2", "if _rc ssc install ivreg2, replace",
                      "capture which ranktest", "if _rc ssc install ranktest, replace",
                      f"ivreg2 {y} {exog} ({endog} = {instr}),{vce2} first".replace("  ", " ")
                      .replace(", first", ", first")]

    elif k == "quantile":
        y, xs = n(spec["y"]), " ".join(n(x) for x in spec["xs"])
        for q in spec["qs"]:
            tag = str(q).replace("0.", "").replace(".", "")
            lines.append(f"qreg {y} {xs}, quantile({q}) vce(robust)")
            lines.append(f"estimates store m_q{tag}")
        lines.append("* Coefficients match; s.e. use a kernel density estimate that can differ "
                     "slightly from statsmodels' default (Epanechnikov, Hall-Sheather).")

    elif k == "did":
        y = n(spec["y"])
        ctrl = " ".join(n(x) for x in spec["controls"])
        lines.append(f"xtset id {tim}")
        if spec["method"] == "twfe":
            lines.append(f"xtreg {y} D {ctrl} i.{tim}, fe vce(cluster id)".replace("  ", " "))
            lines.append(f"estimates store m_{k}")
            ev = spec.get("events") or []
            if ev:
                pre = [e for e in ev if e.startswith("ev_m")]
                lines.append("* Event study (period -1 is the reference)")
                lines.append(f"xtreg {y} {' '.join(ev)} {ctrl} i.{tim}, fe vce(cluster id)"
                             .replace("  ", " "))
                lines.append("estimates store m_event")
                if pre:
                    lines.append(f"test {' '.join(pre)}   // joint test of pre-treatment effects")
        else:
            lines.append(f"regress {y} i.treated##i.post {ctrl}, vce(cluster id)".replace("  ", " "))
            lines.append(f"estimates store m_{k}")

    elif k == "ardl":
        y = n(spec["y"])
        order = spec["order"]
        p = order["p"]
        lines += ["generate long obs = _n", "tsset obs"]
        rhs = [f"L(1/{p}).{y}"] + [f"L(0/{order[x]}).{n(x)}" if order[x] > 0 else n(x)
                                   for x in spec["xs"]]
        tr = spec["trend"]
        if tr == "ct":
            lines.append("generate trend = _n")
            rhs.append("trend")
        lines.append(f"regress {y} {' '.join(rhs)}" + (", noconstant" if tr == "n" else ""))
        lines.append(f"estimates store m_{k}")
        lags = " ".join(str(v) for v in [p, *[order[x] for x in spec["xs"]]])
        case = spec.get("case", 3)
        opt = {1: " noconstant", 2: " restricted", 3: "", 4: " trendvar(trend) restricted",
               5: " trendvar(trend)"}.get(case, "")
        lines += ["* Bounds test (Kripfganz & Schneider's ardl package)",
                  "capture which ardl", "if _rc ssc install ardl, replace",
                  f"ardl {y} {' '.join(n(x) for x in spec['xs'])}, lags({lags}) ec{opt}",
                  "estat ectest"]

    elif k == "var":
        cols = " ".join(n(c) for c in spec["cols"])
        p, tr = spec["lag"], spec["trend"]
        lines += ["generate long obs = _n", "tsset obs"]
        extra = ""
        if tr == "ct":
            lines.append("generate trend = _n")
            extra = " exog(trend)"
        elif tr == "n":
            extra = " noconstant"
        lines.append(f"var {cols}, lags(1/{p}){extra}")
        lines.append(f"estimates store m_{k}")
        lines += ["vargranger", "varstable",
                  f"irf create econlab, step({spec['steps']}) set(output/var_irf, replace)",
                  "irf table oirf, noci", f"irf table fevd, noci"]

    elif k == "arima":
        y = n(spec["y"])
        p_, d_, q_ = spec["order"]
        lines += ["generate long obs = _n", "tsset obs"]
        nc = " noconstant" if spec["trend"] == "n" else ""
        lines.append(f"arima {y}, arima({p_},{d_},{q_}){nc}")
        lines.append("* With d = 1 the constant is the drift, as in EconLab's 'with drift'.")
        lines.append("* Stata reports sigma (the s.d. of the shocks); EconLab reports sigma2, "
                     "its square.")
        lines.append(f"estimates store m_{k}")
        h = spec["steps"]
        z = round(0.5 + float(spec.get("level", 0.95)) / 2, 6)
        lines += ["local last = _N", f"tsappend, add({h})",
                  f"predict forecast, y dynamic(`=`last'+1')",
                  f"predict mse, mse dynamic(`=`last'+1')",
                  f"generate lower = forecast - invnormal({z})*sqrt(mse)",
                  f"generate upper = forecast + invnormal({z})*sqrt(mse)",
                  "list obs forecast lower upper if obs > `last'"]
    elif k in X.STATA:
        lines += X.STATA[k](spec, n, ent, tim)
    return lines


def stata_script(entries: list[dict], labels: dict, rq: dict | None = None) -> str:
    today = dt.date.today().isoformat()
    head = [
        f"* Replication do-file generated by EconLab on {today}",
    ]
    if rq:
        head.append(f"* Research question: {rq.get('question', '')}")
    head += [
        "* Run from the replication folder:  cd \"path/to/replication\"  then  do analysis.do",
        "* Each model reads its exact estimation sample from data/models/.",
        "* Built-in commands are used where possible; community packages (reghdfe, xtscc,",
        "* ardl, estout) are installed from SSC only when a model needs them.",
        "",
        "version 16",
        "clear all",
        "set more off",
        'capture mkdir "output"',
        'capture log close',
        'log using "output/stata_log.txt", text replace',
        "",
    ]
    body, stores = [], []
    for e in entries:
        body.append("* " + "-" * 78)
        body.append(f"* {e['title']}")
        body.append("* " + "-" * 78)
        body += stata_block(e["spec"], e["names"], labels)
        body.append("")
    stores = sorted({w.split()[-1] for ln in body for w in [ln] if ln.startswith("estimates store")})
    tail = [
        "* " + "-" * 78,
        "* All coefficients and standard errors in one file",
        "* " + "-" * 78,
        "tempname h",
        'postfile `h\' str32 model str80 term double coef double se using "output/stata_coefficients", replace',
        f"foreach m in {' '.join(stores)} {{",
        "    quietly estimates restore `m'",
        "    matrix b = e(b)",
        "    matrix V = e(V)",
        "    local terms : colfullnames b",
        "    local i = 1",
        "    foreach t of local terms {",
        "        post `h' (\"`m'\") (\"`t'\") (b[1,`i']) (sqrt(V[`i',`i']))",
        "        local ++i",
        "    }",
        "}",
        "postclose `h'",
        "preserve",
        'use "output/stata_coefficients", clear',
        'export delimited using "output/stata_coefficients.csv", replace',
        "restore",
        "",
        "* Regression table (needs estout: ssc install estout)",
        "capture which esttab",
        "if _rc == 0 {",
        f"    esttab {' '.join(s for s in stores if not s.startswith('m_q') and s not in ('m_var', 'm_arima'))}"
        ' using "output/table_stata.rtf", se star(* 0.10 ** 0.05 *** 0.01) label replace',
        "}",
        "",
        "log close",
    ]
    return "\n".join(head + body + tail) + "\n"


# --- R -------------------------------------------------------------------------------------

R_PACKAGES = {"ols": ["sandwich", "lmtest"], "panel": ["fixest", "plm", "lmtest", "sandwich"],
              "iv": ["ivreg", "sandwich", "lmtest", "fixest"], "quantile": ["quantreg"],
              "did": ["fixest"], "ardl": ["ARDL", "sandwich", "lmtest"], "var": ["vars"],
              "arima": ["forecast"], **X.R_PACKAGES}


def r_block(spec: dict, names: dict, labels: dict) -> list[str]:
    k = spec["kind"]
    n = lambda c: names.get(c, c)
    lines = [f'd <- read.csv("data/models/{k}.csv")']
    labs = _labels(names, labels)
    if labs:
        lines.append("# Variables: " + "; ".join(f"{v} = {lab}" for v, lab in labs.items())[:400])
    lines += _ref_lines(spec, names, "#")
    ent = n(spec["entity"]) if spec.get("entity") else None
    tim = n(spec["time"]) if spec.get("time") else None

    if k == "ols":
        rhs = " + ".join(n(x) for x in spec["xs"])
        f = f"{n(spec['y'])} ~ {rhs}" + ("" if spec.get("constant", True) else " - 1")
        cov = spec["cov"]
        lines.append(f"m_ols <- lm({f}, data = d)")
        vc = {"HC1": 'vcovHC(m_ols, type = "HC1")', "HC3": 'vcovHC(m_ols, type = "HC3")',
              "nonrobust": "vcov(m_ols)",
              "cluster": f'vcovCL(m_ols, cluster = ~{ent}, type = "HC1")',
              "HAC": f"NeweyWest(m_ols, lag = {_hac_lag(spec)}, prewhite = FALSE, adjust = FALSE)"}[cov]
        lines += [f"ct_ols <- coeftest(m_ols, vcov = {vc})", "print(ct_ols)",
                  'save_coefs("ols", ct_ols)']

    elif k == "panel":
        rhs = " + ".join(n(x) for x in spec["xs"])
        y, m, cov = n(spec["y"]), spec["model"], spec["cov"]
        if m in ("fe", "twfe", "te", "pooled"):
            fe = {"fe": f" | {ent}", "twfe": f" | {ent} + {tim}", "te": f" | {tim}", "pooled": ""}[m]
            vc = {"clustered": f"~{ent}", "twoway": f"~{ent} + {tim}", "robust": '"hetero"',
                  "unadjusted": '"iid"', "kernel": '"DK"'}[cov]
            pid = f", panel.id = ~{ent} + {tim}" if cov == "kernel" else ""
            lines.append(f"m_panel <- feols({y} ~ {rhs}{fe}, data = d, vcov = {vc}{pid})")
            lines += ["summary(m_panel)",
                      'save_coefs("panel", coeftable(m_panel))',
                      "# fixest applies small-sample corrections that linearmodels does not by "
                      "default, so s.e. differ slightly. Coefficients match."]
        else:
            model = {"re": "random", "between": "between", "fd": "fd"}[m]
            f = f"{y} ~ {rhs}" + (" - 1" if m == "fd" else "")
            lines.append(f'm_panel <- plm({f}, data = d, index = c("{ent}", "{tim}"), model = "{model}")')
            vc = 'vcovHC(m_panel, cluster = "group")' if cov in ("clustered", "twoway", "robust") \
                else "vcov(m_panel)"
            lines += [f"ct_panel <- coeftest(m_panel, vcov = {vc})", "print(ct_panel)",
                      'save_coefs("panel", ct_panel)']

    elif k == "iv":
        y = n(spec["y"])
        exog = [n(x) for x in spec["exog"]]
        endog = [n(x) for x in spec["endog"]]
        instr = [n(x) for x in spec["instr"]]
        f = f"{y} ~ {' + '.join(exog + endog)} | {' + '.join(exog + instr)}"
        if spec.get("fe"):
            te = f" + {tim}" if spec.get("time_effects") else ""
            lines += [f"m_iv <- feols({y} ~ {' + '.join(exog) or '1'} | {ent}{te} | "
                      f"{' + '.join(endog)} ~ {' + '.join(instr)}, data = d, cluster = ~{ent})",
                      "summary(m_iv, stage = 1:2)",
                      "print(fitstat(m_iv, ~ ivf + ivwald + kpr))  # first-stage F, KP rk",
                      'save_coefs("iv", coeftable(m_iv))']
            return lines
        if spec.get("estimator", "2sls") != "2sls":
            lines.append(f"# EconLab estimated this model by {spec['estimator'].upper()}; ivreg() below "
                         "is 2SLS, so coefficients can differ slightly.")
        lines.append(f"m_iv <- ivreg({f}, data = d)")
        vc = {"robust": 'vcovHC(m_iv, type = "HC0")', "unadjusted": "vcov(m_iv)",
              "clustered": f"vcovCL(m_iv, cluster = ~{ent}, type = \"HC0\")",
              "kernel": "NeweyWest(m_iv, prewhite = FALSE)"}[spec["cov"]]
        lines += [f"print(summary(m_iv, vcov. = {vc}, diagnostics = TRUE))",
                  f'save_coefs("iv", coeftest(m_iv, vcov = {vc}))']

    elif k == "quantile":
        rhs = " + ".join(n(x) for x in spec["xs"])
        taus = ", ".join(str(q) for q in spec["qs"])
        lines += [f"m_quantile <- rq({n(spec['y'])} ~ {rhs}, tau = c({taus}), data = d)",
                  's_quantile <- summary(m_quantile, se = "ker")', "print(s_quantile)",
                  "for (s in s_quantile) save_coefs(paste0(\"quantile_\", s$tau), s$coefficients)",
                  "# Coefficients match; kernel s.e. can differ slightly from statsmodels' defaults."]

    elif k == "did":
        y = n(spec["y"])
        ctrl = "".join(f" + {n(x)}" for x in spec["controls"])
        if spec["method"] == "twfe":
            lines += [f"m_did <- feols({y} ~ D{ctrl} | {ent} + {tim}, data = d, cluster = ~{ent})",
                      "summary(m_did)", 'save_coefs("did", coeftable(m_did))']
            ev = spec.get("events") or []
            if ev:
                lines += ["# Event study (period -1 is the reference)",
                          f"m_event <- feols({y} ~ {' + '.join(ev)}{ctrl} | {ent} + {tim}, data = d, "
                          f"cluster = ~{ent})",
                          "summary(m_event)", 'save_coefs("event", coeftable(m_event))']
                if any(e.startswith("ev_m") for e in ev):
                    lines.append('print(wald(m_event, keep = "^ev_m"))  # joint test of pre-trends')
        else:
            lines += [f"m_did <- feols({y} ~ treated * post{ctrl}, data = d, cluster = ~{ent})",
                      "summary(m_did)", 'save_coefs("did", coeftable(m_did))']

    elif k == "ardl":
        y = n(spec["y"])
        xs = [n(x) for x in spec["xs"]]
        order = [spec["order"]["p"]] + [spec["order"][x] for x in spec["xs"]]
        tr = spec["trend"]
        f = f"{y} ~ {' + '.join(xs)}" + (f" + trend({y})" if tr == "ct" else "") + \
            (" - 1" if tr == "n" else "")
        lines += [f"m_ardl <- ardl({f}, data = d, order = c({', '.join(map(str, order))}))",
                  "summary(m_ardl)", 'save_coefs("ardl", coeftest(m_ardl))',
                  f"print(bounds_f_test(m_ardl, case = {spec.get('case', 3)}))",
                  "print(multipliers(m_ardl))  # long-run effects"]

    elif k == "var":
        cols = ", ".join(f'"{n(c)}"' for c in spec["cols"])
        typ = {"c": "const", "ct": "both", "n": "none"}[spec["trend"]]
        h = spec["steps"]
        lines += [f"m_var <- VAR(d[, c({cols})], p = {spec['lag']}, type = \"{typ}\")",
                  "summary(m_var)",
                  f"for (v in c({cols})) print(causality(m_var, cause = v)$Granger)",
                  "print(roots(m_var))  # all below 1 = stable",
                  f"irf_var <- irf(m_var, ortho = TRUE, n.ahead = {h}, boot = TRUE)",
                  "plot(irf_var)",
                  f"print(fevd(m_var, n.ahead = {h}))"]

    elif k == "arima":
        p_, d_, q_ = spec["order"]
        tr = spec["trend"]
        lines += [f"y <- ts(d${n(spec['y'])})",
                  f"m_arima <- Arima(y, order = c({p_}, {d_}, {q_}), "
                  f"include.mean = {'TRUE' if tr == 'c' else 'FALSE'}, "
                  f"include.drift = {'TRUE' if tr == 't' else 'FALSE'})",
                  "summary(m_arima)", 'save_coefs("arima", coeftest(m_arima))',
                  f"fc <- forecast(m_arima, h = {spec['steps']}, level = {round(spec['level'] * 100)})",
                  "print(fc)", "plot(fc)"]
    elif k in X.R:
        lines += X.R[k](spec, n, ent, tim)
    return lines


def r_script(entries: list[dict], labels: dict, rq: dict | None = None) -> str:
    pkgs = sorted({p for e in entries for p in R_PACKAGES.get(e["spec"]["kind"], [])} | {"lmtest"})
    today = dt.date.today().isoformat()
    head = [f"# Replication script (R) generated by EconLab on {today}"]
    if rq:
        head.append(f"# Research question: {rq.get('question', '')}")
    head += [
        "# Run from the replication folder:  setwd(\"path/to/replication\"); source(\"analysis.R\")",
        "# Each model reads its exact estimation sample from data/models/.",
        "",
        f"pkgs <- c({', '.join(repr(p).replace(chr(39), chr(34)) for p in pkgs)})",
        "missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]",
        "if (length(missing)) install.packages(missing)",
        "invisible(lapply(pkgs, library, character.only = TRUE))",
        'dir.create("output", showWarnings = FALSE)',
        "",
        "coefs_all <- list()",
        "save_coefs <- function(name, tab) {",
        "  tab <- as.matrix(tab)",
        "  coefs_all[[name]] <<- data.frame(model = name, term = rownames(tab),",
        "                                   coef = tab[, 1], se = tab[, 2], row.names = NULL)",
        "}",
        "",
    ]
    body = []
    for e in entries:
        body += ["# " + "-" * 78, f"# {e['title']}", "# " + "-" * 78]
        body += r_block(e["spec"], e["names"], labels)
        body.append("")
    tail = ['write.csv(do.call(rbind, coefs_all), "output/r_coefficients.csv", row.names = FALSE)',
            'cat("Done. Coefficients are in output/r_coefficients.csv\\n")']
    return "\n".join(head + body + tail) + "\n"


# --- putting it together -------------------------------------------------------------------

def build(models_run: dict, labels: dict, rq: dict | None = None) -> tuple[dict, list[str]]:
    """Files for the package: analysis.do, analysis.R and data/models/*.csv."""
    files, entries, skipped = {}, [], []
    for kind, m in models_run.items():
        if m.get("spec") is None or m.get("data") is None:
            skipped.append(m["title"])
            continue
        spec = dict(m["spec"], kind=kind)
        d, names = model_data(spec, m["data"])
        files[f"data/models/{kind}.csv"] = d.to_csv(index=False, float_format=None)
        entries.append({"title": m["title"], "spec": spec, "names": names})
    if entries:
        files["analysis.do"] = stata_script(entries, labels, rq)
        files["analysis.R"] = r_script(entries, labels, rq)
    return files, skipped


def reference(kind: str, out) -> dict:
    """Python estimates to print next to the Stata/R code, for checking."""
    try:
        if kind == "quantile":
            t = out.tables[min(out.tables, key=lambda q: abs(q - 0.5))]
        elif kind == "did":
            t = out.table
        elif kind in ("var", "synth", "vecm"):
            return {}
        elif kind == "pardl":
            t = out.long_run
        elif hasattr(out, "table"):
            t = out.table
        else:
            return {}
        return {str(i): (float(r["Coefficient"]), float(r["Std. error"])) for i, r in t.iterrows()
                if np.isfinite(r["Coefficient"])}
    except Exception:
        return {}
