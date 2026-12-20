"""A methodology section drafted from what was actually done in EconLab.

Every sentence is built from a recorded decision: the data source and preparation steps,
the estimation samples, the models and their settings, the diagnostic and credibility
checks, and the robustness checks. Nothing is invented, so the draft is a faithful record
that a writer (or Claude, see econlab.ai) can then polish.

    decisions(...)  the decision log: what was chosen, and why
    draft(...)      the methodology section in Markdown, with the references it cites
    facts(...)      the same record as plain data (for an AI to write from)

No Streamlit here.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pandas as pd

from econlab import advisor
from econlab.interpret import _join, _name, num, plural

# key -> (in-text citation, full reference, APA style)
REFS: dict[str, tuple[str, str]] = {
    "white_1980": ("White, 1980", "White, H. (1980). A heteroskedasticity-consistent covariance "
                   "matrix estimator and a direct test for heteroskedasticity. Econometrica, 48(4), "
                   "817–838."),
    "mackinnon_white_1985": ("MacKinnon & White, 1985", "MacKinnon, J. G., & White, H. (1985). "
                             "Some heteroskedasticity-consistent covariance matrix estimators with "
                             "improved finite sample properties. Journal of Econometrics, 29(3), "
                             "305–325."),
    "newey_west_1987": ("Newey & West, 1987", "Newey, W. K., & West, K. D. (1987). A simple, "
                        "positive semi-definite, heteroskedasticity and autocorrelation consistent "
                        "covariance matrix. Econometrica, 55(3), 703–708."),
    "cameron_miller_2015": ("Cameron & Miller, 2015", "Cameron, A. C., & Miller, D. L. (2015). A "
                            "practitioner's guide to cluster-robust inference. Journal of Human "
                            "Resources, 50(2), 317–372."),
    "cgm_2011": ("Cameron, Gelbach & Miller, 2011", "Cameron, A. C., Gelbach, J. B., & Miller, D. "
                 "L. (2011). Robust inference with multiway clustering. Journal of Business & "
                 "Economic Statistics, 29(2), 238–249."),
    "driscoll_kraay_1998": ("Driscoll & Kraay, 1998", "Driscoll, J. C., & Kraay, A. C. (1998). "
                            "Consistent covariance matrix estimation with spatially dependent panel "
                            "data. Review of Economics and Statistics, 80(4), 549–560."),
    "breusch_pagan_1979": ("Breusch & Pagan, 1979", "Breusch, T. S., & Pagan, A. R. (1979). A "
                           "simple test for heteroscedasticity and random coefficient variation. "
                           "Econometrica, 47(5), 1287–1294."),
    "breusch_pagan_1980": ("Breusch & Pagan, 1980", "Breusch, T. S., & Pagan, A. R. (1980). The "
                           "Lagrange multiplier test and its applications to model specification in "
                           "econometrics. Review of Economic Studies, 47(1), 239–253."),
    "ramsey_1969": ("Ramsey, 1969", "Ramsey, J. B. (1969). Tests for specification errors in "
                    "classical linear least-squares regression analysis. Journal of the Royal "
                    "Statistical Society: Series B, 31(2), 350–371."),
    "jarque_bera_1980": ("Jarque & Bera, 1980", "Jarque, C. M., & Bera, A. K. (1980). Efficient "
                         "tests for normality, homoscedasticity and serial independence of "
                         "regression residuals. Economics Letters, 6(3), 255–259."),
    "durbin_watson_1950": ("Durbin & Watson, 1950", "Durbin, J., & Watson, G. S. (1950). Testing "
                           "for serial correlation in least squares regression: I. Biometrika, "
                           "37(3/4), 409–428."),
    "breusch_1978": ("Breusch, 1978", "Breusch, T. S. (1978). Testing for autocorrelation in "
                     "dynamic linear models. Australian Economic Papers, 17(31), 334–355."),
    "ljung_box_1978": ("Ljung & Box, 1978", "Ljung, G. M., & Box, G. E. P. (1978). On a measure "
                       "of lack of fit in time series models. Biometrika, 65(2), 297–303."),
    "wooldridge_2010": ("Wooldridge, 2010", "Wooldridge, J. M. (2010). Econometric analysis of "
                        "cross section and panel data (2nd ed.). MIT Press."),
    "pesaran_cd": ("Pesaran, 2021", "Pesaran, M. H. (2021). General diagnostic tests for "
                   "cross-sectional dependence in panels. Empirical Economics, 60(1), 13–50."),
    "hausman_1978": ("Hausman, 1978", "Hausman, J. A. (1978). Specification tests in "
                     "econometrics. Econometrica, 46(6), 1251–1271."),
    "baltagi_2021": ("Baltagi, 2021", "Baltagi, B. H. (2021). Econometric analysis of panel data "
                     "(6th ed.). Springer."),
    "anderson_rubin_1949": ("Anderson & Rubin, 1949", "Anderson, T. W., & Rubin, H. (1949). "
                            "Estimation of the parameters of a single equation in a complete system "
                            "of stochastic equations. Annals of Mathematical Statistics, 20(1), "
                            "46–63."),
    "hansen_1982": ("Hansen, 1982", "Hansen, L. P. (1982). Large sample properties of generalized "
                    "method of moments estimators. Econometrica, 50(4), 1029–1054."),
    "sargan_1958": ("Sargan, 1958", "Sargan, J. D. (1958). The estimation of economic "
                    "relationships using instrumental variables. Econometrica, 26(3), 393–415."),
    "stock_yogo_2005": ("Stock & Yogo, 2005", "Stock, J. H., & Yogo, M. (2005). Testing for weak "
                        "instruments in linear IV regression. In D. W. K. Andrews & J. H. Stock "
                        "(Eds.), Identification and inference for econometric models (pp. 80–108). "
                        "Cambridge University Press."),
    "dickey_fuller_1979": ("Dickey & Fuller, 1979", "Dickey, D. A., & Fuller, W. A. (1979). "
                           "Distribution of the estimators for autoregressive time series with a "
                           "unit root. Journal of the American Statistical Association, 74(366a), "
                           "427–431."),
    "kpss_1992": ("Kwiatkowski et al., 1992", "Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., "
                  "& Shin, Y. (1992). Testing the null hypothesis of stationarity against the "
                  "alternative of a unit root. Journal of Econometrics, 54(1–3), 159–178."),
    "zivot_andrews_1992": ("Zivot & Andrews, 1992", "Zivot, E., & Andrews, D. W. K. (1992). "
                           "Further evidence on the great crash, the oil-price shock, and the "
                           "unit-root hypothesis. Journal of Business & Economic Statistics, 10(3), "
                           "251–270."),
    "maddala_wu_1999": ("Maddala & Wu, 1999", "Maddala, G. S., & Wu, S. (1999). A comparative "
                        "study of unit root tests with panel data and a new simple test. Oxford "
                        "Bulletin of Economics and Statistics, 61(S1), 631–652."),
    "pss_2001": ("Pesaran, Shin & Smith, 2001", "Pesaran, M. H., Shin, Y., & Smith, R. J. (2001). "
                 "Bounds testing approaches to the analysis of level relationships. Journal of "
                 "Applied Econometrics, 16(3), 289–326."),
    "johansen_1991": ("Johansen, 1991", "Johansen, S. (1991). Estimation and hypothesis testing of "
                      "cointegration vectors in Gaussian vector autoregressive models. "
                      "Econometrica, 59(6), 1551–1580."),
    "granger_1969": ("Granger, 1969", "Granger, C. W. J. (1969). Investigating causal relations by "
                     "econometric models and cross-spectral methods. Econometrica, 37(3), "
                     "424–438."),
    "sims_1980": ("Sims, 1980", "Sims, C. A. (1980). Macroeconomics and reality. Econometrica, "
                  "48(1), 1–48."),
    "box_jenkins_1970": ("Box & Jenkins, 1970", "Box, G. E. P., & Jenkins, G. M. (1970). Time "
                         "series analysis: Forecasting and control. Holden-Day."),
    "koenker_bassett_1978": ("Koenker & Bassett, 1978", "Koenker, R., & Bassett, G. (1978). "
                             "Regression quantiles. Econometrica, 46(1), 33–50."),
    "angrist_pischke_2009": ("Angrist & Pischke, 2009", "Angrist, J. D., & Pischke, J.-S. (2009). "
                             "Mostly harmless econometrics: An empiricist's companion. Princeton "
                             "University Press."),
    "goodman_bacon_2021": ("Goodman-Bacon, 2021", "Goodman-Bacon, A. (2021). "
                           "Difference-in-differences with variation in treatment timing. Journal "
                           "of Econometrics, 225(2), 254–277."),
    "roth_2023": ("Roth et al., 2023", "Roth, J., Sant'Anna, P. H. C., Bilinski, A., & Poe, J. "
                  "(2023). What's trending in difference-in-differences? A synthesis of the recent "
                  "econometrics literature. Journal of Econometrics, 235(2), 2218–2244."),
    "brown_durbin_evans_1975": ("Brown, Durbin & Evans, 1975", "Brown, R. L., Durbin, J., & "
                                "Evans, J. M. (1975). Techniques for testing the constancy of "
                                "regression relationships over time. Journal of the Royal "
                                "Statistical Society: Series B, 37(2), 149–192."),
    "statsmodels": ("Seabold & Perktold, 2010", "Seabold, S., & Perktold, J. (2010). Statsmodels: "
                    "Econometric and statistical modeling with Python. Proceedings of the 9th "
                    "Python in Science Conference, 92–96."),
    "linearmodels": ("Sheppard, 2024", "Sheppard, K. (2024). linearmodels: Linear models for "
                     "panel data, instrumental variables and asset pricing in Python [Computer "
                     "software]. https://github.com/bashtage/linearmodels"),
}


def _data_refs(today: _dt.date) -> dict[str, tuple[str, str]]:
    y, d = today.year, f"{today:%B} {today.day}, {today.year}"
    return {
        "wdi": (f"World Bank, {y}", f"World Bank. ({y}). World Development Indicators [Data set]. "
                f"Retrieved {d}, from https://databank.worldbank.org/source/world-development-indicators"),
        "imf": (f"IMF, {y}", f"International Monetary Fund. ({y}). IMF DataMapper / World Economic "
                f"Outlook database [Data set]. Retrieved {d}, from https://www.imf.org/external/datamapper"),
        "fred": (f"Federal Reserve Bank of St. Louis, {y}", "Federal Reserve Bank of St. Louis. "
                 f"({y}). FRED, Federal Reserve Economic Data [Data set]. Retrieved {d}, from "
                 "https://fred.stlouisfed.org/"),
    }


class _Cites:
    """Collects the references a text uses, in order of first use."""

    def __init__(self, today: _dt.date | None = None):
        self.refs = {**REFS, **_data_refs(today or _dt.date.today())}
        self.used: list[str] = []

    def __call__(self, *keys: str, paren: bool = True) -> str:
        out = []
        for k in keys:
            if k in self.refs:
                if k not in self.used:
                    self.used.append(k)
                out.append(self.refs[k][0])
        if not out:
            return ""
        return f"({'; '.join(out)})" if paren else "; ".join(out)

    def references(self) -> list[str]:
        return sorted(self.refs[k][1] for k in self.used)


# --- the facts --------------------------------------------------------------------------

COV_WORDS = {
    # ols: models.COV_TYPES, panel: models.PANEL_COV, iv: advanced.IV_COV
    "HC1": ("heteroskedasticity-robust (HC1) standard errors", ["white_1980"]),
    "robust": ("heteroskedasticity-robust standard errors", ["white_1980"]),
    "HC3": ("heteroskedasticity-robust standard errors with the HC3 small-sample correction",
            ["mackinnon_white_1985"]),
    "HAC": ("heteroskedasticity- and autocorrelation-consistent (Newey-West) standard errors",
            ["newey_west_1987"]),
    "cluster": ("standard errors clustered by {unit}", ["cameron_miller_2015"]),
    "clustered": ("standard errors clustered by {unit}", ["cameron_miller_2015"]),
    "twoway": ("standard errors clustered by {unit} and by period", ["cgm_2011"]),
    "kernel": ("Driscoll-Kraay standard errors, robust to cross-sectional dependence, "
               "heteroskedasticity and autocorrelation", ["driscoll_kraay_1998"]),
    "nonrobust": ("classical standard errors, which assume homoskedastic, independent errors", []),
    "unadjusted": ("classical standard errors, which assume homoskedastic, independent errors", []),
}
IV_KERNEL = ("heteroskedasticity- and autocorrelation-consistent (Newey-West) standard errors",
             ["newey_west_1987"])

PANEL_WORDS = {
    "fe": "a fixed-effects (within) estimator with {unit} effects",
    "twfe": "a two-way fixed-effects estimator with {unit} and period effects",
    "re": "a random-effects (GLS) estimator",
    "pooled": "pooled OLS",
    "te": "a period fixed-effects estimator",
    "between": "the between estimator (regression on {unit} means)",
    "fd": "a first-difference estimator",
}
PANEL_EQ = {
    "fe": r"y_{it} = \alpha_i + \beta' x_{it} + \varepsilon_{it}",
    "twfe": r"y_{it} = \alpha_i + \lambda_t + \beta' x_{it} + \varepsilon_{it}",
    "re": r"y_{it} = \alpha + \beta' x_{it} + u_i + \varepsilon_{it}",
    "pooled": r"y_{it} = \alpha + \beta' x_{it} + \varepsilon_{it}",
    "te": r"y_{it} = \lambda_t + \beta' x_{it} + \varepsilon_{it}",
    "between": r"\bar{y}_{i} = \alpha + \beta' \bar{x}_{i} + \bar{\varepsilon}_{i}",
    "fd": r"\Delta y_{it} = \beta' \Delta x_{it} + \Delta\varepsilon_{it}",
}
ARDL_CASES = {1: "no intercept and no trend", 2: "a restricted intercept and no trend",
              3: "an unrestricted intercept and no trend",
              4: "an unrestricted intercept and a restricted trend",
              5: "an unrestricted intercept and an unrestricted trend"}
VAR_TREND = {"n": "no deterministic terms", "c": "a constant", "ct": "a constant and a linear trend",
             "ctt": "a constant, a linear and a quadratic trend"}
ORDER = ["ols", "panel", "iv", "quantile", "did", "ardl", "var", "arima"]


def _sample(entry: dict, unit_word: str) -> str:
    """'15 countries, 1990–2023 (465 observations)' from the stored estimation sample."""
    d, spec = entry.get("data"), entry.get("spec") or {}
    n = spec.get("nobs")
    parts = []
    if isinstance(d, pd.DataFrame) and len(d):
        ent, t = spec.get("entity"), spec.get("time")
        if ent and ent in d.columns and d[ent].nunique() > 1:
            parts.append(f"{d[ent].nunique()} {plural(unit_word)}")
        if t and t in d.columns:
            lo, hi = d[t].min(), d[t].max()
            parts.append(f"{advisor._fmt_t(lo)}–{advisor._fmt_t(hi)}")
        n = n or len(d)
    s = ", ".join(parts)
    if n:
        s += (" (" if s else "") + f"{int(n):,} observations" + (")" if s else "")
    return s


def _cov(kind: str, cov: str | None, unit: str, cite: _Cites) -> str:
    if not cov:
        return ""
    words, keys = (IV_KERNEL if kind == "iv" and cov == "kernel" else
                   COV_WORDS.get(cov, (f"{cov} standard errors", [])))
    return words.format(unit=unit) + (" " + cite(*keys) if keys else "")


def _names(cols, labels) -> str:
    return _join([_name(c, labels) for c in cols or []])


def model_paragraph(entry: dict, labels: dict, prof: advisor.Profile, cite: _Cites,
                    rq: dict | None = None) -> tuple[str, list[str]]:
    """What was estimated and how, in academic prose; and the reasons the model fits."""
    k, spec = entry["kind"], entry.get("spec") or {}
    u = prof.unit_word
    y = _name(spec.get("y", ""), labels)
    sample = _sample(entry, u)
    on = f" The estimation sample covers {sample}." if sample else ""
    eq = ""
    if k == "ols":
        txt = (f"We estimate the relationship between {y} and {_names(spec.get('xs'), labels)} by "
               f"ordinary least squares, with {_cov(k, spec.get('cov'), u, cite)}"
               + ("" if spec.get("constant", True) else ", without a constant") + ".")
        eq = r"y_{i} = \alpha + \beta' x_{i} + \varepsilon_{i}"
    elif k == "panel":
        m = spec.get("model", "fe")
        txt = (f"Exploiting the panel structure, we regress {y} on {_names(spec.get('xs'), labels)} "
               f"using {PANEL_WORDS.get(m, m).format(unit=u)} {cite('wooldridge_2010', 'baltagi_2021')}, "
               f"with {_cov(k, spec.get('cov'), u, cite)}.")
        if m in ("fe", "twfe"):
            txt += (f" The {u} effects absorb every characteristic of a {u} that does not change "
                    "over time, so the coefficients are identified from changes within "
                    f"{plural(u)}" + (", and the period effects remove shocks common to all "
                                      f"{plural(u)}." if m == "twfe" else "."))
        eq = PANEL_EQ.get(m, "")
    elif k == "iv":
        est = spec.get("estimator", "2sls")
        est_w = {"2sls": "two-stage least squares (2SLS)",
                 "liml": "limited-information maximum likelihood (LIML)",
                 "gmm": "efficient two-step GMM"}.get(est, est)
        txt = (f"To address the endogeneity of {_names(spec.get('endog'), labels)}, we estimate the "
               f"effect on {y} by {est_w}"
               + (" " + cite("hansen_1982") if est == "gmm" else "")
               + f", instrumenting with {_names(spec.get('instr'), labels)}"
               + (f" and controlling for {_names(spec.get('exog'), labels)}" if spec.get("exog") else "")
               + f". Inference uses {_cov(k, spec.get('cov'), u, cite)}. Instrument strength is "
               f"judged by the first-stage F statistic {cite('stock_yogo_2005')}, and we report the "
               f"Anderson-Rubin test, which remains valid with weak instruments "
               f"{cite('anderson_rubin_1949')}.")
        if len(spec.get("instr") or []) > len(spec.get("endog") or []):
            txt += (" With more instruments than endogenous regressors, the overidentifying "
                    f"restrictions are tested {cite('sargan_1958', 'hansen_1982')}.")
        eq = r"y_{i} = \beta x_{i} + \gamma' w_{i} + \varepsilon_{i}, \quad x_{i} = \pi' z_{i} + \delta' w_{i} + v_{i}"
    elif k == "quantile":
        qs = ", ".join(f"{q:g}" for q in spec.get("qs", []))
        txt = (f"To see whether the relationship differs across the distribution of {y}, we "
               f"estimate quantile regressions {cite('koenker_bassett_1978')} at the quantiles {qs}, "
               f"with {_names(spec.get('xs'), labels)} as regressors, and compare them with OLS.")
        eq = r"Q_{\tau}(y_{i} \mid x_{i}) = \alpha_{\tau} + \beta_{\tau}' x_{i}"
    elif k == "did":
        m = spec.get("method", "twfe")
        tr = spec.get("treated")
        start = spec.get("start")
        who = ""
        if isinstance(tr, (list, tuple)) and tr:
            who = f" The treated group consists of {len(tr)} {plural(u) if len(tr) != 1 else u}"
            who += (f", with treatment beginning in {advisor._fmt_t(start)}." if start is not None else ".")
        elif spec.get("tcol"):
            who = f" Treatment is defined by {_name(spec['tcol'], labels)}."
        txt = ("We estimate the effect of the treatment on "
               f"{y} by difference-in-differences {cite('angrist_pischke_2009')}, using "
               + ("the canonical 2×2 specification with treated, post and treated × post terms"
                  if m == "classic" else f"a two-way fixed-effects specification with {u} and "
                                         "period effects")
               + (f" and controls for {_names(spec.get('controls'), labels)}" if spec.get("controls")
                  else "")
               + f", with standard errors clustered by {u} {cite('cameron_miller_2015')}." + who
               + f" An event study over ±{spec.get('window', 5)} periods tests for parallel pre-trends "
               f"{cite('roth_2023')}.")
        eq = r"y_{it} = \alpha_i + \lambda_t + \delta D_{it} + \gamma' w_{it} + \varepsilon_{it}"
        if any(v.treatment and v.treatment["staggered"] for v in prof.variables.values()):
            txt += (" Because treatment timing is staggered, two-way fixed-effects estimates may be "
                    f"biased when effects vary across adoption cohorts {cite('goodman_bacon_2021')}; "
                    "the event-study estimates are therefore reported alongside.")
    elif k == "ardl":
        order = spec.get("order") or {}
        p = order.get("p")
        qs = [str(v) for kk, v in order.items() if kk != "p"]
        lab = f"ARDL({', '.join([str(p)] + qs)})" if p is not None else "ARDL"
        ic = (spec.get("ic") or "").upper()
        txt = (f"We model {y} with an autoregressive distributed lag model {cite('pss_2001')}, "
               f"with {_names(spec.get('xs'), labels)} as regressors. The lag structure, "
               f"{lab}, was selected by the {ic or 'information'} criterion"
               + (f" from a maximum of {spec['maxlag']} lags" if spec.get("maxlag") else "")
               + f". The bounds test for a long-run relationship uses case {spec.get('case', 3)} "
               f"({ARDL_CASES.get(spec.get('case', 3), '')}); short-run dynamics and the speed of "
               "adjustment come from the error-correction form, and parameter stability is checked "
               f"with CUSUM and CUSUM-of-squares plots {cite('brown_durbin_evans_1975')}.")
        eq = (r"\Delta y_t = c + \pi_y y_{t-1} + \pi_x' x_{t-1} + \sum_{j=1}^{p-1} \phi_j \Delta "
              r"y_{t-j} + \sum_{j=0}^{q-1} \theta_j' \Delta x_{t-j} + \varepsilon_t")
    elif k == "var":
        cols = spec.get("cols", [])
        ic = (spec.get("ic") or "").upper()
        txt = (f"To study the joint dynamics of {_names(cols, labels)}, we estimate a vector "
               f"autoregression {cite('sims_1980')} with {spec.get('lag', '?')} lag(s)"
               + (f" chosen by the {ic} criterion" if ic else "")
               + f" and {VAR_TREND.get(spec.get('trend', 'c'), 'a constant')}. We test Granger "
               f"causality {cite('granger_1969')}, trace orthogonalized impulse responses and "
               "forecast-error variance decompositions, and check stability (all roots of the "
               "companion matrix inside the unit circle) and residual autocorrelation.")
        eq = r"z_t = c + A_1 z_{t-1} + \dots + A_p z_{t-p} + u_t"
    elif k == "arima":
        o = spec.get("order", [])
        txt = (f"We forecast {y} with an ARIMA({', '.join(str(v) for v in o)}) model "
               f"{cite('box_jenkins_1970')}, {spec.get('steps', '?')} periods ahead with "
               f"{int(round(100 * spec.get('level', 0.95)))}% prediction intervals; the residuals "
               f"are checked for remaining autocorrelation {cite('ljung_box_1978')}.")
        eq = r"\phi(L)(1-L)^d y_t = c + \theta(L)\varepsilon_t"
    else:
        txt = f"We estimate {entry.get('title', k)}."
    txt += on
    rec = advisor.fit_for(k, prof, _model_rq(spec, rq))
    why = [_academic(w) for w in (rec.why if rec else [])]
    return txt + (f"\n\n$$ {eq} $$" if eq else ""), why


def _title(t: str) -> str:
    """A model title without column codes: 'OLS: GDP growth [NY.GDP...]' -> 'OLS: GDP growth'."""
    import re
    return re.sub(r" \[[^\]]+\]", "", t or "")


def _academic(s: str) -> str:
    """The advisor's reasons, which talk to the user, as text for a paper."""
    import re
    s = re.sub(r" \((choose|set|pick)[^)]*\)", "", s)
    for a, b in (("Your data are", "The data are"), ("your data", "the data"),
                 ("Your variables are", "The variables are"), ("your variables", "the variables"),
                 ("you can estimate it", "it can be estimated"), ("Your ", "The "),
                 ("your ", "the "), ("It is designed for", "The method is designed for")):
        s = s.replace(a, b)
    return s


def _model_rq(spec: dict, rq: dict | None) -> dict | None:
    """The research question as it applies to this model's own variables."""
    xs = list(spec.get("xs") or spec.get("endog") or spec.get("cols") or [])
    y = spec.get("y") or (xs[0] if xs else None)
    x = (rq or {}).get("x") if (rq or {}).get("x") in xs else next((c for c in xs if c != y), None)
    if spec.get("tcol"):
        x = spec["tcol"]
    return {"type": (rq or {}).get("type"), "y": y, "x": x}


def _check_sentences(r: dict) -> list[str]:
    """The diagnostic findings recorded by the credibility checker, as sentences."""
    out = []
    for c in r.get("checks", []):
        if c.area == "Transparency":
            continue
        if c.status in ("fail", "warn") or c.area in ("Identification", "Specification"):
            d = c.detail.rstrip(".")
            out.append(f"*{c.name.rstrip('?')}.* {d}.")
    return out


def _robust_sentence(r: dict) -> str:
    rb = r.get("robustness")
    if rb is None or len(rb) == 0:
        return ""
    alt = rb.iloc[1:]
    ok = int(alt["Result holds?"].eq("Yes").sum())
    names = [s for s in alt["Specification"].tolist()]
    bad = alt.loc[alt["Result holds?"].ne("Yes"), "Specification"].tolist()
    s = (f"The key coefficient keeps its sign and significance in {ok} of {len(alt)} alternative "
         f"specifications ({_join([n.lower() if n[:1].isupper() and not n[:2].isupper() else n for n in names])}).")
    if bad:
        s += " It does not survive: " + _join(bad) + "."
    return s


def decisions(ds, rq: dict | None, prof: advisor.Profile, models_run: dict,
              cred: dict | None = None) -> pd.DataFrame:
    """The decision log: every analytical choice, and the reason for it."""
    labels = ds.labels
    u = prof.unit_word
    rows = []

    def add(stage, decision, why):
        rows.append({"Stage": stage, "Decision": decision, "Justification": why})

    if rq:
        add("Question", f"{advisor.STRUCTURES.get(prof.structure)}; question type: "
                        f"{rq.get('type')}; outcome: {_name(rq['y'], labels)}"
                        + (f"; key variable: {_name(rq['x'], labels)}" if rq.get("x") else ""),
            "Stated on the Research question page"
            + (" before estimation." if not _late(rq) else " (after some models had been run)."))
    src = (ds.origin or {}).get("source") or ds.source
    add("Data", f"Source: {src}", "Loaded on the Get data page; the download is reproduced by the "
                                  "replication script.")
    for note in getattr(ds, "notes", []) or []:
        add("Data", note, "Recorded data-preparation step.")
    add("Data", prof.summary(), "Detected from the data's unit and time columns.")
    for k in ORDER:
        e = models_run.get(k)
        if not e:
            continue
        spec = e.get("spec") or {}
        rec = advisor.fit_for(k, prof, _model_rq(spec, rq))
        why = _academic(rec.why[0]) if rec and rec.why else ""
        e = {**e, "title": _title(e["title"])}
        add("Model", e["title"], why or "Chosen by the researcher.")
        cov = spec.get("cov")
        if cov:
            words = _cov(k, cov, u, _Cites())
            reason = {
                "cluster": f"Errors may be correlated within a {u} over time.",
                "clustered": f"Errors may be correlated within a {u} over time.",
                "twoway": f"Errors may be correlated within a {u} and within a period.",
                "kernel": "Common shocks can make errors correlated across units."
                          if k == "panel" else "Errors may be autocorrelated.",
                "HAC": "Time-series errors are often autocorrelated.",
                "HC1": "The error variance may differ across observations.",
                "robust": "The error variance may differ across observations.",
                "HC3": "Heteroskedasticity, with a small-sample correction.",
            }.get(cov, "Assumes homoskedastic, independent errors: consider robust errors.")
            add("Inference", f"{e['title']}: {words}", reason)
        for key, what in (("ic", "Lag selection criterion"), ("case", "Bounds-test case"),
                          ("lag", "Lag order"), ("window", "Event window"), ("qs", "Quantiles"),
                          ("estimator", "IV estimator"), ("order", "Model order")):
            if spec.get(key) not in (None, "", [], {}):
                v = spec[key]
                if key == "order" and isinstance(v, dict):
                    v = ", ".join(f"{kk}={vv}" for kk, vv in v.items())
                elif isinstance(v, (list, tuple)):
                    v = ", ".join(str(x) for x in v)
                add("Specification", f"{e['title']}: {what} = {v}", "Set on the model page.")
        r = (cred or {}).get(k)
        if r:
            add("Credibility", f"{e['title']}: {r['score']}/100 ({r['grade']})",
                f"{sum(c.status == 'fail' for c in r['checks'])} problem(s), "
                f"{sum(c.status == 'warn' for c in r['checks'])} warning(s) in the credibility check.")
            if r.get("robustness") is not None:
                add("Robustness", f"{e['title']}: alternative specifications", _robust_sentence(r))
    return pd.DataFrame(rows)


def _provider(source: str) -> str | None:
    """'wdi' / 'imf' / 'fred' from a source string (by how it starts, not what it mentions:
    World Bank metadata name the IMF as an original source)."""
    s = source.strip().lower()
    if s.startswith(("world bank", "world development", "wdi")):
        return "wdi"
    if s.startswith(("imf", "international monetary")):
        return "imf"
    if s.startswith(("fred", "federal reserve")):
        return "fred"
    return None


def _lower_first(s: str) -> str:
    """Lower-case the first letter unless the first word is an acronym (GDP, FDI)."""
    w = s.split(" ", 1)[0]
    return s if (len(w) > 1 and w[:2].isupper()) else s[:1].lower() + s[1:]


def _late(rq: dict | None) -> bool:
    return bool(rq and rq.get("late"))


def draft(ds, rq: dict | None, prof: advisor.Profile, models_run: dict, cred: dict | None = None,
          today: _dt.date | None = None) -> tuple[str, list[str]]:
    """The methodology section (Markdown) and its reference list."""
    cite = _Cites(today)
    labels = ds.labels
    cred = cred or {}
    u, U = prof.unit_word, plural(prof.unit_word)
    md = ["## Data and methodology", ""]

    # Research question
    if rq:
        from econlab.research import hypotheses
        h0, h1 = hypotheses(rq, labels)
        md += ["### Research question and hypotheses", "",
               f"This study asks: *{rq.get('question', '').strip()}*"
               + (f" The analysis covers {rq['context'].strip().rstrip('.')}." if rq.get("context") else ""),
               "",
               f"We test the null hypothesis that {_lower_first(h0).rstrip('.')} against the "
               f"alternative that {_lower_first(h1).rstrip('.')}. All tests use the 5% "
               "significance level.", ""]

    # Data
    md += ["### Data", ""]
    used = []
    for e in models_run.values():
        s = e.get("spec") or {}
        used += [s.get("y")] + list(s.get("xs") or []) + list(s.get("endog") or []) + \
            list(s.get("instr") or []) + list(s.get("exog") or []) + list(s.get("controls") or []) + \
            list(s.get("cols") or [])
    used = [c for c in dict.fromkeys(used) if c and c in ds.df.columns]
    srcs = {(ds.meta.get(c) or {}).get("source", "") for c in used} | {
        (ds.origin or {}).get("source") or ds.source}
    srcs = {s for s in srcs if s}
    keys, other = [], []
    for s in sorted(srcs):
        k = _provider(s)
        if k and k not in keys:
            keys.append(k)
        elif not k and s not in other:
            other.append(s)
    src_txt = "The data come from " + _join(
        [{"wdi": "the World Bank's World Development Indicators",
          "imf": "the IMF's DataMapper (World Economic Outlook) database",
          "fred": "FRED, the Federal Reserve Bank of St. Louis economic database"}[k] + " " + cite(k)
         for k in keys] + other) + "."
    md += [src_txt + f" The dataset is {prof.sentence()}.", ""]
    if prof.structure == "panel" and not prof.balanced:
        md += [f"The panel is unbalanced: {prof.coverage:.0%} of the possible {u}-period "
               "observations are present, and each model uses the observations with complete data "
               "on its variables.", ""]
    notes = getattr(ds, "notes", []) or []
    if notes:
        md += ["The data were prepared in the following steps, all of which are reproduced by the "
               "replication script:", ""] + [f"{i}. {n}" for i, n in enumerate(notes, 1)] + [""]
    if used:
        md += ["**Variables.**", "", "| Variable | Description | Unit | Source |", "|---|---|---|---|"]
        for c in used:
            m = ds.meta.get(c) or {}
            desc = (m.get("description") or "").replace("|", "/").replace("\n", " ")
            if len(desc) > 220:
                desc = desc[:217].rsplit(" ", 1)[0] + "…"
            src = (m.get("source") or "").split(" (original source")[0].replace("|", "/")
            md.append(f"| {_name(c, labels)} | {desc} | {m.get('unit', '')} | {src} |")
        md.append("")

    # Pre-estimation: order of integration
    tested = [prof.var(c) for c in used if prof.var(c) and prof.var(c).order != "?"]
    if tested and prof.structure in ("panel", "time_series"):
        by = {}
        for v in tested:
            by.setdefault(v.order, []).append(v.label)
        how = ("augmented Dickey-Fuller tests " + cite("dickey_fuller_1979")
               + (", combined across " + U + " with the Fisher method " + cite("maddala_wu_1999")
                  if prof.structure == "panel" else ""))
        md += ["### Stationarity", "",
               f"A screen of each variable's order of integration with {how} classifies "
               + "; ".join(f"{_join(vs)} as {o}" for o, vs in sorted(by.items())) + "."
               + (" Because the variables are a mix of I(0) and I(1), and none is I(2), the ARDL "
                  "bounds approach is appropriate for long-run analysis." if {"I(0)", "I(1)"} <= set(by)
                  and "I(2)" not in by else "")
               + (" Regressions in levels between I(1) variables risk being spurious unless the "
                  "variables are cointegrated." if set(by) == {"I(1)"} else ""), ""]

    # Models
    if models_run:
        md += ["### Estimation strategy", ""]
        for k in ORDER:
            e = models_run.get(k)
            if not e:
                continue
            txt, why = model_paragraph(e, labels, prof, cite, rq)
            md += [f"**{_title(e['title'])}.** " + txt, ""]
            if why:
                md += ["*Why this model:* " + " ".join(why), ""]
    else:
        md += ["*No models have been estimated yet. Estimate a model and come back: the strategy "
               "section is written from the models you run.*", ""]

    # Diagnostics and robustness
    diag = []
    for k in ORDER:
        r = cred.get(k)
        if not r:
            continue
        sents = _check_sentences(r)
        rob = _robust_sentence(r)
        if sents or rob:
            diag.append(f"**{_title(r['title'])}.** " + " ".join(sents) + (" " + rob if rob else ""))
    if diag:
        refs_d = cite("breusch_pagan_1979", "ramsey_1969", "breusch_1978")
        md += ["### Diagnostics and robustness", "",
               f"Each model was checked with standard diagnostic tests {refs_d} and a credibility "
               "checklist covering the data, identification, specification and inference. The "
               "main findings are:", ""] + [x for d in diag for x in (d, "")]

    # Software
    md += ["### Software", "",
           "All estimates were produced in EconLab, which uses statsmodels "
           f"{cite('statsmodels')} and linearmodels {cite('linearmodels')} in Python. A replication "
           "package (data download, every preparation step and every model, in Python, Stata and R) "
           "reproduces the results.", ""]
    return "\n".join(md), cite.references()


def facts(ds, rq: dict | None, prof: advisor.Profile, models_run: dict,
          cred: dict | None = None) -> dict:
    """The analysis record as plain data: what an AI writer may use, and nothing else."""
    labels = ds.labels
    out = {
        "research_question": ({k: rq.get(k) for k in ("question", "type", "expected", "context")}
                              | {"y": _name(rq.get("y"), labels) if rq.get("y") else None,
                                 "x": _name(rq.get("x"), labels) if rq.get("x") else None}
                              if rq else None),
        "data": {"source": (ds.origin or {}).get("source") or ds.source,
                 "structure": prof.summary(), "preparation_steps": list(getattr(ds, "notes", []) or []),
                 "findings": [f.replace("**", "") for f in prof.findings]},
        "models": [],
    }
    for k in ORDER:
        e = models_run.get(k)
        if not e:
            continue
        spec = {kk: v for kk, v in (e.get("spec") or {}).items() if kk not in ("ref",)}
        m = {"title": _title(e["title"]), "kind": k, "settings": _jsonable(spec),
             "sample": _sample(e, prof.unit_word)}
        r = (cred or {}).get(k)
        if r:
            m["credibility"] = {"score": r["score"], "grade": r["grade"],
                                "checks": [{"area": c.area, "check": c.name, "status": c.status,
                                            "finding": c.detail} for c in r["checks"]]}
            if r.get("answer"):
                m["answer_to_question"] = {k2: r["answer"].get(k2) for k2 in ("headline", "detail")}
            if r.get("robustness") is not None:
                m["robustness"] = _robust_sentence(r)
        out["models"].append(m)
    return out


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v.date())
    return v


def to_docx(markdown: str, references: list[str]) -> bytes:
    """A Word version of the draft (headings, paragraphs, lists, the variable table)."""
    import io
    import re

    from docx import Document

    doc = Document()
    table_rows: list[list[str]] = []

    def flush_table():
        if not table_rows:
            return
        rows = [r for r in table_rows if not set("".join(r)) <= set("-: ")]
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Light Grid Accent 1"
        for i, r in enumerate(rows):
            for j, cell in enumerate(r):
                t.cell(i, j).text = cell
        table_rows.clear()

    def para(text, style=None):
        p = doc.add_paragraph(style=style)
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if part.startswith("**") and part.endswith("**"):
                p.add_run(part[2:-2]).bold = True
            elif part.startswith("*") and part.endswith("*") and len(part) > 1:
                p.add_run(part[1:-1]).italic = True
            else:
                p.add_run(part)

    for line in markdown.splitlines():
        s = line.strip()
        if s.startswith("|"):
            table_rows.append([c.strip() for c in s.strip("|").split("|")])
            continue
        flush_table()
        if not s:
            continue
        if s.startswith("## "):
            doc.add_heading(s[3:], level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:], level=2)
        elif s.startswith("$$"):
            p = doc.add_paragraph()
            p.add_run(s.strip("$ ").strip()).italic = True
        elif re.match(r"^\d+\. ", s):
            para(re.sub(r"^\d+\. ", "", s), "List Number")
        elif s.startswith("- "):
            para(s[2:], "List Bullet")
        else:
            para(s)
    flush_table()
    if references:
        doc.add_heading("References", level=1)
        for r in references:
            doc.add_paragraph(r)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
