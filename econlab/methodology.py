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
    "arellano_bond_1991": ("Arellano & Bond, 1991", "Arellano, M., & Bond, S. (1991). Some tests of "
                           "specification for panel data: Monte Carlo evidence and an application "
                           "to employment equations. Review of Economic Studies, 58(2), 277–297."),
    "blundell_bond_1998": ("Blundell & Bond, 1998", "Blundell, R., & Bond, S. (1998). Initial "
                           "conditions and moment restrictions in dynamic panel data models. "
                           "Journal of Econometrics, 87(1), 115–143."),
    "windmeijer_2005": ("Windmeijer, 2005", "Windmeijer, F. (2005). A finite sample correction for "
                        "the variance of linear efficient two-step GMM estimators. Journal of "
                        "Econometrics, 126(1), 25–51."),
    "roodman_2009": ("Roodman, 2009", "Roodman, D. (2009). How to do xtabond2: An introduction to "
                     "difference and system GMM in Stata. Stata Journal, 9(1), 86–136."),
    "nickell_1981": ("Nickell, 1981", "Nickell, S. (1981). Biases in dynamic models with fixed "
                     "effects. Econometrica, 49(6), 1417–1426."),
    "pss_1999": ("Pesaran et al., 1999", "Pesaran, M. H., Shin, Y., & Smith, R. P. (1999). Pooled "
                 "mean group estimation of dynamic heterogeneous panels. Journal of the American "
                 "Statistical Association, 94(446), 621–634."),
    "pesaran_smith_1995": ("Pesaran & Smith, 1995", "Pesaran, M. H., & Smith, R. (1995). Estimating "
                           "long-run relationships from dynamic heterogeneous panels. Journal of "
                           "Econometrics, 68(1), 79–113."),
    "kleibergen_paap_2006": ("Kleibergen & Paap, 2006", "Kleibergen, F., & Paap, R. (2006). "
                             "Generalized reduced rank tests using the singular value "
                             "decomposition. Journal of Econometrics, 133(1), 97–126."),
    "nardo_2008": ("Nardo et al., 2008", "Nardo, M., Saisana, M., Saltelli, A., Tarantola, S., "
                   "Hoffman, A., & Giovannini, E. (2008). Handbook on Constructing Composite "
                   "Indicators: Methodology and User Guide. OECD Publishing, Paris."),
    "nicoletti_2000": ("Nicoletti et al., 2000", "Nicoletti, G., Scarpetta, S., & Boylaud, O. "
                       "(2000). Summary indicators of product market regulation with an "
                       "extension to employment protection legislation. OECD Economics "
                       "Department Working Papers, No. 226."),
    "jolliffe_2002": ("Jolliffe, 2002", "Jolliffe, I. T. (2002). Principal Component Analysis "
                      "(2nd ed.). Springer, New York."),
    "cronbach_1951": ("Cronbach, 1951", "Cronbach, L. J. (1951). Coefficient alpha and the "
                      "internal structure of tests. Psychometrika, 16(3), 297–334."),
    "kaiser_1974": ("Kaiser, 1974", "Kaiser, H. F. (1974). An index of factorial simplicity. "
                    "Psychometrika, 39(1), 31–36."),
    "bartlett_1950": ("Bartlett, 1950", "Bartlett, M. S. (1950). Tests of significance in "
                      "factor analysis. British Journal of Psychology, Statistical Section, "
                      "3(2), 77–85."),
    "shannon_1948": ("Shannon, 1948", "Shannon, C. E. (1948). A mathematical theory of "
                     "communication. Bell System Technical Journal, 27(3), 379–423."),
    "fuller_1977": ("Fuller, 1977", "Fuller, W. A. (1977). Some properties of a modification of "
                    "the limited information estimator. Econometrica, 45(4), 939–953."),
    "cct_2014": ("Calonico et al., 2014", "Calonico, S., Cattaneo, M. D., & Titiunik, R. (2014). "
                 "Robust nonparametric confidence intervals for regression-discontinuity designs. "
                 "Econometrica, 82(6), 2295–2326."),
    "cattaneo_jansson_ma_2020": ("Cattaneo et al., 2020", "Cattaneo, M. D., Jansson, M., & Ma, X. "
                                 "(2020). Simple local polynomial density estimators. Journal of "
                                 "the American Statistical Association, 115(531), 1449–1455."),
    "mccrary_2008": ("McCrary, 2008", "McCrary, J. (2008). Manipulation of the running variable in "
                     "the regression discontinuity design: A density test. Journal of "
                     "Econometrics, 142(2), 698–714."),
    "cattaneo_idrobo_titiunik_2020": ("Cattaneo et al., 2020b", "Cattaneo, M. D., Idrobo, N., & "
                                      "Titiunik, R. (2020). A practical introduction to regression "
                                      "discontinuity designs: Foundations. Cambridge University "
                                      "Press."),
    "abadie_2010": ("Abadie et al., 2010", "Abadie, A., Diamond, A., & Hainmueller, J. (2010). "
                    "Synthetic control methods for comparative case studies: Estimating the effect "
                    "of California's tobacco control program. Journal of the American Statistical "
                    "Association, 105(490), 493–505."),
    "abadie_2021": ("Abadie, 2021", "Abadie, A. (2021). Using synthetic controls: Feasibility, data "
                    "requirements, and methodological aspects. Journal of Economic Literature, "
                    "59(2), 391–425."),
    "callaway_santanna_2021": ("Callaway & Sant'Anna, 2021", "Callaway, B., & Sant'Anna, P. H. C. "
                               "(2021). Difference-in-differences with multiple time periods. "
                               "Journal of Econometrics, 225(2), 200–230."),
    "sun_abraham_2021": ("Sun & Abraham, 2021", "Sun, L., & Abraham, S. (2021). Estimating dynamic "
                         "treatment effects in event studies with heterogeneous treatment "
                         "effects. Journal of Econometrics, 225(2), 175–199."),
    "engle_granger_1987": ("Engle & Granger, 1987", "Engle, R. F., & Granger, C. W. J. (1987). "
                           "Co-integration and error correction: Representation, estimation, and "
                           "testing. Econometrica, 55(2), 251–276."),
    "gregory_hansen_1996": ("Gregory & Hansen, 1996", "Gregory, A. W., & Hansen, B. E. (1996). "
                            "Residual-based tests for cointegration in models with regime shifts. "
                            "Journal of Econometrics, 70(1), 99–126."),
    "johansen_1995": ("Johansen, 1995", "Johansen, S. (1995). Likelihood-based inference in "
                      "cointegrated vector autoregressive models. Oxford University Press."),
    "cgm_2008": ("Cameron et al., 2008", "Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). "
                 "Bootstrap-based improvements for inference with clustered errors. Review of "
                 "Economics and Statistics, 90(3), 414–427."),
    "mackinnon_webb_2017": ("MacKinnon & Webb, 2017", "MacKinnon, J. G., & Webb, M. D. (2017). Wild "
                            "bootstrap inference for wildly different cluster sizes. Journal of "
                            "Applied Econometrics, 32(2), 233–254."),
    "young_2019": ("Young, 2019", "Young, A. (2019). Channeling Fisher: Randomization tests and the "
                   "statistical insignificance of seemingly significant experimental results. "
                   "Quarterly Journal of Economics, 134(2), 557–598."),
    "efron_tibshirani_1993": ("Efron & Tibshirani, 1993", "Efron, B., & Tibshirani, R. J. (1993). "
                              "An introduction to the bootstrap. Chapman & Hall."),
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
        "oecd": (f"OECD, {y}", f"OECD. ({y}). OECD Data Explorer [Data set]. Retrieved {d}, "
                 "from https://data-explorer.oecd.org/"),
        "bls": (f"U.S. Bureau of Labor Statistics, {y}", "U.S. Bureau of Labor Statistics. "
                f"({y}). BLS Public Data API [Data set]. Retrieved {d}, from https://www.bls.gov/data/"),
        "bea": (f"U.S. Bureau of Economic Analysis, {y}", "U.S. Bureau of Economic Analysis. "
                f"({y}). National Income and Product Accounts and Regional Economic Accounts "
                f"[Data set]. Retrieved {d}, from https://apps.bea.gov/"),
        "census": (f"U.S. Census Bureau, {y}", f"U.S. Census Bureau. ({y}). American Community "
                   f"Survey and County Business Patterns [Data set]. Retrieved {d}, from "
                   "https://data.census.gov/"),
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
ORDER = ["ols", "panel", "dpanel", "iv", "quantile", "did", "staggered", "rdd", "synth", "ardl",
         "pardl", "var", "vecm", "arima"]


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
                 "gmm": "efficient two-step GMM",
                 "fuller1": "Fuller's modified LIML with α = 1 {c}, which is nearly unbiased "
                            "when instruments are weak",
                 "fuller4": "Fuller's modified LIML with α = 4 {c}, which minimises mean "
                            "squared error"}.get(est, est)
        if est.startswith("fuller"):
            est_w = est_w.format(c=cite("fuller_1977"))
        fe_iv = bool(spec.get("fe")) and not est.startswith("fuller") and spec.get("cov") != "kernel"
        txt = (f"To address the endogeneity of {_names(spec.get('endog'), labels)}, we estimate the "
               f"effect on {y} by {est_w}"
               + (" " + cite("hansen_1982") if est == "gmm" else "")
               + (f" on the within-{u} (fixed-effects) transformation"
                  + (", with period dummies" if spec.get("time_effects") else "") if fe_iv else "")
               + f", instrumenting with {_names(spec.get('instr'), labels)}"
               + (f" and controlling for {_names(spec.get('exog'), labels)}" if spec.get("exog") else "")
               + f". Inference uses {_cov(k, spec.get('cov'), u, cite)}. Instrument strength is "
               f"judged by the first-stage F statistic, the Cragg-Donald and Kleibergen-Paap rk "
               f"Wald F statistics compared with the Stock-Yogo critical values "
               f"{cite('stock_yogo_2005', 'kleibergen_paap_2006')}, and we report the "
               f"Anderson-Rubin test, which remains valid with weak instruments "
               f"{cite('anderson_rubin_1949')}.")
        if len(spec.get("instr") or []) > len(spec.get("endog") or []):
            txt += (" With more instruments than endogenous regressors, the overidentifying "
                    f"restrictions are tested {cite('sargan_1958', 'hansen_1982')}.")
        eq = (r"y_{it} = \beta x_{it} + \gamma' w_{it} + \mu_i + \varepsilon_{it}, \quad x_{it} = \pi' z_{it} + \delta' w_{it} + \eta_i + v_{it}"
              if fe_iv else
              r"y_{i} = \beta x_{i} + \gamma' w_{i} + \varepsilon_{i}, \quad x_{i} = \pi' z_{i} + \delta' w_{i} + v_{i}")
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
    elif k in EXTRA_PARAGRAPHS:
        txt, eq = EXTRA_PARAGRAPHS[k](spec, y, labels, u, cite)
    else:
        txt = f"We estimate {entry.get('title', k)}."
    txt += on
    rec = advisor.fit_for(k, prof, _model_rq(spec, rq))
    why = [_academic(w) for w in (rec.why if rec else [])]
    return txt + (f"\n\n$$ {eq} $$" if eq else ""), why


# --- the advanced estimators ---------------------------------------------------------------

def _p_dpanel(spec, y, labels, u, cite):
    sysm = spec.get("method", "system") == "system"
    lags = int(spec.get("lags", 1))
    txt = (f"Because {y} depends on its own past, a fixed-effects regression with a lagged outcome "
           f"is biased when the number of periods is small {cite('nickell_1981')}. We therefore "
           f"estimate a dynamic panel model with {lags} lag{'s' if lags > 1 else ''} of {y} and "
           f"{_names(spec.get('xs'), labels)} by "
           + ("system GMM " + cite("blundell_bond_1998") + ", which combines the equation in first "
              "differences, instrumented with lagged levels, with the equation in levels, "
              "instrumented with lagged differences"
              if sysm else "difference GMM " + cite("arellano_bond_1991") + ", instrumenting the "
              "first-differenced equation with lagged levels")
           + ". " + ("The two-step estimator is used with the finite-sample correction of the "
                     "standard errors of " + cite("windmeijer_2005")
                     if spec.get("steps", "two") == "two" else "The one-step estimator is used with "
                     "standard errors robust to heteroskedasticity and serial correlation within "
                     + plural(u))
           + (". Instruments are collapsed to keep their number below the number of "
              + plural(u) + " " + cite("roodman_2009") if spec.get("collapse", True) else "")
           + (", and period dummies absorb common shocks" if spec.get("time_effects", True) else "")
           + ". Instrument validity is assessed with the Arellano-Bond test for second-order serial "
             "correlation in the differenced errors and the Hansen test of overidentifying "
             "restrictions" + (", with a difference-in-Hansen test for the levels instruments"
                               if sysm else "") + ".")
    eq = r"y_{it} = \rho\, y_{i,t-1} + \beta' x_{it} + \mu_i + \tau_t + \varepsilon_{it}"
    return txt, eq


def _p_pardl(spec, y, labels, u, cite):
    est = spec.get("estimator", "pmg")
    w = {"pmg": "the pooled mean group (PMG) estimator " + cite("pss_1999") + ", which constrains "
                "the long-run coefficients to be equal across " + plural(u) + " while letting the "
                "short-run coefficients, the speed of adjustment and the intercepts differ",
         "mg": "the mean group (MG) estimator " + cite("pesaran_smith_1995") + ", which estimates "
               "the model " + u + " by " + u + " and averages the coefficients",
         "dfe": "dynamic fixed effects (DFE), which pools all coefficients except the " + u
                + " intercepts"}[est]
    txt = (f"We estimate the long-run relationship between {y} and {_names(spec.get('xs'), labels)} "
           f"with an ARDL({', '.join(str(v) for v in [spec.get('p', 1)] + [spec.get('q', 1)] * max(1, len(spec.get('xs') or [])))}) "
           "model in error-correction form, "
           f"using {w}. The choice between PMG, MG and DFE is guided by Hausman tests "
           f"{cite('hausman_1978')} of whether the long-run coefficients are homogeneous; a negative "
           "and significant error-correction coefficient indicates a long-run relationship.")
    eq = (r"\Delta y_{it} = \phi_i (y_{i,t-1} - \theta' x_{it}) + \sum_j \lambda_{ij} \Delta "
          r"y_{i,t-j} + \sum_j \delta_{ij}' \Delta x_{i,t-j} + \mu_i + \varepsilon_{it}")
    return txt, eq


def _p_staggered(spec, y, labels, u, cite):
    m = spec.get("method", "cs")
    ctrl = "never-treated" if spec.get("control", "never") == "never" else "not-yet-treated"
    if m == "sa":
        txt = (f"Because {plural(u)} adopt the treatment at different dates, a two-way fixed-effects "
               f"event study can be contaminated by effects from other periods. We use the "
               f"interaction-weighted estimator of {cite('sun_abraham_2021')}, which estimates "
               f"cohort-specific effects relative to {ctrl} {plural(u)} and averages them with "
               "cohort shares as weights.")
        eq = r"y_{it} = \alpha_i + \lambda_t + \sum_{e} \sum_{\ell \neq -1} \delta_{e,\ell} 1\{E_i = e\} D^{\ell}_{it} + \varepsilon_{it}"
    elif m == "bacon":
        txt = (f"To assess the two-way fixed-effects estimate under staggered adoption, we decompose "
               f"it into its underlying 2×2 comparisons {cite('goodman_bacon_2021')}, showing how much "
               "weight falls on comparisons that use already-treated units as controls.")
        eq = ""
    else:
        txt = (f"Because {plural(u)} adopt the treatment at different dates, we estimate group-time "
               f"average treatment effects with the estimator of {cite('callaway_santanna_2021')}, "
               f"comparing each adoption cohort with {ctrl} {plural(u)}, and aggregate them into an "
               "overall effect and an event-study profile. Standard errors come from a multiplier "
               f"bootstrap clustered by {u}.")
        eq = r"ATT(g,t) = E[Y_t - Y_{g-1} \mid G = g] - E[Y_t - Y_{g-1} \mid C = 1]"
    return txt, eq


def _p_rdd(spec, y, labels, u, cite):
    run = _name(spec.get("run", "the running variable"), labels)
    txt = (f"We estimate the effect on {y} at the cutoff {spec.get('cutoff', 0)} of {run} with a "
           + ("fuzzy " if spec.get("fuzzy") else "sharp ")
           + f"regression discontinuity design: a local polynomial of order {spec.get('p', 1)} with a "
           f"{spec.get('kernel', 'triangular')} kernel on each side of the cutoff, the MSE-optimal "
           f"bandwidth, and robust bias-corrected confidence intervals {cite('cct_2014')}. We test "
           f"for manipulation of {run} with a density test {cite('cattaneo_jansson_ma_2020')} and "
           f"check placebo cutoffs and bandwidth sensitivity {cite('cattaneo_idrobo_titiunik_2020')}.")
    eq = r"\tau = \lim_{x \downarrow c} E[Y \mid X = x] - \lim_{x \uparrow c} E[Y \mid X = x]"
    return txt, eq


def _p_synth(spec, y, labels, u, cite):
    txt = (f"To estimate the effect on {y} in {spec.get('treated', 'the treated ' + u)} from "
           f"{spec.get('start', 'the treatment date')}, we build a synthetic control "
           f"{cite('abadie_2010', 'abadie_2021')}: a weighted average of untreated {plural(u)} "
           f"(non-negative weights summing to one) chosen to reproduce the treated {u}'s "
           "pre-treatment path. The effect is the post-treatment gap between the two. Inference "
           f"uses in-space placebos: the same method applied to every untreated {u}, ranking the "
           "ratio of post- to pre-treatment root mean squared prediction error.")
    eq = r"\hat\tau_t = Y_{1t} - \sum_{j=2}^{J+1} w_j^* Y_{jt}"
    return txt, eq


def _p_vecm(spec, y, labels, u, cite):
    cols = _names(spec.get("cols"), labels)
    r = spec.get("rank", 1)
    txt = (f"Having found cointegration among {cols} with the Johansen trace test "
           f"{cite('johansen_1991')}, we estimate a vector error-correction model with "
           f"{r} cointegrating relation{'s' if r != 1 else ''} and {spec.get('k_ar_diff', 1)} lagged "
           f"difference{'s' if spec.get('k_ar_diff', 1) != 1 else ''} {cite('johansen_1995')}. The "
           "cointegrating vector gives the long-run relationship (normalised on the first "
           "variable), the adjustment coefficients show which variables move back towards it, and "
           "likelihood-ratio tests of weak exogeneity test whether each variable adjusts.")
    eq = r"\Delta y_t = \alpha \beta' y_{t-1} + \sum_{i=1}^{k-1} \Gamma_i \Delta y_{t-i} + \mu + \varepsilon_t"
    return txt, eq


EXTRA_PARAGRAPHS = {"dpanel": _p_dpanel, "pardl": _p_pardl, "staggered": _p_staggered,
                    "rdd": _p_rdd, "synth": _p_synth, "vecm": _p_vecm}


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
    """'wdi' / 'imf' / 'fred' / 'oecd' / 'bls' / 'bea' / 'census' from a source string (by how it starts, not what it mentions:
    World Bank metadata name the IMF as an original source)."""
    s = source.strip().lower()
    if s.startswith(("world bank", "world development", "wdi")):
        return "wdi"
    if s.startswith(("imf", "international monetary")):
        return "imf"
    if s.startswith(("fred", "federal reserve")):
        return "fred"
    if s.startswith("oecd"):
        return "oecd"
    if s.startswith(("bls", "us bureau of labor", "u.s. bureau of labor")):
        return "bls"
    if s.startswith(("bea", "us bureau of economic", "u.s. bureau of economic")):
        return "bea"
    if s.startswith(("us census", "u.s. census", "census")):
        return "census"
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
          "fred": "FRED, the Federal Reserve Bank of St. Louis economic database",
          "oecd": "the OECD Data Explorer",
          "bls": "the U.S. Bureau of Labor Statistics",
          "bea": "the U.S. Bureau of Economic Analysis",
          "census": "the U.S. Census Bureau"}[k] + " " + cite(k)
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
    for c in ds.df.columns:
        m = ds.meta.get(c) or {}
        if m.get("index_spec"):
            from econlab import compindex
            md += [f"**Composite index: {_name(c, labels)}.** "
                   + compindex.describe(m["index_spec"], labels, m.get("index_checks"),
                                        "this index", cite=cite), ""]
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
