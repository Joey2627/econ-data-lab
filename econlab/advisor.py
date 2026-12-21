"""The study-design advisor: what kind of data is this, and which models fit it?

    profile(df, time, entity, labels)   the data structure and what each variable looks like
    recommend(prof, rq)                 EconLab's estimators ranked for the data and the question,
                                        each with the reasons it fits (or does not)
    robustness_plan(kind, prof, ...)    robustness checks worth running for a result
    suggest_questions(prof)             research questions the data can answer
    feasibility(prof, rq, df)           can the data answer this question?

Everything is rule-based and explains itself in plain words, so it works without any
AI service. No Streamlit here.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from econlab.interpret import _join, _name, plural

# --- data profile ---------------------------------------------------------------------

STRUCTURES = {
    "panel": "Panel data",
    "time_series": "Time series",
    "cross_section": "Cross-section",
    "pooled": "Pooled cross-sections",
}

KINDS = {
    "binary": "Binary (0/1)",
    "count": "Count",
    "share": "Share (0 to 1)",
    "percent": "Percent or rate",
    "skewed": "Positive, right-skewed",
    "continuous": "Continuous",
    "constant": "Constant",
}


@dataclass
class VarInfo:
    name: str
    label: str
    kind: str                     # a key of KINDS
    n: int                        # non-missing values
    missing: float                # share missing
    skew: float = np.nan
    within: float = np.nan        # panel: share of the variance within units
    order: str = "?"              # "I(0)", "I(1)", "I(2)" or "?" (not tested / unclear)
    order_note: str = ""
    treatment: dict | None = None  # a 0/1 variable that switches on at some time for some units


@dataclass
class Profile:
    structure: str
    n_obs: int
    n_units: int = 1
    n_periods: int = 1
    start: object = None
    end: object = None
    frequency: str = ""
    balanced: bool = True
    coverage: float = 1.0         # share of the possible unit-period cells present
    gaps: int = 0                 # units with holes inside their time span
    t_median: float = np.nan      # median periods per unit
    entity: str | None = None
    time: str | None = None
    variables: dict[str, VarInfo] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)

    @property
    def unit_word(self) -> str:
        e = (self.entity or "unit").lower()
        return "country" if e in ("country", "iso3", "country_name", "economy") else e

    @property
    def long_panel(self) -> bool:
        return self.structure == "panel" and self.n_periods > self.n_units

    def var(self, v: str | None) -> VarInfo | None:
        return self.variables.get(v) if v else None

    def sentence(self) -> str:
        """'a balanced panel of 12 countries observed annually over 29 years (1995–2023)'."""
        span = (f" ({_fmt_t(self.start)}–{_fmt_t(self.end)})" if self.start is not None else "")
        adv = {"annual": "annually", "quarterly": "quarterly", "monthly": "monthly",
               "weekly": "weekly", "daily": "daily"}.get(self.frequency, "")
        if self.structure == "panel":
            bal = "balanced" if self.balanced else "unbalanced"
            return (f"a {bal} panel of {self.n_units} {plural(self.unit_word)} observed "
                    f"{adv + ' ' if adv else ''}over {self.n_periods} "
                    f"{_period_word(self.frequency, self.n_periods)}{span}")
        if self.structure == "time_series":
            return (f"a single {self.frequency + ' ' if self.frequency else ''}time series of "
                    f"{self.n_periods} {_period_word(self.frequency, self.n_periods)}{span}")
        if self.structure == "pooled":
            return f"pooled cross-sections with {self.n_obs:,} observations{span}"
        return f"a cross-section of {self.n_obs:,} observations"

    def summary(self) -> str:
        """One line: 'Panel data · 15 countries × 34 years (1990–2023), annual, balanced'."""
        s = STRUCTURES[self.structure]
        if self.structure == "panel":
            s += (f" · {self.n_units} {plural(self.unit_word)} × {self.n_periods} "
                  f"{_period_word(self.frequency, self.n_periods)}")
        elif self.structure == "time_series":
            s += f" · {self.n_periods} {_period_word(self.frequency, self.n_periods)}"
        else:
            s += f" · {self.n_obs:,} observations"
        if self.start is not None:
            s += f" ({_fmt_t(self.start)}–{_fmt_t(self.end)})"
        if self.frequency:
            s += f", {self.frequency}"
        if self.structure == "panel":
            s += ", balanced" if self.balanced else f", unbalanced ({self.coverage:.0%} of cells)"
        return s


def _fmt_t(t) -> str:
    if isinstance(t, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(t).strftime("%Y-%m")
    if isinstance(t, (float, np.floating)) and float(t).is_integer():
        return str(int(t))
    return str(t)


def _period_word(freq: str, n: int) -> str:
    w = {"annual": "year", "quarterly": "quarter", "monthly": "month", "weekly": "week",
         "daily": "day"}.get(freq, "period")
    return w if n == 1 else w + "s"


def frequency(t: pd.Series) -> str:
    """annual / quarterly / monthly / weekly / daily / '' from the time column."""
    t = t.dropna()
    if t.empty:
        return ""
    if pd.api.types.is_datetime64_any_dtype(t):
        u = np.sort(t.unique())
        if len(u) < 2:
            return ""
        days = float(np.median(np.diff(u).astype("timedelta64[D]").astype(float)))
        for name, lo, hi in (("daily", 0.5, 1.5), ("weekly", 6, 8), ("monthly", 27, 32),
                             ("quarterly", 85, 95), ("annual", 360, 370)):
            if lo <= days <= hi:
                return name
        return ""
    if pd.api.types.is_numeric_dtype(t):
        u = np.sort(t.unique())
        if np.all(np.mod(u, 1) == 0) and 1700 <= u.min() and u.max() <= 2200:
            return "annual"
    return ""


def _kind(s: pd.Series, label: str, name: str) -> tuple[str, float]:
    v = s.replace([np.inf, -np.inf], np.nan).dropna()
    if v.nunique() <= 1:
        return "constant", np.nan
    skew = float(stats.skew(v)) if len(v) > 2 else np.nan
    if set(np.unique(v)) <= {0, 1}:
        return "binary", skew
    if "%" in label or name.startswith(("pct_", "dlog_")) or "growth" in label.lower() \
            or "rate" in label.lower():
        return "percent", skew
    if v.min() >= 0 and v.max() <= 1:
        return "share", skew
    if np.all(np.mod(v, 1) == 0) and v.min() >= 0 and v.nunique() > 2 and v.max() < 1e4:
        return "count", skew
    if v.min() > 0 and np.isfinite(skew) and skew > 2:
        return "skewed", skew
    return "continuous", skew


def _adf_p(s: np.ndarray) -> float:
    """ADF p-value (constant, one lag): a quick screen, not the full test."""
    if len(s) < 12 or np.nanstd(s) == 0:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(adfuller(s, maxlag=1, autolag=None, regression="c")[1])
        except Exception:
            return np.nan


def _fisher(ps: list[float]) -> float:
    """Maddala-Wu: combine unit-by-unit p-values; H0 = every unit has a unit root."""
    ps = [min(max(p, 1e-12), 1.0) for p in ps if np.isfinite(p)]
    if not ps:
        return np.nan
    return float(stats.chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps)))


def integration_order(df: pd.DataFrame, col: str, time: str | None,
                      entity: str | None = None, max_units: int = 30) -> tuple[str, str]:
    """Screen a variable's order of integration: ('I(0)'|'I(1)'|'I(2)'|'?', how)."""
    if not time:
        return "?", ""
    d = df[[c for c in (entity, time, col) if c]].dropna()
    if entity:
        groups = [g.sort_values(time)[col].to_numpy(float) for _, g in d.groupby(entity)]
        groups = [g for g in groups if len(g) >= 12][:max_units]
        if not groups:
            return "?", "too few periods per unit to test"
        p0 = _fisher([_adf_p(g) for g in groups])
        p1 = _fisher([_adf_p(np.diff(g)) for g in groups])
        how = f"Fisher-ADF screen over {len(groups)} {'unit' if len(groups) == 1 else 'units'}"
    else:
        s = d.sort_values(time)[col].to_numpy(float)
        if len(s) < 15:
            return "?", "too few periods to test"
        p0, p1 = _adf_p(s), _adf_p(np.diff(s))
        how = "ADF screen"
    if not np.isfinite(p0):
        return "?", how
    if p0 < 0.05:
        return "I(0)", how
    if not np.isfinite(p1):
        return "?", how
    # The screen has little power in short samples: call a series I(2) only when even its
    # first difference shows no sign of stationarity.
    return ("I(2)" if p1 > 0.20 else "I(1)"), how


def treatment_pattern(df: pd.DataFrame, col: str, time: str | None,
                      entity: str | None) -> dict | None:
    """A 0/1 variable that is 0 and then switches to 1 for some units (DiD-shaped)."""
    if not (time and entity):
        return None
    d = df[[entity, time, col]].dropna().sort_values([entity, time])
    if d.empty or not set(d[col].unique()) <= {0, 1}:
        return None
    starts, never, always = {}, [], []
    for u, g in d.groupby(entity):
        v = g[col].to_numpy()
        if (np.diff(v) < 0).any():
            return None          # switches off again: not an absorbing treatment
        if v.max() == 0:
            never.append(u)
        elif v.min() == 1:
            always.append(u)
        else:
            starts[u] = g[time].to_numpy()[np.argmax(v == 1)]
    if not starts or not never:
        return None
    first = sorted(set(starts.values()))
    return {"treated": list(starts), "never": never, "always": always, "starts": first,
            "staggered": len(first) > 1}


def profile(df: pd.DataFrame, time: str | None, entity: str | None,
            labels: dict | None = None, variables: list[str] | None = None,
            test_order: bool = True, max_vars: int = 30) -> Profile:
    """Describe the structure of the data and every numeric variable."""
    labels = labels or {}
    ids = [c for c in (entity, time) if c]
    if variables is None:
        variables = [c for c in df.columns if c not in ids and c != "iso3"
                     and pd.api.types.is_numeric_dtype(df[c])]
    n = len(df)
    n_units = int(df[entity].nunique()) if entity else 1
    n_periods = int(df[time].nunique()) if time else 1
    if entity and n_units > 1 and time and n_periods > 1:
        dup = df.duplicated([entity, time]).any()
        structure = "pooled" if dup else ("panel" if n / n_units > 1.2 else "cross_section")
    elif time and (not entity or n_units == 1):
        structure = "time_series" if not df[time].duplicated().any() else "pooled"
    else:
        structure = "cross_section"
    p = Profile(structure=structure, n_obs=n, n_units=n_units, n_periods=n_periods,
                entity=entity, time=time)
    if time and n:
        p.start, p.end = df[time].min(), df[time].max()
        p.frequency = frequency(df[time])
    if structure == "panel":
        per = df.groupby(entity)[time].nunique()
        p.t_median = float(per.median())
        p.coverage = float(len(df.drop_duplicates([entity, time])) / (n_units * n_periods))
        p.balanced = p.coverage >= 0.999
        if p.frequency == "annual":
            span = df.groupby(entity)[time].agg(["min", "max", "nunique"])
            p.gaps = int(((span["max"] - span["min"] + 1) > span["nunique"]).sum())
    elif structure == "time_series":
        p.t_median = float(n_periods)

    for v in variables[:max_vars]:
        s = df[v]
        kind, skew = _kind(s, labels.get(v, v), v)
        info = VarInfo(v, labels.get(v, v), kind, int(s.notna().sum()),
                       float(s.isna().mean()) if n else 0.0, skew)
        if structure == "panel" and kind != "constant":
            d = df[[entity, v]].dropna()
            if len(d) > 2 and d[v].var() > 0:
                info.within = float((d[v] - d.groupby(entity)[v].transform("mean")).var()
                                    / d[v].var())
        if kind == "binary":
            info.treatment = treatment_pattern(df, v, time, entity) if structure == "panel" else None
        elif test_order and structure in ("panel", "time_series") and kind != "constant":
            info.order, info.order_note = integration_order(df, v, time,
                                                            entity if structure == "panel" else None)
        p.variables[v] = info
    p.findings = _findings(p)
    return p


def _findings(p: Profile) -> list[str]:
    f, u = [], p.unit_word
    if p.structure == "panel":
        f.append(f"**Panel data**: {p.n_units} {plural(u)} observed over {p.n_periods} "
                 f"{_period_word(p.frequency, p.n_periods)}"
                 + (f" ({_fmt_t(p.start)}–{_fmt_t(p.end)})" if p.start is not None else "") + ". "
                 + ("Every " + u + " is observed in every period (balanced)." if p.balanced else
                    f"Unbalanced: {p.coverage:.0%} of {u}-period cells are present"
                    + (f", and {p.gaps} {plural(u) if p.gaps != 1 else u} have gaps inside their span."
                       if p.gaps else ".")))
        if p.long_panel:
            f.append(f"**Long panel** (T = {p.n_periods} > N = {p.n_units}): a 'macro panel'. "
                     "Trends and unit roots matter here as in time series, and you can also study "
                     f"one {u} at a time with time-series methods.")
        else:
            f.append(f"**Short panel** (N = {p.n_units} ≥ T = {p.n_periods}): fixed or random "
                     "effects are the natural tools; dynamic and unit-root methods have little "
                     "to work with in so few periods.")
        if p.n_units < 30:
            f.append(f"Only **{p.n_units} {plural(u)}**: standard errors clustered by {u} rely on "
                     "many clusters and become unreliable below about 30. Treat p-values near "
                     "0.05 with care.")
    elif p.structure == "time_series":
        f.append(f"**Single time series**: {p.n_periods} {_period_word(p.frequency, p.n_periods)}"
                 + (f" ({_fmt_t(p.start)}–{_fmt_t(p.end)})" if p.start is not None else "") + ".")
        if p.n_periods < 30:
            f.append(f"**Short series** ({p.n_periods} periods): lag-based models (ARDL, VAR) "
                     "quickly run out of degrees of freedom; keep lags and variables few.")
    elif p.structure == "pooled":
        f.append("**Pooled cross-sections**: the same period appears several times without a "
                 "unit identifier, so units cannot be followed over time. Set the unit column on "
                 "the Get data page if there is one.")
    else:
        f.append(f"**Cross-section**: {p.n_obs:,} observations at a single point in time (or "
                 "without a time column). Regression methods apply; time-series methods do not.")

    vs = list(p.variables.values())
    i1 = [v.label for v in vs if v.order == "I(1)"]
    i2 = [v.label for v in vs if v.order == "I(2)"]
    i0 = [v.label for v in vs if v.order == "I(0)"]
    if i1 or i2:
        f.append("**Non-stationary variables** (unit-root screen): "
                 + _join(i1 + i2)[:400] + ". Regressing one trending series on another in levels "
                 "can produce spurious results; use differences, ARDL/bounds or cointegration "
                 "methods, and confirm on the Unit-root tests page.")
    if i2:
        f.append("**Possibly I(2)**: " + _join(i2) + ". The ARDL bounds test is not valid for "
                 "I(2) variables; consider growth rates instead of levels.")
    if i0 and (i1 or i2):
        f.append("**A mix of I(0) and I(1)** variables: ARDL with the bounds test is built for "
                 "exactly this case.")
    tr = [v for v in vs if v.treatment]
    for v in tr[:2]:
        t = v.treatment
        f.append(f"**Treatment-like variable** '{v.label}': switches from 0 to 1 for "
                 f"{len(t['treated'])} {plural(u)} (from {_join([_fmt_t(s) for s in t['starts'][:4]])}), "
                 f"never for {len(t['never'])}. That is the shape difference-in-differences needs"
                 + ("; with staggered timing, prefer the event-study view." if t["staggered"] else "."))
    sk = [v.label for v in vs if v.kind == "skewed"]
    if sk:
        f.append("**Right-skewed variables**: " + _join(sk[:6]) + ". Logs usually make them "
                 "better behaved and give effects as percentages (Get data → Transform).")
    low = [v.label for v in vs if np.isfinite(v.within) and v.within < 0.05 and v.kind != "constant"]
    if low:
        f.append("**Little variation within units**: " + _join(low[:6]) + ". Fixed effects use "
                 "only within-unit changes, so their effects will be estimated imprecisely.")
    miss = [f"{v.label} ({v.missing:.0%})" for v in vs if v.missing > 0.3]
    if miss:
        f.append("**Many missing values**: " + _join(miss[:6]) + ". Models drop incomplete rows, "
                 "so check which units and years remain (Clean data → Missing values).")
    return f


def variables_frame(p: Profile) -> pd.DataFrame:
    rows = []
    for v in p.variables.values():
        rows.append({"Variable": v.label, "Column": v.name, "Type": KINDS[v.kind],
                     "Observations": v.n, "% missing": 100 * v.missing,
                     "Within-unit variance share": v.within if p.structure == "panel" else np.nan,
                     "Order of integration (screen)": v.order if v.kind != "binary" else "",
                     "Treatment pattern": ("Yes: " + str(len(v.treatment["treated"])) + " treated")
                     if v.treatment else ""})
    d = pd.DataFrame(rows)
    if p.structure != "panel" and not d.empty:
        d = d.drop(columns=["Within-unit variance share", "Treatment pattern"])
    if p.structure == "cross_section" and not d.empty:
        d = d.drop(columns=["Order of integration (screen)"])
    return d


# --- model recommendations ------------------------------------------------------------

PAGES = {
    "ols": ("views/ols.py", "OLS regression"),
    "panel": ("views/panel.py", "Panel data (fixed / random effects)"),
    "iv": ("views/iv.py", "IV / 2SLS"),
    "quantile": ("views/quantile.py", "Quantile regression"),
    "did": ("views/did.py", "Difference-in-differences"),
    "unit_root": ("views/unit_root.py", "Unit-root tests"),
    "ardl": ("views/ardl.py", "ARDL and bounds test"),
    "var": ("views/var.py", "VAR and Granger causality"),
    "arima": ("views/arima.py", "ARIMA forecasting"),
    "dpanel": ("views/dpanel.py", "Dynamic panel GMM (Arellano-Bond / Blundell-Bond)"),
    "pardl": ("views/pardl.py", "Panel ARDL (PMG / MG / DFE)"),
    "staggered": ("views/staggered.py", "Staggered DiD and event studies"),
    "rdd": ("views/rdd.py", "Regression discontinuity"),
    "synth": ("views/synth.py", "Synthetic control"),
    "vecm": ("views/vecm.py", "Cointegration and VECM"),
}

# How well each method answers each kind of question, before looking at the data.
RELEVANCE = {
    "effect": {"ols": 65, "panel": 72, "quantile": 50, "iv": 45, "did": 25, "unit_root": 30,
               "ardl": 45, "var": 30, "arima": 5, "dpanel": 50, "pardl": 45, "staggered": 20,
               "rdd": 15, "synth": 15, "vecm": 30},
    "causal": {"ols": 30, "panel": 55, "quantile": 25, "iv": 72, "did": 75, "unit_root": 25,
               "ardl": 25, "var": 25, "arima": 0, "dpanel": 45, "pardl": 20, "staggered": 70,
               "rdd": 45, "synth": 60, "vecm": 20},
    "longrun": {"ols": 25, "panel": 35, "quantile": 10, "iv": 15, "did": 5, "unit_root": 60,
                "ardl": 82, "var": 65, "arima": 10, "dpanel": 45, "pardl": 70, "staggered": 5,
                "rdd": 0, "synth": 5, "vecm": 78},
    "dynamic": {"ols": 20, "panel": 30, "quantile": 10, "iv": 15, "did": 10, "unit_root": 60,
                "ardl": 68, "var": 82, "arima": 25, "dpanel": 72, "pardl": 60, "staggered": 25,
                "rdd": 0, "synth": 10, "vecm": 72},
    "forecast": {"ols": 15, "panel": 10, "quantile": 10, "iv": 5, "did": 5, "unit_root": 60,
                 "ardl": 35, "var": 68, "arima": 82, "dpanel": 10, "pardl": 15, "staggered": 0,
                 "rdd": 0, "synth": 5, "vecm": 60},
    None: {"ols": 55, "panel": 55, "quantile": 40, "iv": 35, "did": 35, "unit_root": 50,
           "ardl": 50, "var": 45, "arima": 40, "dpanel": 35, "pardl": 35, "staggered": 25,
           "rdd": 15, "synth": 25, "vecm": 35},
}

WHAT = {
    "ols": "the average relationship between y and each x, holding the others fixed",
    "panel": "within-unit relationships, removing everything constant about each unit "
             "(fixed effects) or modelling it as random (random effects)",
    "iv": "the causal effect of an endogenous x, using an instrument that moves x but affects y "
          "only through x",
    "quantile": "how the effect of x differs across the distribution of y (bottom, median, top)",
    "did": "the effect of a policy or shock, comparing treated and untreated units before and after",
    "unit_root": "whether each series is stationary, which decides the right time-series model",
    "ardl": "short- and long-run effects, with a bounds test for a long-run relationship",
    "var": "how several series feed back into each other: Granger causality, impulse responses",
    "arima": "a forecast of y from its own past",
    "dpanel": "effects in a dynamic panel (y depends on its own past), instrumenting the lagged "
              "outcome with deeper lags (Arellano-Bond / Blundell-Bond GMM)",
    "pardl": "a long-run relationship common to all units with unit-specific short-run dynamics "
             "and speed of adjustment (pooled mean group)",
    "staggered": "treatment effects when units adopt at different dates, without the bias of "
                 "two-way fixed effects (Callaway-Sant'Anna, Sun-Abraham)",
    "rdd": "the causal effect at a cutoff in a running variable (a threshold rule decides "
           "treatment)",
    "synth": "the effect on one treated unit, compared with a weighted mix of untreated units "
             "that tracked it before treatment",
    "vecm": "long-run (cointegrating) relationships among I(1) series and how each variable "
            "adjusts back to them",
}

FIT = [(75, "Best fit"), (55, "Good choice"), (35, "Possible"), (1, "Weak fit"),
       (0, "Not suitable")]   # unit-root tests can also be "Do first"


@dataclass
class Rec:
    kind: str
    page: str
    title: str
    score: int
    fit: str
    what: str
    why: list[str] = field(default_factory=list)       # reasons it fits
    cautions: list[str] = field(default_factory=list)  # reasons for care, or why it does not fit
    settings: list[str] = field(default_factory=list)  # suggested settings on the page


def _fit(score: int) -> str:
    return next(lab for lo, lab in FIT if score >= lo)


def _lags(freq: str) -> str:
    return {"annual": "1–2", "quarterly": "4", "monthly": "12", "weekly": "4–8",
            "daily": "5–10"}.get(freq, "a few")


def _targets(p: Profile, rq: dict | None) -> list[VarInfo]:
    """The variables the question is about (or every variable, without a question)."""
    if rq and rq.get("y"):
        vs = [p.var(rq["y"]), p.var(rq.get("x"))]
        return [v for v in vs if v is not None]
    return list(p.variables.values())


def recommend(p: Profile, rq: dict | None = None) -> list[Rec]:
    """Every EconLab estimator, scored 0-100 for this data and question, best first."""
    qtype = (rq or {}).get("type")
    base = RELEVANCE.get(qtype, RELEVANCE[None])
    y, x = p.var((rq or {}).get("y")), p.var((rq or {}).get("x"))
    tv = _targets(p, rq)
    orders = {v.order for v in tv if v.order != "?" and v.kind != "binary"}
    treat = [v for v in p.variables.values() if v.treatment]
    if x is not None and x.treatment:
        treat = [x]
    u, U = p.unit_word, plural(p.unit_word)
    T = p.n_periods if p.structure == "time_series" else (p.t_median if np.isfinite(p.t_median) else 0)
    qword = {"effect": "an association question", "causal": "a causal question",
             "longrun": "a long-run question", "dynamic": "a dynamics question",
             "forecast": "a forecasting question"}.get(qtype)
    recs = []
    for kind, (page, title) in PAGES.items():
        r = Rec(kind, page, title, base[kind], "", WHAT[kind])
        if qword and base[kind] >= 60:
            r.why.append(f"It is designed for {qword}: it estimates {WHAT[kind]}.")
        elif qword and base[kind] < 30:
            r.cautions.append(f"It does not directly answer {qword}.")
        recs.append(r)
    R = {r.kind: r for r in recs}

    def add(kind, pts, why=None, caution=None, setting=None):
        r = R[kind]
        r.score += pts
        if why:
            r.why.append(why)
        if caution:
            r.cautions.append(caution)
        if setting:
            r.settings.append(setting)

    def block(kind, reason):
        R[kind].score = 0
        R[kind].cautions.insert(0, reason)

    # 1. Data structure
    if p.structure in ("cross_section", "pooled"):
        for k in ("unit_root", "ardl", "var", "arima"):
            block(k, "Needs observations over time for one unit; your data are a cross-section.")
        block("panel", f"Needs the same {plural(u)} observed in several periods.")
        block("did", "Needs treated and untreated units observed before and after a change.")
        for k in ("dpanel", "pardl", "staggered", "synth"):
            block(k, f"Needs the same {plural(u)} observed in several periods.")
        block("vecm", "Needs time series.")
        add("rdd", 5, caution="Only if treatment is decided by a cutoff in a running variable "
            "(a score, an age, a population threshold).")
        add("ols", 12, "Cross-sectional data are OLS's home ground.",
            setting="Standard errors: robust (HC1), or HC3 in small samples.")
        add("quantile", 5)
        add("iv", 5)
    elif p.structure == "time_series":
        block("panel", "Needs several units; your data follow a single unit over time.")
        block("did", "Needs treated and comparison units; a single series has no comparison group.")
        for k in ("dpanel", "pardl", "staggered", "synth"):
            block(k, "Needs several units; your data follow a single unit over time.")
        block("rdd", "Needs many units on both sides of a cutoff.")
        add("vecm", 10, f"Your data are a single time series ({p.n_periods} periods).")
        add("ols", -10, caution="With trending series, OLS in levels can find spurious relationships.",
            setting="Standard errors: Newey-West (HAC).")
        for k in ("ardl", "var", "arima", "unit_root"):
            add(k, 10, f"Your data are a single time series ({p.n_periods} periods).")
    elif p.structure == "panel":
        add("panel", 18, f"Your data are a panel ({p.n_units} {U} × {p.n_periods} periods): fixed "
            f"effects control for everything about a {u} that does not change over time.",
            setting=f"Two-way fixed effects ({u} and year) when common shocks hit all {U}.")
        add("panel", 0, setting=f"Standard errors clustered by {u}"
            + (f" (or Driscoll-Kraay, with only {p.n_units} {U})." if p.n_units < 30 else "."))
        add("panel", 0, setting="Click 'Which model?' to choose between pooled, fixed and random "
            "effects with the F, Breusch-Pagan and Hausman tests.")
        add("ols", -12, caution=f"Pooled OLS ignores differences between {U}; prefer the panel "
            "page unless you add unit dummies.",
            setting=f"If you use it: standard errors clustered by {u}.")
        if p.long_panel and T >= 25:
            for k in ("ardl", "var", "arima", "vecm"):
                add(k, 0, f"With {int(T)} periods per {u} you can estimate it {u} by {u} "
                    f"(choose one {u} on the page).")
        elif T < 20:
            for k in ("ardl", "var", "arima", "vecm"):
                add(k, -25, caution=f"Only about {int(T)} periods per {u}: too short for "
                    "lag-based time-series models.")
            add("unit_root", -20, caution="Unit-root tests have little power with so few periods.")
        if p.n_units < 20:
            add("did", -5, caution=f"With {p.n_units} {U}, clustered inference for DiD is fragile.",
                setting="Wild cluster bootstrap p-values (on the OLS and panel pages) are more "
                        "reliable with few clusters.")
        # dynamic panel GMM: short, wide panels
        if T <= 15 and p.n_units >= 20:
            add("dpanel", 20, f"A short, wide panel ({p.n_units} {U}, about {int(T)} periods): with a "
                "lagged outcome, fixed effects are biased (Nickell 1981) and GMM is the standard fix.",
                setting="System GMM, collapsed instruments, two-step with Windmeijer errors; check "
                        "AR(2) and Hansen, and keep instruments below the number of units.")
        elif T > 25:
            add("dpanel", -15, caution=f"With about {int(T)} periods per {u}, the fixed-effects bias "
                "is small and GMM instruments multiply; panel ARDL or fixed effects with a lag "
                "suit long panels better.")
        if p.n_units < 20:
            add("dpanel", -20, caution=f"GMM needs many {U}; with {p.n_units} the Hansen test and "
                "the two-step errors are unreliable.")
        # panel ARDL: long panels
        if T >= 20 and p.n_units >= 5:
            add("pardl", 15, f"A long panel (about {int(T)} periods per {u}) is what pooled mean "
                "group needs to estimate each unit's short-run dynamics.",
                setting="Start with ARDL(1,1); compare PMG with MG using the Hausman test.")
        elif T < 15:
            add("pardl", -35, caution=f"About {int(T)} periods per {u} is too short to estimate "
                f"short-run dynamics {u} by {u}.")

    # 2. Series length
    if p.structure == "time_series":
        if T < 20:
            for k in ("ardl", "var", "arima", "vecm"):
                add(k, -30, caution=f"Only {int(T)} periods: estimates and tests will be unreliable.")
        elif T < 35:
            for k in ("ardl", "var", "vecm"):
                add(k, -8, caution=f"{int(T)} periods is short: keep lags and variables few.")
        for k in ("ardl", "var"):
            add(k, 0, setting=f"Maximum lags: {_lags(p.frequency)} for {p.frequency or 'your'} data.")

    # 3. Order of integration
    ts_relevant = p.structure == "time_series" or (p.structure == "panel" and p.long_panel)
    if orders and ts_relevant:
        label = _join(sorted(orders))
        if "I(2)" in orders:
            add("ardl", -40, caution="A variable looks I(2): the bounds test's critical values "
                "do not apply. Use growth rates instead of levels first.")
            add("unit_root", 15, "Some variables look I(2): confirm on the Unit-root tests page "
                "before modelling.")
        if orders == {"I(1)"}:
            add("vecm", 15, "All the variables look I(1): a VECM models their long-run "
                "relationship and how each adjusts to it, after the Johansen test.",
                setting="Pick the rank with the trace test; test weak exogeneity of each variable.")
            add("pardl", 5)
            add("var", 8, "All the variables look I(1): the Johansen test (on the VAR page) "
                "checks for cointegration.")
            add("ardl", 5, "ARDL handles I(1) variables and tests for a long-run relationship.")
            for k in ("ols", "panel"):
                add(k, -10, caution="The variables look I(1): a regression in levels may be "
                    "spurious. Use differences or a cointegration method.")
            add("arima", 0, setting="Difference once (d = 1): the series looks I(1).")
            add("var", 0, setting="Run Johansen first; if there is no cointegration, estimate the "
                "VAR in differences.")
        elif {"I(0)", "I(1)"} <= orders:
            add("pardl", 10, "Panel ARDL, like ARDL, is valid for a mix of I(0) and I(1) variables.")
            add("vecm", -15, caution="A VECM needs every variable I(1).")
            add("ardl", 15, f"Your variables are a mix ({label}): ARDL with the bounds test is "
                "valid for any mix of I(0) and I(1) variables (Pesaran, Shin and Smith 2001).")
            add("var", -8, caution="A VAR needs all variables stationary (difference the I(1) ones) "
                "or all I(1) for Johansen.")
            add("unit_root", 5)
        elif orders == {"I(0)"}:
            add("vecm", -25, caution="The variables look stationary: there is nothing to "
                "cointegrate. Use a VAR in levels.")
            add("var", 6, "All the variables look stationary, so a VAR in levels is fine.")
            add("ols", 4, "The variables look stationary, so a regression in levels is not "
                "spurious.")
            add("ardl", 0, caution="With stationary variables the bounds test is less important; "
                "ARDL still gives short- and long-run effects.")
            add("arima", 0, setting="No differencing needed (d = 0): the series looks stationary.")
        add("unit_root", 0, setting="Test levels and first differences with ADF and KPSS; use "
            "Zivot-Andrews if there may be a structural break.")
    elif ts_relevant and not orders:
        add("unit_root", 10, "The stationarity of your variables is unknown: test it first.")

    # 4. Outcome and key variable
    if y is not None:
        if y.kind == "binary":
            add("ols", 0, caution=f"{y.label} is 0/1: OLS is then a linear probability model; "
                "coefficients are changes in probability.")
            add("panel", 0, caution=f"{y.label} is 0/1: a linear probability model.")
            block("quantile", f"{y.label} is 0/1, so its quantiles are only 0 or 1.")
            for k in ("ardl", "var", "arima", "vecm"):
                add(k, -20, caution=f"{y.label} is 0/1, which these models do not describe well.")
        elif y.kind == "skewed":
            add("quantile", 12, f"{y.label} is right-skewed, so effects may differ between the "
                "bottom and the top of its distribution.",
                setting="Quantiles 0.1, 0.25, 0.5, 0.75 and 0.9.")
            for k in ("ols", "panel"):
                add(k, 0, setting=f"Consider log({y.label}) as the outcome: it is right-skewed.")
        elif y.kind == "count":
            add("ols", 0, caution=f"{y.label} is a count: consider logs, or interpret effects as "
                "changes in the average count.")
    if x is not None:
        if p.structure == "panel" and np.isfinite(x.within):
            if x.within < 0.05:
                add("panel", -15, caution=f"{x.label} barely changes within {U} ({x.within:.0%} of "
                    "its variance): fixed effects will estimate its effect very imprecisely. "
                    "Random effects or between-unit comparisons use more of the variation.")
            elif x.within >= 0.25:
                add("panel", 4, f"{x.label} varies a good deal within {U} ({x.within:.0%} of its "
                    "variance), which is what fixed effects use.")
        if x.treatment:
            add("did", 25, f"{x.label} is 0 and then switches to 1 for some {U} only: the "
                "treatment shape difference-in-differences needs.")
    if treat and qtype in ("causal", None) and p.structure == "panel":
        t = treat[0].treatment
        if t["staggered"]:
            add("staggered", 30, f"'{treat[0].label}' starts in different years for different "
                f"{U}: Callaway-Sant'Anna and Sun-Abraham avoid the bias of two-way fixed effects "
                "with staggered adoption.",
                setting="Never-treated units as controls if there are enough; otherwise not yet "
                        "treated. Look at the Goodman-Bacon decomposition of the TWFE estimate.")
        else:
            add("staggered", 5, setting="With a single start date the classic DiD page is enough.")
        if 1 <= len(t["treated"]) <= 3 and len(t["never"]) >= 5:
            add("synth", 30, f"Only {len(t['treated'])} treated {u if len(t['treated']) == 1 else U}"
                f" and {len(t['never'])} untreated: synthetic control builds the comparison from a "
                "weighted mix of them.",
                setting="Use a long pre-treatment period; check the pre-treatment fit and the "
                        "placebo (permutation) p-value.")
        elif len(t["treated"]) > 10:
            add("synth", -10, caution=f"With {len(t['treated'])} treated {U}, DiD uses them all at "
                "once; synthetic control handles one at a time.")
        add("did", 15 if x is None or not x.treatment else 0,
            f"'{treat[0].label}' looks like a treatment: {len(t['treated'])} treated {U}, "
            f"{len(t['never'])} never treated.",
            setting=("Staggered adoption (" + _join([_fmt_t(s) for s in t["starts"][:5]]) + "): "
                     "use the event-study view and check pre-trends; two-way FE DiD can be biased "
                     "when effects differ by adoption date (Goodman-Bacon 2021)."
                     if t["staggered"] else
                     f"Treatment starts in {_fmt_t(t['starts'][0])} for all treated {U}."))
    elif qtype == "causal" and p.structure == "panel":
        add("did", -10, caution="No 0/1 treatment variable found. You can still define the "
            "treated units and the start date on the DiD page.")
        add("staggered", -15, caution="Needs a 0/1 treatment variable that switches on at "
            "different dates.")
        add("synth", -5, caution="Pick the treated unit and the start date on the page.")
    if qtype == "causal":
        add("rdd", 0, caution="Only if a cutoff rule assigns treatment (a score threshold, an "
            "eligibility age, a population limit); otherwise it does not apply.")
    if qtype == "causal":
        add("iv", 0, caution="Only if you have a credible instrument: a variable that moves x but "
            "affects y through no other channel. Weak or invalid instruments make IV worse than OLS.",
            setting="Check the first-stage F (> 10) and the Anderson-Rubin test.")
        add("panel", 0, caution="Fixed effects remove time-invariant confounders but not ones "
            "that change over time.")
    n_vars = len(p.variables)
    if n_vars < 3:
        add("iv", -15, caution="An instrument needs another variable in your data; there are few.")
    if p.n_obs < 30:
        for k in ("ols", "iv", "quantile", "panel"):
            add(k, -15, caution=f"Only {p.n_obs} observations: estimates will be imprecise.")

    # unit-root testing is a first step, not an answer
    ts_top = max((R[k].score for k in ("ardl", "var", "arima", "vecm", "pardl")), default=0)
    first_step = bool(R["unit_root"].score) and ts_top >= 40
    if first_step:
        R["unit_root"].why.insert(0, "Do this first: it tells you whether to use levels or "
                                     "differences, and whether ARDL or Johansen applies.")
        R["unit_root"].score = min(R["unit_root"].score, ts_top - 1)
    for r in recs:
        r.score = int(np.clip(r.score, 0, 100))
        r.fit = _fit(r.score)
    if first_step:
        R["unit_root"].fit = "Do first"
    for r in recs:
        if not r.why and r.score >= 35:
            r.why.append(f"It estimates {r.what}.")
    return sorted(recs, key=lambda r: -r.score)


def fit_for(kind: str, p: Profile, rq: dict | None = None) -> Rec | None:
    return next((r for r in recommend(p, rq) if r.kind == kind), None)


# --- robustness plan ------------------------------------------------------------------

AUTO = "Run robustness checks"   # the button on each estimation page


def robustness_plan(kind: str, p: Profile, rq: dict | None = None, checks: list | None = None,
                    spec: dict | None = None) -> list[dict]:
    """Robustness checks worth running for a result: {check, why, how, auto}.

    auto=True means the 'Run robustness checks' button already does it."""
    spec = spec or {}
    u, U = p.unit_word, plural(p.unit_word)
    y = p.var(spec.get("y") or (rq or {}).get("y"))
    out = []

    def s(check, why, how, auto=False):
        out.append({"Check": check, "Why": why, "How": how, "Automatic": auto})

    failed = {getattr(c, "name", "") for c in (checks or []) if getattr(c, "status", "") in ("fail", "warn")}
    if kind == "ols":
        s("Other standard errors", "p-values depend on assumptions about the errors.",
          "HC3, and clustered or Newey-West where the data call for it.", True)
        s("Without outliers / winsorized", "A few extreme rows can drive a coefficient.",
          "Drop |studentized residual| > 3; winsorize at 1%/99%.", True)
        s("Key variable alone", "Shows whether controls drive the result.",
          "Re-estimate with only the key variable.", True)
        if p.time:
            s("Sub-periods", "Relationships can change over time.",
              "Estimate the first and second half separately.", True)
        if p.structure == "panel":
            s("Fixed effects instead of pooled OLS", f"Pooled OLS mixes differences between {U} "
              "with changes over time.", "Panel data page → fixed effects.")
    elif kind == "panel":
        s("Other estimators", "FE, two-way FE, RE and pooled rest on different assumptions.",
          "All four are re-estimated.", True)
        s("Driscoll-Kraay errors", f"Shocks often hit several {U} at once (cross-sectional "
          "dependence).", "Re-estimated with Driscoll-Kraay errors.", True)
        s(f"Drop one {u} at a time", f"A single {u} can drive a panel result.",
          f"Re-estimated {p.n_units} times.", True)
        s("Sub-periods and winsorizing", "Checks stability over time and against extreme values.",
          "Earlier/later half; 1%/99% winsorizing.", True)
        s("Lagged regressors", "Reverse causality: y may drive x within the same year.",
          "Get data → Transform → lag, then use lag1_x in place of x.")
        if p.n_units < 30:
            s("Few clusters", f"With {p.n_units} {U}, clustered errors understate uncertainty.",
              "Compare with Driscoll-Kraay errors; report a wild-cluster bootstrap if you can.")
    elif kind == "iv":
        s("LIML and GMM", "LIML is less biased than 2SLS with weak instruments; GMM is efficient "
          "with heteroskedasticity.", "Change the estimator on the IV page.")
        s("Anderson-Rubin inference", "Valid even with weak instruments.",
          "Reported in the IV test table.")
        s("One instrument at a time", "If instruments give very different estimates, some may be "
          "invalid.", "Re-estimate with each instrument alone (just-identified).")
        s("Reduced form", "If the instruments do not predict y directly, there is no effect to find.",
          "OLS of y on the instruments and controls.")
        s("Compare with OLS", "The gap between OLS and IV shows the size of the endogeneity bias.",
          "The IV page shows OLS next to IV.")
    elif kind == "did":
        s("Event study and pre-trends", "DiD needs treated and control units to trend alike "
          "before treatment.", "Use the event-study method; check the joint pre-trend test.")
        s("Placebo treatment date", "A fake earlier date should show no effect.",
          "Filter to the pre-treatment years and set an earlier start.")
        s(f"Drop one treated {u} at a time", f"One {u} can drive the estimate.",
          "Re-estimate after filtering out each treated unit.")
        s("Controls and window", "The estimate should not depend on the controls or the event "
          "window chosen.", "Re-run with and without controls and with a shorter window.")
        if any(v.treatment and v.treatment["staggered"] for v in p.variables.values()):
            s("Staggered timing", "Two-way FE DiD can be biased when adoption dates differ and "
              "effects vary (Goodman-Bacon 2021).", "Compare the classic 2×2 DiD for each "
              "adoption cohort; report the event study.")
    elif kind == "ardl":
        s("Other lag selections", "Results should not hinge on the lag order.",
          "Compare the top models in the lag-ranking table (AIC vs BIC).")
        s("Other deterministic case", "Trend and intercept assumptions change the bounds-test "
          "critical values.", "Re-run with case 3 vs case 5 (trend).")
        s("Stability (CUSUM, CUSUMSQ)", "A structural break invalidates a single long-run relation.",
          "Shown on the ARDL page.")
        s("Johansen as a cross-check", "If all variables are I(1), Johansen tests the same "
          "long-run relationship differently.", "VAR and Granger page → Johansen.")
        s("Another unit", "A long-run relation in one country may not hold in others.",
          "Choose another unit on the page.")
    elif kind == "var":
        s("Lag order", "Granger and impulse-response results can change with the lag length.",
          "Compare the AIC and BIC choices in the lag-selection table.")
        s("Variable ordering", "Orthogonalized impulse responses depend on the Cholesky order.",
          "Re-order the variables and compare the responses.")
        s("Levels vs differences", "Non-stationary variables distort a VAR in levels.",
          "Check the unit-root tests; difference the I(1) series or use Johansen.")
    elif kind == "quantile":
        s("More quantiles", "Shows whether the effect changes smoothly across the distribution.",
          "Add 0.1 and 0.9.")
        s("Compare with OLS", "Quantile and OLS effects that differ show heterogeneity.",
          "The page shows an OLS column.")
    elif kind == "arima":
        s("Back-test", "A model that fits the past may forecast badly.",
          "Hold out the last periods and compare forecasts with actual values.", True)
        s("Other orders", "Neighbouring (p, d, q) orders should give similar forecasts.",
          "Change p, d, q by one.")
    if y is not None and y.kind == "skewed" and kind in ("ols", "panel", "iv", "did"):
        s("Log outcome", f"{y.label} is right-skewed; effects in logs are percentages and less "
          "driven by large values.", "Get data → Transform → log, then use the log as y.")
    if "Heteroskedasticity" in " ".join(failed) or "Breusch-Pagan" in " ".join(failed):
        s("Robust standard errors", "Heteroskedasticity was detected.",
          "Choose robust (HC1/HC3) or clustered errors.")
    if "Specification search" in failed:
        s("Report every specification", "Many specifications were tried; the best one can look "
          "stronger than it is.", "Report them all, or pre-commit to one.")
    return out


# --- research questions ---------------------------------------------------------------

OUTCOME_WORDS = ("gdp", "growth", "income", "poverty", "investment", "consumption", "export",
                 "unemploy", "inflation", "inequal", "gini", "life expectancy", "mortality",
                 "school", "enrol", "productiv", "wage", "output", "saving", "health", "welfare",
                 "employment", "trade")
DRIVER_WORDS = ("remittance", "aid", "oda", "fdi", "foreign direct", "debt", "interest",
                "exchange", "credit", "money", "broad money", "tax", "spending", "expenditure",
                "openness", "trade", "oil", "price", "migration", "diaspora", "policy",
                "institution", "governance", "reform", "corruption", "infrastructure",
                "education", "inflation", "population", "urban")


def _score_words(label: str, words) -> int:
    """Earlier words in the list count more (they are the more typical outcomes/drivers)."""
    lab = re.sub(r"\(.*?\)", "", label).lower()      # '(% of GDP)' is a unit, not the topic
    return sum(len(words) - i for i, w in enumerate(words) if w in lab)


def suggest_questions(p: Profile, n: int = 6) -> list[dict]:
    """Research questions the data can answer, matched to the structure."""
    vs = [v for v in p.variables.values() if v.kind not in ("constant",)]
    if len(vs) < 2:
        return []
    o_sc = {v.name: _score_words(v.label, OUTCOME_WORDS) for v in vs}
    d_sc = {v.name: _score_words(v.label, DRIVER_WORDS) for v in vs}
    outs = sorted(vs, key=lambda v: (-o_sc[v.name], v.missing))[:2]
    drivers = sorted([v for v in vs if v not in outs and d_sc[v.name] >= o_sc[v.name]],
                     key=lambda v: (-d_sc[v.name], v.missing))
    if not drivers:
        drivers = [v for v in vs if v not in outs]
    U = plural(p.unit_word)
    where = ""
    if p.start is not None:
        where = f" ({_fmt_t(p.start)}–{_fmt_t(p.end)})"
    res, seen = [], set()

    def add(rq_type, y, x, expected, question, why):
        key = (rq_type, y.name, x.name if x else None)
        if key in seen or (x is not None and x.name == y.name):
            return
        seen.add(key)
        res.append({"type": rq_type, "y": y.name, "x": x.name if x else None,
                    "expected": expected, "question": question, "why": why})

    treat = [v for v in vs if v.treatment]
    for t in treat[:1]:
        for y in outs[:2]:
            if y.name != t.name and y.kind != "binary":
                add("causal", y, t, "any", f"What was the effect of {t.label} on {y.label}?",
                    f"'{t.label}' switches on for some {U} at a known time: a natural "
                    "difference-in-differences design.")
    for y in outs:
        if y.kind == "binary":
            continue
        for x in drivers[:4]:
            if x.name == y.name or x.kind == "binary":
                continue
            if p.structure == "panel":
                add("effect", y, x, "any",
                    f"How is {x.label} related to {y.label} across {U}{where}?",
                    f"Panel fixed effects can separate within-{p.unit_word} changes from "
                    f"differences between {U}.")
            elif p.structure == "time_series":
                if {x.order, y.order} & {"I(1)"}:
                    add("longrun", y, x, "any",
                        f"Is there a long-run relationship between {x.label} and {y.label}{where}?",
                        "The series look non-stationary, so a long-run (cointegration) question "
                        "fits ARDL and the bounds test.")
                add("dynamic", y, x, "any", f"Does {x.label} help predict {y.label}{where}?",
                    "A VAR with Granger tests answers whether past values of x carry "
                    "information about y.")
            else:
                add("effect", y, x, "any", f"How is {x.label} related to {y.label}?",
                    "A cross-sectional regression with robust errors.")
            if len(res) >= n:
                break
        if len(res) >= n:
            break
    if p.structure == "time_series" and outs:
        y = outs[0]
        add("forecast", y, None, "any", f"Where is {y.label} heading over the next few periods?",
            f"{p.n_periods} periods of history support an ARIMA forecast.")
    return res[:n]


def feasibility(p: Profile, rq: dict, df: pd.DataFrame) -> list[tuple[str, str]]:
    """Can the data answer the question? [(status, text)] with status pass/warn/fail."""
    out = []
    y, x = p.var(rq.get("y")), p.var(rq.get("x"))
    if y is None:
        return [("fail", "The outcome is not a numeric variable in the current data.")]
    cols = [c for c in (rq.get("y"), rq.get("x")) if c]
    both = df[cols].dropna()
    n = len(both)
    U = plural(p.unit_word)
    if n < 30:
        out.append(("fail", f"Only {n} rows have both variables: too few for reliable estimates."))
    elif n < 100:
        out.append(("warn", f"{n} rows have both variables: enough for a simple model, not for "
                            "many controls."))
    else:
        out.append(("pass", f"{n:,} rows have both variables."))
    if p.structure == "panel" and p.entity:
        k = df.loc[both.index, p.entity].nunique()
        t = df.loc[both.index, p.time].nunique() if p.time else 0
        out.append(("pass" if k >= 20 else "warn",
                    f"They cover {k} {U} and {t} periods"
                    + ("." if k >= 20 else f"; with fewer than about 20 {U}, clustered errors "
                                           "are imprecise.")))
    if x is not None and p.structure == "panel" and np.isfinite(x.within):
        if x.within < 0.05:
            out.append(("warn", f"{x.label} hardly changes within {U} ({x.within:.0%} of its "
                                "variance): fixed effects cannot estimate its effect well."))
        else:
            out.append(("pass", f"{x.label} varies within {U} ({x.within:.0%} of its variance), "
                                "so fixed effects can identify its effect."))
    t = rq.get("type")
    if t in ("longrun", "dynamic", "forecast"):
        T = p.n_periods if p.structure == "time_series" else p.t_median
        if p.structure in ("cross_section", "pooled"):
            out.append(("fail", "This question needs time-series data; yours have no time "
                                "dimension per unit."))
        elif np.isfinite(T) and T < 25:
            out.append(("warn", f"About {int(T)} periods per unit: short for a {t} question."))
        else:
            out.append(("pass", f"About {int(T)} periods per unit: enough for time-series methods."))
        ords = [v.order for v in (y, x) if v is not None and v.order != "?"]
        if t == "longrun" and ords and set(ords) == {"I(0)"}:
            out.append(("warn", "Both series look stationary: a 'long-run relationship' "
                                "(cointegration) question matters most for I(1) series."))
        if "I(2)" in ords:
            out.append(("warn", "A variable looks I(2): use growth rates."))
    if t == "causal":
        if x is not None and x.treatment:
            tr = x.treatment
            out.append(("pass", f"{x.label} has a treatment pattern: {len(tr['treated'])} treated, "
                                f"{len(tr['never'])} never-treated {U}."))
        else:
            out.append(("warn", "A causal claim needs a design: a treatment that switches on for "
                                "some units (DiD) or an instrument (IV). Without one, report "
                                "associations."))
    if x is None and t not in ("forecast", "causal"):
        out.append(("warn", "Choose a key variable (x) so results can be checked against the "
                            "question."))
    if x is not None and y is not None and len(both) > 3:
        r = both.corr().iloc[0, 1]
        if np.isfinite(r) and abs(r) > 0.98:
            out.append(("warn", f"{y.label} and {x.label} are almost perfectly correlated "
                                f"(r = {r:.2f}): one may be computed from the other."))
    return out
