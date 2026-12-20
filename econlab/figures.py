"""Publication-quality static figures (matplotlib): PDF, SVG or high-resolution PNG.

Every function returns a matplotlib Figure. Use `style(...)` to set journal
defaults and `save(fig, fmt)` to get the file bytes. No Streamlit here.
"""

from __future__ import annotations

import io
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIZES = {
    "Journal, single column (3.5 × 2.6 in)": (3.5, 2.6),
    "Journal, full width (7 × 4 in)": (7.0, 4.0),
    "Journal, full width, tall (7 × 6 in)": (7.0, 6.0),
    "Presentation slide (10 × 5.6 in)": (10.0, 5.6),
}
PALETTES = {
    "Colour": ["#0F766E", "#1E3A5F", "#E76F51", "#E9A23B", "#7C3AED", "#0EA5E9", "#65A30D"],
    "Grayscale (print)": ["#000000", "#555555", "#999999", "#333333", "#777777", "#BBBBBB"],
}
FONTS = {"Serif (Times-like)": ["Times New Roman", "Nimbus Roman", "DejaVu Serif", "serif"],
         "Sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]}
LINESTYLES = ["-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1))]


@contextmanager
def style(font: str = "Serif (Times-like)", palette: str = "Colour", base: float = 9):
    family = FONTS.get(font, FONTS["Serif (Times-like)"])
    rc = {
        "font.family": "serif" if "Serif" in font else "sans-serif",
        ("font.serif" if "Serif" in font else "font.sans-serif"): family,
        "font.size": base, "axes.titlesize": base + 1, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.4,
        "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.5,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTES.get(palette, PALETTES["Colour"])),
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "stix" if "Serif" in font else "dejavusans",
    }
    with plt.rc_context(rc):
        yield PALETTES.get(palette, PALETTES["Colour"])


def save(fig, fmt: str = "pdf", dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def _fig(size):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    return fig, ax


def _short(s: str, n: int = 40) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


# --- figures --------------------------------------------------------------------------------

def coef_plot(columns, labels: dict | None = None, variables: list[str] | None = None,
              size=(3.5, 2.6), level: float = 0.95):
    """Dot-and-whisker plot of coefficients across models (constant left out)."""
    from scipy import stats as _st
    labels = labels or {}
    z = _st.norm.ppf(0.5 + level / 2)
    vars_ = variables or list(dict.fromkeys(v for c in columns for v in c.coefs.index
                                            if v not in ("const", "Intercept", "Error-correction term")))
    fig, ax = _fig(size)
    k = len(columns)
    off = np.linspace(-0.15 * (k - 1), 0.15 * (k - 1), k) if k > 1 else [0.0]
    pal = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ["o", "s", "D", "^", "v", "P"]
    for i, c in enumerate(columns):
        ys, xs, lo, hi = [], [], [], []
        for j, v in enumerate(vars_):
            if v in c.coefs.index:
                r = c.coefs.loc[v]
                ys.append(j + off[i])
                xs.append(r["Coefficient"])
                lo.append(r["Coefficient"] - z * r["Std. error"])
                hi.append(r["Coefficient"] + z * r["Std. error"])
        ax.hlines(ys, lo, hi, color=pal[i % len(pal)], linewidth=1.1)
        ax.plot(xs, ys, markers[i % len(markers)], color=pal[i % len(pal)], markersize=4,
                label=f"({i + 1}) {c.name}")
    ax.axvline(0, color="#000", linewidth=0.7)
    ax.set_yticks(range(len(vars_)), [_short(labels.get(v, v), 34) for v in vars_])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Coefficient ({level:.0%} confidence interval)")
    if k > 1:
        ax.legend(loc="best")
    return fig


def event_study(ev: pd.DataFrame, size=(3.5, 2.6), ylabel: str = "Effect"):
    fig, ax = _fig(size)
    c = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
    ax.fill_between(ev["k"], ev["low"], ev["high"], color=c, alpha=0.18, linewidth=0)
    ax.plot(ev["k"], ev["coef"], "-o", color=c, markersize=3.5)
    ax.axhline(0, color="#000", linewidth=0.7)
    ax.axvline(-0.5, color="#888", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Periods relative to treatment")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ev["k"])
    return fig


def trends(t: pd.DataFrame, time: str, start=None, size=(3.5, 2.6), ylabel: str = ""):
    fig, ax = _fig(size)
    ax.plot(t[time], t["Treated"], label="Treated", linestyle=LINESTYLES[0])
    ax.plot(t[time], t["Control"], label="Control", linestyle=LINESTYLES[1])
    if start is not None:
        ax.axvline(start - 0.5, color="#888", linestyle=":", linewidth=0.9)
    ax.set_ylabel(_short(ylabel, 45))
    ax.legend()
    return fig


def irf_grid(irf: pd.DataFrame, cols: list[str], labels: dict | None = None, size=(7.0, 6.0)):
    labels = labels or {}
    n = len(cols)
    fig, axes = plt.subplots(n, n, figsize=size, layout="constrained", sharex=True, squeeze=False)
    c = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
    for i, resp in enumerate(cols):
        for j, imp in enumerate(cols):
            ax = axes[i][j]
            g = irf[(irf["response"] == resp) & (irf["impulse"] == imp)]
            ax.fill_between(g["step"], g["low"], g["high"], color=c, alpha=0.18, linewidth=0)
            ax.plot(g["step"], g["value"], color=c)
            ax.axhline(0, color="#000", linewidth=0.6)
            ax.set_title(f"{_short(labels.get(imp, imp), 18)} → {_short(labels.get(resp, resp), 18)}",
                         fontsize=plt.rcParams["font.size"] - 1)
            if i == n - 1:
                ax.set_xlabel("Periods")
    return fig


def forecast(fitted: pd.DataFrame, fc: pd.DataFrame, level: float = 0.95, size=(3.5, 2.6),
             ylabel: str = ""):
    fig, ax = _fig(size)
    pal = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    ax.plot(fitted["period"], fitted["actual"], color=pal[1 % len(pal)], label="Actual")
    x = [fitted["period"].iloc[-1], *fc["period"]]
    ax.fill_between(fc["period"], fc["low"], fc["high"], color=pal[0], alpha=0.2, linewidth=0,
                    label=f"{level:.0%} interval")
    ax.plot(x, [fitted["actual"].iloc[-1], *fc["forecast"]], color=pal[0], linestyle="--",
            label="Forecast")
    ax.set_ylabel(_short(ylabel, 45))
    ax.legend()
    return fig


def quantile_process(wide: pd.DataFrame, ols: pd.DataFrame, x: str, size=(3.5, 2.6),
                     label: str = ""):
    fig, ax = _fig(size)
    c = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
    g = wide[wide["variable"] == x].sort_values("quantile")
    ax.fill_between(g["quantile"], g["low"], g["high"], color=c, alpha=0.18, linewidth=0)
    ax.plot(g["quantile"], g["coef"], "-o", color=c, markersize=3.5, label="Quantile regression")
    if x in ols.index:
        ax.axhline(ols.loc[x, "Coefficient"], color="#000", linestyle="--", linewidth=0.9, label="OLS")
    ax.axhline(0, color="#999", linewidth=0.6)
    ax.set_xlabel("Quantile")
    ax.set_ylabel(_short(f"Effect of {label or x}", 45))
    ax.legend()
    return fig


def cusum(cs: pd.DataFrame, x=None, size=(3.5, 2.6)):
    fig, ax = _fig(size)
    xv = x if x is not None else cs["row"]
    ax.plot(xv, cs["CUSUM"], label="CUSUM")
    ax.plot(xv, cs["upper"], color="#888", linestyle="--", linewidth=0.9, label="5% bounds")
    ax.plot(xv, cs["lower"], color="#888", linestyle="--", linewidth=0.9)
    ax.axhline(0, color="#000", linewidth=0.6)
    ax.legend()
    return fig


def series(df: pd.DataFrame, time: str, var: str, entity: str | None = None, units=None,
           size=(3.5, 2.6), ylabel: str = ""):
    fig, ax = _fig(size)
    if entity:
        for i, u in enumerate(units or df[entity].dropna().unique()[:6]):
            g = df[df[entity] == u].sort_values(time)
            ax.plot(g[time], g[var], label=str(u), linestyle=LINESTYLES[i % len(LINESTYLES)])
        ax.legend(ncols=2 if len(units or []) > 3 else 1)
    else:
        g = df.sort_values(time)
        ax.plot(g[time], g[var])
    ax.set_ylabel(_short(ylabel or var, 45))
    return fig
