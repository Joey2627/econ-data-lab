"""Render the site's visuals from real World Bank data: hero video, card images, logo.

    pip install matplotlib imageio-ffmpeg     (only needed to run this script)
    python scripts/make_assets.py

Writes to static/, which Streamlit serves at app/static/.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio_ffmpeg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from econlab import worldbank as wb  # noqa: E402

OUT = ROOT / "static"
OUT.mkdir(exist_ok=True)

NAVY, NAVY2, INK, MUTED, GRID = "#0B1F3A", "#13325B", "#0F172A", "#64748B", "#E2E8F0"
TEAL_DARK = "#0F766E"
TEAL, GOLD, CORAL, SKY, VIOLET, LIME, SLATE = ("#14B8A6", "#F5A524", "#F0616D", "#5DA9E9",
                                              "#A78BFA", "#84CC16", "#CBD5E1")
REGION_COLORS = [CORAL, SKY, GOLD, VIOLET, SLATE, TEAL, LIME]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 100,
})
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def load():
    snap = wb.load_snapshot().astype({"iso3": str, "country": str, "indicator": str})
    ctry = pd.read_csv(wb.COUNTRIES_FILE, keep_default_na=False)
    ctry = ctry[~ctry["aggregate"]]
    wide = (snap[snap["iso3"].isin(ctry["iso3"])]
            .pivot_table(index=["iso3", "country", "year"], columns="indicator", values="value",
                         observed=True).reset_index())
    wide = wide.merge(ctry[["iso3", "region"]], on="iso3", how="left")
    regions = sorted(ctry["region"].unique())
    colors = dict(zip(regions, REGION_COLORS))
    return wide, colors


def money(v, _=None):
    return f"${v/1000:,.0f}k" if v >= 1000 else f"${v:,.0f}"


# --- Hero video ---------------------------------------------------------------------

def hero_video(wide, colors, fps=24, per_year=4):
    gdp, le, pop = "NY.GDP.PCAP.KD", "SP.DYN.LE00.IN", "SP.POP.TOTL"
    d = wide[["iso3", "country", "region", "year", gdp, le, pop]].dropna()
    counts = d.groupby("year").size()
    years = counts[counts >= 120].index
    y0, y1 = int(years.min()), int(years.max())
    print(f"video: {y0}-{y1}")

    # Interpolate each country between observed years for smooth motion.
    grid = np.arange(y0, y1 + 1e-9, 1 / per_year)
    frames = []
    for iso, g in d.groupby("iso3"):
        g = g.sort_values("year")
        t = g["year"].to_numpy(float)
        inside = grid[(grid >= t.min()) & (grid <= t.max())]
        if len(inside) == 0:
            continue
        frames.append(pd.DataFrame({
            "iso3": iso, "region": g["region"].iloc[0], "t": inside,
            "x": np.exp(np.interp(inside, t, np.log(g[gdp]))),
            "y": np.interp(inside, t, g[le]),
            "s": np.interp(inside, t, g[pop]),
        }))
    path = pd.concat(frames)
    path["t"] = path["t"].round(4)
    by_t = {t: f for t, f in path.groupby("t")}
    hold = int(fps * 1.5)
    ts = list(np.round(grid, 4)) + [round(grid[-1], 4)] * hold

    fig = plt.figure(figsize=(12.8, 7.2), facecolor=NAVY)
    ax = fig.add_axes([0.07, 0.13, 0.9, 0.8], facecolor=NAVY)
    ax.set_xscale("log")
    ax.set_xlim(150, 150_000)
    ax.set_ylim(25, 88)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2B4A75")
    ax.tick_params(colors="#9FB3CC", labelsize=11)
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.grid(color="#1C3B66", lw=0.8)
    ax.set_xlabel("GDP per person (constant 2015 US$, log scale)", color="#9FB3CC", fontsize=12)
    ax.set_ylabel("Life expectancy (years)", color="#9FB3CC", fontsize=12)
    year_txt = ax.text(0.97, 0.06, "", transform=ax.transAxes, ha="right", va="bottom",
                       fontsize=110, color="#FFFFFF", alpha=0.10, fontweight="bold")
    fig.text(0.07, 0.955, "Income and life expectancy, every country",
             color="white", fontsize=15, fontweight="bold")
    fig.text(0.97, 0.955, "Bubble size = population · Source: World Bank WDI",
             color="#9FB3CC", fontsize=10, ha="right")
    short = {"Middle East, North Africa, Afghanistan & Pakistan": "Middle East & N. Africa",
             "Latin America & Caribbean": "Latin America & Carib."}
    for i, (r, c) in enumerate(colors.items()):
        fig.text(0.07 + (i % 4) * 0.225, 0.045 - (i // 4) * 0.035, f"● {short.get(r, r)}",
                 color=c, fontsize=10)
    scat = ax.scatter([], [], s=[], edgecolors="white", linewidths=0.4, alpha=0.85)

    def draw(i):
        f = by_t[ts[i]]
        scat.set_offsets(np.c_[f["x"], f["y"]])
        scat.set_sizes(np.sqrt(f["s"]) / 9)
        scat.set_facecolor([colors[r] for r in f["region"]])
        year_txt.set_text(str(int(ts[i])))
        return scat, year_txt

    anim = animation.FuncAnimation(fig, draw, frames=len(ts), blit=False)
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=-1, extra_args=[
        "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "slow", "-movflags", "+faststart"])
    anim.save(OUT / "hero.mp4", writer=writer, dpi=100)
    draw(len(ts) - 1)
    fig.savefig(OUT / "hero_poster.jpg", facecolor=NAVY, pil_kwargs={"quality": 85})
    plt.close(fig)


# --- Card images ----------------------------------------------------------------------

def card(name):
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="white")
    fig.subplots_adjust(0.06, 0.1, 0.97, 0.95)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.grid(color="#EEF2F7", lw=1)
    ax.set_axisbelow(True)
    return fig, ax, OUT / f"card_{name}.png"


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def card_data(wide):
    ecowas = ["BEN", "BFA", "CPV", "CIV", "GMB", "GHA", "GIN", "GNB", "LBR", "MLI", "NER",
              "NGA", "SEN", "SLE", "TGO"]
    d = wide[wide["iso3"].isin(ecowas) & wide["year"].between(1995, 2024)]
    m = d.pivot_table(index="iso3", columns="year", values="NY.GDP.MKTP.KD.ZG")
    fig, ax, path = card("data")
    ax.grid(False)
    ax.imshow(m.clip(-8, 12), aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap
              .from_list("x", [CORAL, "#FFFFFF", TEAL]),
              norm=matplotlib.colors.TwoSlopeNorm(vmin=-8, vcenter=0, vmax=10))
    ax.set_yticks(range(len(m)), m.index, fontsize=9)
    ax.set_xticks(range(0, m.shape[1], 5), m.columns[::5])
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, path)


def card_explore(wide):
    picks = {"CHN": CORAL, "KOR": SKY, "IND": TEAL, "BRA": GOLD, "NGA": LIME, "GHA": VIOLET}
    fig, ax, path = card("explore")
    ends = []
    for iso, c in picks.items():
        g = wide[wide["iso3"] == iso].dropna(subset=["NY.GDP.PCAP.KD"])
        ax.plot(g["year"], g["NY.GDP.PCAP.KD"], color=c, lw=2.6)
        ends.append([g["NY.GDP.PCAP.KD"].iloc[-1], g["country"].iloc[-1].split(",")[0], c,
                     g["year"].iloc[-1]])
    ends.sort()
    for i in range(1, len(ends)):  # keep labels at least ~20% apart on the log axis
        ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.22)
    for v, name, c, yr in ends:
        ax.text(yr + 1.5, v, name, color=c, fontsize=10, va="center", fontweight="bold")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.set_xlim(1960, 2036)
    save(fig, path)


def card_ols(wide, colors):
    yr = 2022
    d = wide[wide["year"] == yr].dropna(subset=["NY.GDP.PCAP.KD", "SP.DYN.LE00.IN"])
    x, y = np.log10(d["NY.GDP.PCAP.KD"]), d["SP.DYN.LE00.IN"]
    fig, ax, path = card("ols")
    ax.scatter(10 ** x, y, s=36, c=[colors.get(r, SLATE) for r in d["region"]], alpha=0.8,
               edgecolors="white", linewidths=0.6)
    b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    resid = y - np.polyval(b, x)
    band = 1.96 * resid.std() / np.sqrt(len(x)) * np.sqrt(1 + (xs - x.mean()) ** 2 / x.var())
    ax.fill_between(10 ** xs, np.polyval(b, xs) - band * 3, np.polyval(b, xs) + band * 3,
                    color=NAVY, alpha=0.08)
    ax.plot(10 ** xs, np.polyval(b, xs), color=NAVY, lw=2.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.text(0.03, 0.92, f"ŷ = {b[1]:.1f} + {b[0]:.1f}·log₁₀(GDP pc)", transform=ax.transAxes,
            color=NAVY, fontsize=12, fontweight="bold")
    save(fig, path)


def card_unit_root(wide):
    g = wide[wide["iso3"] == "IND"].dropna(subset=["NY.GDP.PCAP.KD"]).sort_values("year")
    lv = np.log(g["NY.GDP.PCAP.KD"])
    fig = plt.figure(figsize=(8, 4.8), facecolor="white")
    a1 = fig.add_axes([0.06, 0.55, 0.91, 0.4])
    a2 = fig.add_axes([0.06, 0.1, 0.91, 0.38])
    a1.plot(g["year"], lv, color=CORAL, lw=2.6)
    a1.text(0.01, 0.82, "Level: trending, unit root  I(1)", transform=a1.transAxes, color=CORAL,
            fontweight="bold")
    a2.bar(g["year"].iloc[1:], 100 * lv.diff().iloc[1:], color=TEAL, width=0.8)
    a2.axhline(0, color=MUTED, lw=0.8)
    a2.text(0.01, 0.82, "First difference: stationary  I(0)", transform=a2.transAxes, color=TEAL,
            fontweight="bold")
    for a in (a1, a2):
        a.tick_params(colors=MUTED, labelsize=9, length=0)
        a.grid(color="#EEF2F7")
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
    save(fig, OUT / "card_unit_root.png")


def card_ardl():
    """Illustration: a shock, then error correction back to the long-run path."""
    t = np.arange(0, 40)
    lr = 2 + 0.05 * t
    y = lr.copy()
    for i in range(1, len(t)):
        gap = y[i - 1] - lr[i - 1]
        y[i] = lr[i] + gap * 0.72 + (1.1 if i == 12 else 0) + (-0.8 if i == 26 else 0)
    fig, ax, path = card("ardl")
    ax.plot(t, lr, color=NAVY, lw=2, ls="--", label="Long-run equilibrium")
    ax.plot(t, y, color=TEAL, lw=3, label="Actual")
    ax.fill_between(t, lr, y, color=TEAL, alpha=0.12)
    ax.annotate("shock", (12, y[12]), (5, y[12] + 0.3), color=CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL))
    ax.annotate("error correction", (16, y[16]), (19, y[16] + 0.55), color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY))
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, path)


def card_panel():
    """Illustration: within-unit (fixed-effects) slopes vs a biased pooled slope."""
    rng = np.random.default_rng(4)
    fig, ax, path = card("panel")
    cols = [CORAL, SKY, GOLD, VIOLET, TEAL, LIME]
    allx, ally = [], []
    for i, c in enumerate(cols):
        a = i * 1.2
        x = rng.normal(a, 0.6, 18)
        y = 4 - 1.8 * i + 0.9 * x + rng.normal(0, 0.3, 18)
        ax.scatter(x, y, color=c, s=30, alpha=0.85, edgecolors="white", linewidths=0.5)
        allx.append(x)
        ally.append(y)
    dx = np.concatenate([x - x.mean() for x in allx])
    dy = np.concatenate([y - y.mean() for y in ally])
    within = (dx @ dy) / (dx @ dx)  # the fixed-effects slope
    for x, y, c in zip(allx, ally, cols):
        xs = np.linspace(x.min(), x.max(), 10)
        ax.plot(xs, y.mean() + within * (xs - x.mean()), color=c, lw=2.4)
    allx, ally = list(np.concatenate(allx)), list(np.concatenate(ally))
    b = np.polyfit(allx, ally, 1)
    xs = np.linspace(min(allx), max(allx), 10)
    ax.plot(xs, np.polyval(b, xs), color=NAVY, lw=2.5, ls="--")
    ax.text(0.98, 0.92, "pooled OLS (biased)", transform=ax.transAxes, ha="right", color=NAVY,
            fontweight="bold")
    ax.text(0.02, 0.06, "fixed effects: one slope, own intercepts", transform=ax.transAxes,
            color=MUTED, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, path)


def card_clean(wide):
    """Coverage grid: present (teal) vs missing (coral) by country and year."""
    ecowas = ["BEN", "BFA", "CPV", "CIV", "GMB", "GHA", "GIN", "GNB", "LBR", "MLI", "NER",
              "NGA", "SEN", "SLE", "TGO"]
    d = wide[wide["iso3"].isin(ecowas) & wide["year"].between(1990, 2024)]
    m = d.pivot_table(index="iso3", columns="year", values="BX.TRF.PWKR.DT.GD.ZS").notna()
    m = m.reindex(columns=range(1990, 2025), fill_value=False)
    fig, ax, path = card("clean")
    ax.grid(False)
    ax.imshow(m.astype(int), aspect="auto", cmap=matplotlib.colors.ListedColormap([CORAL, TEAL]),
              vmin=0, vmax=1)
    ax.set_yticks(range(len(m)), m.index, fontsize=9)
    ax.set_xticks(range(0, m.shape[1], 5), m.columns[::5])
    ax.set_xticks(np.arange(-.5, m.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(m), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, path)


def card_iv():
    """Illustration: instrument Z → X → Y, with an unobserved confounder U."""
    fig, ax, path = card("iv")
    ax.grid(False)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    nodes = {"Z": (1.5, 2.5, GOLD, "instrument"), "X": (5, 2.5, TEAL, "endogenous x"),
             "Y": (8.5, 2.5, NAVY, "outcome y"), "U": (6.75, 5, SLATE, "unobserved")}
    for k, (x, y, c, t) in nodes.items():
        ax.add_patch(plt.Circle((x, y), 0.75, color=c, zorder=3))
        ax.text(x, y, k, ha="center", va="center", color="white", fontsize=22, fontweight="bold", zorder=4)
        ax.text(x, y - 1.25, t, ha="center", color=MUTED, fontsize=11)
    arrow = dict(arrowstyle="-|>", lw=2.5, mutation_scale=22)
    ax.annotate("", (4.15, 2.5), (2.35, 2.5), arrowprops={**arrow, "color": GOLD})
    ax.annotate("", (7.65, 2.5), (5.85, 2.5), arrowprops={**arrow, "color": TEAL})
    ax.annotate("", (5.5, 3.2), (6.3, 4.4), arrowprops={**arrow, "color": SLATE, "ls": "--"})
    ax.annotate("", (8.0, 3.2), (7.2, 4.4), arrowprops={**arrow, "color": SLATE, "ls": "--"})
    ax.annotate("", (7.8, 1.6), (2.2, 1.6), arrowprops=dict(arrowstyle="-", color=CORAL, lw=2,
                                                            ls=":", connectionstyle="arc3,rad=0.35"))
    ax.text(5, 0.25, "no direct path Z → Y (exclusion restriction)", ha="center", color=CORAL,
            fontsize=11, fontweight="bold")
    save(fig, path)


def card_quantile():
    """Illustration: heteroskedastic data with quantile lines fanning out."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 10, 400)
    y = 2 + 0.8 * x + rng.normal(0, 0.3 + 0.35 * x)
    fig, ax, path = card("quantile")
    ax.scatter(x, y, s=12, color="#94A3B8", alpha=0.6)
    xs = np.linspace(0, 10, 50)
    for q, c in ((0.1, CORAL), (0.5, NAVY), (0.9, TEAL)):
        slope = 0.8 + (q - 0.5) * 0.9  # the spread grows with x, so the slopes fan out
        ax.plot(xs, 2 + slope * xs, color=c, lw=3, label=f"q = {q}")
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, path)


def card_did():
    """Illustration: treated vs control with counterfactual after treatment."""
    t = np.arange(2000, 2021)
    ctrl = 10 + 0.3 * (t - 2000) + np.sin(t) * 0.2
    treat = 12 + 0.3 * (t - 2000) + np.sin(t + 1) * 0.2
    treat = np.where(t >= 2012, treat + 2.5 * (1 - np.exp(-(t - 2011) / 1.5)), treat)
    cf = 12 + 0.3 * (t - 2000) + np.sin(t + 1) * 0.2
    fig, ax, path = card("did")
    ax.plot(t, ctrl, color="#94A3B8", lw=3, label="Control")
    ax.plot(t, treat, color=TEAL, lw=3, label="Treated")
    ax.plot(t[t >= 2011], cf[t >= 2011], color=TEAL, lw=2, ls="--", label="Treated, no policy")
    ax.axvline(2011.5, color=CORAL, ls="--", lw=1.5)
    ax.annotate("", (2019, treat[-2]), (2019, cf[-2]), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=2))
    ax.text(2018.6, (treat[-2] + cf[-2]) / 2, "effect", ha="right", va="center", color=NAVY,
            fontweight="bold")
    ax.text(2011.7, 19.3, "policy", color=CORAL, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_xticks(range(2000, 2021, 4))
    ax.set_yticks([])
    save(fig, path)


def card_var():
    """Illustration: an impulse response with a confidence band."""
    h = np.arange(0, 13)
    r = 1.2 * np.exp(-h / 3) * np.cos(h / 2.2)
    band = 0.25 + 0.04 * h
    fig, ax, path = card("var")
    ax.fill_between(h, r - band, r + band, color=TEAL, alpha=0.18)
    ax.plot(h, r, color=TEAL_DARK, lw=3.2, marker="o")
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(0.98, 0.9, "response of y to a shock in x", transform=ax.transAxes, ha="right",
            color=NAVY, fontweight="bold")
    ax.set_xlabel("periods after the shock", color=MUTED)
    ax.set_yticks([])
    save(fig, path)


def card_arima(wide):
    g = wide[wide["iso3"] == "USA"].dropna(subset=["NY.GDP.PCAP.KD"]).sort_values("year")
    y = g.set_index("year")["NY.GDP.PCAP.KD"] / 1000
    yrs = y.index.values
    fig, ax, path = card("arima")
    ax.plot(yrs, y.values, color=NAVY, lw=2.6)
    growth = np.mean(np.diff(np.log(y.values[-20:])))
    h = np.arange(1, 9)
    f = y.values[-1] * np.exp(growth * h)
    sd = np.std(np.diff(np.log(y.values))) * np.sqrt(h)
    fx = yrs[-1] + h
    ax.fill_between(fx, f * np.exp(-1.96 * sd), f * np.exp(1.96 * sd), color=TEAL, alpha=0.2)
    ax.plot(np.r_[yrs[-1], fx], np.r_[y.values[-1], f], color=TEAL, lw=3, marker="o", ms=4)
    ax.axvline(yrs[-1] + 0.5, color=CORAL, ls="--", lw=1.2)
    ax.text(yrs[-1] + 1, ax.get_ylim()[0] + 2, "forecast", color=CORAL, fontweight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}k"))
    save(fig, path)


# --- Logo -------------------------------------------------------------------------------

# The EconLab mark: a lab flask holding a rising data line, white on brand teal. Same
# design as the profile pictures and banners on YouTube, LinkedIn and Bluesky.
BRAND = "#0F766E"
MINT = "#99F6E4"
ICON = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="{BRAND}"/>
  <g transform="translate(4 4) scale(0.56)" fill="none" stroke="#FFFFFF" stroke-width="5.5"
     stroke-linecap="round" stroke-linejoin="round">
    <path d="M28.3 62H71.7L78 74Q81 82 73 84H27Q19 82 22 74Z" fill="#FFFFFF" fill-opacity="0.2" stroke="none"/>
    <path d="M36 16H64M41 16V38L22 74Q19 82 27 84H73Q81 82 78 74L59 38V16"/>
    <polyline points="31,76 42,66 52,70 61,52" stroke-width="4.5"/>
    <circle cx="31" cy="76" r="4" fill="#FFFFFF" stroke="none"/>
    <circle cx="42" cy="66" r="4" fill="#FFFFFF" stroke="none"/>
    <circle cx="52" cy="70" r="4" fill="#FFFFFF" stroke="none"/>
    <circle cx="61" cy="52" r="4" fill="#FFFFFF" stroke="none"/>
  </g>
</svg>"""


def logo():
    (OUT / "icon.svg").write_text(ICON, encoding="utf-8")
    inner = ICON.split(">", 1)[1].rsplit("</svg>", 1)[0]
    word = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 64">
  <g>{inner}</g>
  <text x="76" y="43" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif" font-size="32"
        font-weight="800" fill="#FFFFFF" letter-spacing="-0.5">Econ<tspan fill="{MINT}">Lab</tspan></text>
</svg>"""
    (OUT / "logo.svg").write_text(word, encoding="utf-8")


def main():
    wide, colors = load()
    logo()
    card_data(wide)
    card_explore(wide)
    card_ols(wide, colors)
    card_unit_root(wide)
    card_ardl()
    card_panel()
    card_clean(wide)
    card_iv()
    card_quantile()
    card_did()
    card_var()
    card_arima(wide)
    if "--cards-only" not in sys.argv:
        hero_video(wide, colors)
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e3:,.0f} kB")


if __name__ == "__main__":
    main()
