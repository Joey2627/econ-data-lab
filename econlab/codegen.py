"""Reproducible code: turn what was done in the app into a script anyone can rerun.

The app records three things:
  * where the data came from (the raw table, and how to download it again),
  * every cleaning step or new variable, as a line of code,
  * every model, as a block of code that uses the same functions the app used.
`script()` writes them out in the order they happened, so the script reproduces
each result exactly. `package()` zips the script, data, requirements, outputs and
a README into a replication package. No Streamlit here.
"""

from __future__ import annotations

import datetime as dt
import inspect
import io
import json
import zipfile
from importlib import metadata

import numpy as np
import pandas as pd

REPO = "https://github.com/Joey2627/econ-data-lab"
OUT = "__OUT__"   # placeholder for the variable a model block assigns


class Raw(str):
    """Code, written as is (not quoted)."""


def lit(v) -> str:
    """A Python literal for a value, with numpy scalars turned into plain Python."""
    if isinstance(v, Raw):
        return str(v)
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (list, tuple)):
        inner = ", ".join(lit(x) for x in v)
        return f"[{inner}]" if isinstance(v, list) else f"({inner}{',' if len(v) == 1 else ''})"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{lit(k)}: {lit(x)}" for k, x in v.items()) + "}"
    if isinstance(v, float) and not np.isfinite(v):
        return "float('nan')"
    if isinstance(v, (pd.Timestamp, dt.date)):
        return f"pd.Timestamp({str(v)!r})"
    return repr(v)


def call(func: str, *args, **kw) -> str:
    parts = [lit(a) for a in args] + [f"{k}={lit(v)}" for k, v in kw.items()]
    one = f"{func}({', '.join(parts)})"
    if len(one) <= 96:
        return one
    pad = " " * 4
    return f"{func}(\n" + ",\n".join(pad + p for p in parts) + ",\n)"


def step(fn, args: tuple = (), kw: dict | None = None) -> str:
    """Code for a cleaning step `fn(ds, *args, **kw)` from econlab.cleaning."""
    kw = kw or {}
    params = list(inspect.signature(fn).parameters)[1:]
    named = dict(zip(params, args))
    named.update(kw)
    return f"ds, msg = {call(f'cleaning.{fn.__name__}', Raw('ds'), **named)}\nprint(msg)"


# --- data ------------------------------------------------------------------------------

def wdi_fetch(countries, indicators, start, end, groups: bool = False, target: str = "raw") -> str:
    lines = ["from econlab import worldbank",
             f"long = {call('worldbank.fetch_wdi', list(countries), list(indicators), int(start), int(end))}",
             f"{target}, {'labels' if target == 'raw' else 'new_labels'} = worldbank.to_wide(long)"]
    if groups:
        lines.append(f'{target} = {target}.merge(worldbank.country_info(), on="iso3", how="left")')
    return "\n".join(lines)


def imf_fetch(codes, countries, start, end, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import imf\n"
            f"{target}, {lab}, _, _ = {call('imf.fetch', list(codes), list(countries), int(start), int(end))}")


def fred_fetch(codes, start, end, freq, how, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import fred   # set FRED_API_KEY for the official API\n"
            f"{target}, {lab}, _, _ = {call('fred.fetch', list(codes), start, end, freq, how)}")


def oecd_fetch(codes, countries, start, end, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import oecd   # live=True skips the stored weekly copy\n"
            f"{target}, {lab}, _, _ = {call('oecd.fetch', list(codes), list(countries), int(start), int(end))}")


def oecd_query(url, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import oecd\n"
            f"{target}, {lab}, _, _ = {call('oecd.fetch_query', url)}")


def bls_fetch(ids, start, end, freq, how, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import bls   # set BLS_API_KEY for more requests a day\n"
            f"{target}, {lab}, _, _ = {call('bls.fetch', list(ids), int(start), end, freq, how)}")


def bls_states(measures, fips, start, end, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import bls   # set BLS_API_KEY for more requests a day\n"
            f"{target}, {lab}, _, _ = {call('bls.fetch_states', list(measures), list(fips) if fips else None, int(start), end)}")


def bea_nipa(table, lines, freq, start, end, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import bea   # needs BEA_API_KEY (free: https://apps.bea.gov/api/signup/)\n"
            f"{target}, {lab}, _, _ = {call('bea.nipa_fetch', table, [int(x) for x in lines], freq, int(start), end)}")


def bea_regional(table, lines, geo, start, end, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import bea   # needs BEA_API_KEY (free: https://apps.bea.gov/api/signup/)\n"
            f"{target}, {lab}, _, _ = {call('bea.regional_fetch', table, [str(x) for x in lines], geo, int(start), end)}")


def census_acs(indicators, extra, years, level, states, survey, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import census   # needs CENSUS_API_KEY (free: https://api.census.gov/data/key_signup.html)\n"
            f"{target}, {lab}, _, _ = {call('census.acs', list(indicators), list(extra), tuple(int(y) for y in years), level, list(states) if states else None, survey)}")


def census_cbp(variables, years, level, states, target: str = "raw") -> str:
    lab = "labels" if target == "raw" else "new_labels"
    return ("from econlab import census   # needs CENSUS_API_KEY (free: https://api.census.gov/data/key_signup.html)\n"
            f"{target}, {lab}, _, _ = {call('census.cbp', list(variables), tuple(int(y) for y in years), level, list(states) if states else None)}")


def merge_step(fetch_new: str, time: str, entity: str | None, how: str, source: str) -> str:
    """Code for adding downloaded data to the current dataset."""
    return (fetch_new + "\n"
            + f"ds, msg = {call('merge_data', Raw('ds'), Raw('new'), time, entity, Raw('new_labels'), how=how, source=source)}\n"
            "print(msg)")


def transform_step(col: str, kind: str, k: int = 1) -> str:
    return (f"values, name, label = {call('transform', Raw('ds'), col, kind, int(k))}\n"
            "ds = Dataset(ds.df.assign(**{name: values}), ds.time, ds.entity,\n"
            "             {**ds.labels, name: label}, ds.source)")


def drop_step(cols: list[str]) -> str:
    return (f"ds = Dataset(ds.df.drop(columns={lit(list(cols))}), ds.time, ds.entity,\n"
            f"             {{k: v for k, v in ds.labels.items() if k not in {lit(list(cols))}}}, ds.source)")


def reshape_long_step(ids, vname, pname) -> str:
    return (f"long = {call('cleaning.wide_to_long', Raw('ds.df'), list(ids), vname, pname)}\n"
            f"ds = Dataset(prepare(long, {pname!r}, {ids[0]!r}), {pname!r}, {ids[0]!r}, {{}}, ds.source)")


def reshape_wide_step(idx, names, values, time, entity) -> str:
    return (f"wide = {call('cleaning.long_to_wide', Raw('ds.df'), list(idx), names, values)}\n"
            f"ds = Dataset(prepare(wide, {time!r}, {entity!r}), {time!r}, {entity!r}, {{}}, ds.source)")


# --- models ----------------------------------------------------------------------------
# Each returns a block that assigns the result to __OUT__, mirroring the page exactly.

def _filter(entity, time, units=None, one_unit=None, years=None) -> list[str]:
    lines = ["d = ds.df"]
    if one_unit is not None:
        lines.append(f"d = d[d[{entity!r}] == {lit(one_unit)}]")
    if units:
        lines.append(f"d = d[d[{entity!r}].isin({lit(list(units))})]")
    if years:
        lines.append(f"d = d[d[{time!r}].between({lit(years[0])}, {lit(years[1])})]")
    return lines


def ols_code(ds, y, xs, cov, hac, constant, sample="All", years=None) -> str:
    lines = _filter(ds.entity, ds.time, one_unit=None if sample == "All" else sample, years=years)
    lines.append(f"{OUT} = " + call("models.ols", Raw("d"), y, list(xs), cov, hac or None,
                                    groups=ds.entity, constant=constant))
    return "\n".join(lines)


def panel_code(ds, y, xs, model, cov, units=None, years=None) -> str:
    lines = _filter(ds.entity, ds.time, units=units, years=years)
    lines.append(f"{OUT} = " + call("models.panel", Raw("d"), ds.entity, ds.time, y, list(xs),
                                    model, cov))
    return "\n".join(lines)


def iv_code(ds, y, endog, instr, exog, cov, sample="All", estimator="2sls", fe=False,
            time_effects=False) -> str:
    lines = _filter(ds.entity, ds.time, one_unit=None if sample == "All" else sample)
    if fe:
        lines.append(f"{OUT} = " + call("inference.panel_iv", Raw("d"), ds.entity, ds.time, y, list(endog),
                                        list(instr), list(exog), cov, time_effects=time_effects,
                                        estimator=estimator))
        return "\n".join(lines)
    if estimator.startswith("fuller"):
        lines.append(f"{OUT} = " + call("inference.fuller_liml", Raw("d"), y, list(endog), list(instr),
                                        list(exog), float(estimator.replace("fuller", "") or 1), cov,
                                        ds.entity))
        return "\n".join(lines)
    extra = {} if estimator == "2sls" else {"estimator": estimator}
    lines.append(f"{OUT} = " + call("advanced.iv2sls", Raw("d"), y, list(endog), list(instr),
                                    list(exog), cov, ds.entity, **extra))
    return "\n".join(lines)


def quantile_code(ds, y, xs, qs) -> str:
    return f"{OUT} = " + call("advanced.quantile_reg", Raw("ds.df"), y, list(xs), tuple(qs))


def did_code(ds, y, controls, treated, start, tcol, method, window) -> str:
    return f"{OUT} = " + call("advanced.did", Raw("ds.df"), ds.entity, ds.time, y, list(controls),
                              list(treated) if treated else None, start, tcol, method, int(window))


def _series(ds, unit, cols, complete=False) -> list[str]:
    t = ds.time
    lines = [f"d = ds.series({lit(unit)})[{lit([t, *cols])}]"]
    lines.append(f"d = models.complete_rows(d, {lit([t, *cols])})" if complete else "d = d.dropna()")
    lines.append(f"if gaps(d[{t!r}]):\n    d = longest_run(d, {t!r})  # longest unbroken stretch")
    return lines


def ardl_code(ds, unit, y, xs, maxlag, maxorder, ic, trend, case, fixed) -> str:
    lines = _series(ds, unit, [y, *xs], complete=True)
    lines.append(f"{OUT} = " + call("models.ardl", Raw("d"), y, list(xs), int(maxlag), int(maxorder),
                                    ic, trend, case, fixed))
    return "\n".join(lines)


def var_code(ds, unit, cols, maxlags, ic, fixed, trend, steps) -> str:
    lines = _series(ds, unit, list(cols))
    lines.append(f"{OUT} = " + call("advanced.var_model", Raw("d"), list(cols), int(maxlags), ic,
                                    int(fixed) or None, trend, int(steps)))
    return "\n".join(lines)


def arima_code(ds, unit, y, order, maxp, maxq, steps, alpha) -> str:
    lines = _series(ds, unit, [y])
    lines.append(f"{OUT} = " + call("advanced.arima", Raw(f"d.set_index({ds.time!r})[{y!r}]"),
                                    tuple(order) if order else None, int(maxp), int(maxq),
                                    steps=int(steps), alpha=float(alpha)))
    return "\n".join(lines)


def dpanel_code(ds, y, xs, kw: dict) -> str:
    return f"{OUT} = " + call("dpanel.dynamic_gmm", Raw("ds.df"), ds.entity, ds.time, y, list(xs),
                              **{k: (tuple(v) if isinstance(v, list) and k == "gmm_lags" else v)
                                 for k, v in kw.items()})


def staggered_code(ds, y, tk: dict, control, covs, bootstrap) -> str:
    return f"{OUT} = " + call("causal.callaway_santanna", Raw("ds.df"), ds.entity, ds.time, y,
                              control=control, covariates=list(covs) or None,
                              bootstrap=int(bootstrap), **tk)


def rdd_code(ds, y, run, kw: dict) -> str:
    return f"{OUT} = " + call("causal.rd", Raw("ds.df"), y, run, **kw)


def synth_code(ds, y, kw: dict) -> str:
    return f"{OUT} = " + call("causal.synth", Raw("ds.df"), ds.entity, ds.time, y, **kw)


def vecm_code(ds, unit, cols, rank, k_ar_diff, det, steps) -> str:
    lines = _series(ds, unit, list(cols))
    lines.append(f"{OUT} = " + call("inference.vecm", Raw(f"d[{lit(list(cols))}].reset_index(drop=True)"),
                                    list(cols), int(rank), int(k_ar_diff), det, steps=int(steps)))
    return "\n".join(lines)


def pardl_code(ds, y, xs, p, q, estimator, cov) -> str:
    return f"{OUT} = " + call("pardl.panel_ardl", Raw("ds.df"), ds.entity, ds.time, y, list(xs),
                              int(p), int(q), estimator, cov)


# What to save for each model in the script.
SAVE = {
    "ols": ["{v}.table", "{v}.stats", "{v}.diagnostics"],
    "panel": ["{v}.table", "{v}.stats"],
    "iv": ["{v}.table", "{v}.first_stage", "{v}.tests"],
    "quantile": ["{v}.wide"],
    "did": ["{v}.estimate", "{v}.table", "{v}.trends", "{v}.event"],
    "ardl": ["{v}.table", "{v}.long_run", "{v}.ecm", "{v}.diagnostics"],
    "var": ["{v}.granger", "{v}.irf", "{v}.fevd"],
    "arima": ["{v}.table", "{v}.forecast"],
    "dpanel": ["{v}.table", "{v}.tests", "{v}.instruments"],
    "staggered": ["{v}.overall", "{v}.event", "{v}.att_gt", "{v}.tests"],
    "rdd": ["{v}.estimate", "{v}.sensitivity", "{v}.placebo", "{v}.density", "{v}.bins"],
    "synth": ["{v}.weights", "{v}.path", "{v}.balance", "{v}.tests", "{v}.placebo_table"],
    "vecm": ["{v}.beta", "{v}.alpha", "{v}.short_run", "{v}.weak_exog", "{v}.irf", "{v}.forecast"],
    "pardl": ["{v}.long_run", "{v}.short_run", "{v}.units", "{v}.tests"],
}
FIGURE = {
    "did": "figures.event_study({v}.event)",
    "var": "figures.irf_grid({v}.irf, list({v}.data.columns), ds.labels, size=(7, 6))",
    "arima": "figures.forecast({v}.fitted, {v}.forecast)",
    "quantile": "figures.quantile_process({v}.wide, {v}.ols, {v}.wide['variable'].iloc[-1])",
    "ardl": "figures.cusum(models.cusum({v}.ardl))",
}


# --- the script ------------------------------------------------------------------------

def _valid(entry: dict, ds) -> bool:
    """A model can be replayed if it ran on this dataset and its steps are still applied."""
    o = ds.origin or {}
    steps = tuple(entry.get("steps", ()))
    return entry.get("origin") == o.get("id") and tuple(ds.steps[:len(steps)]) == steps


def script(ds, models_run: dict, pins: list[dict], table_spec: dict | None = None,
           rq: dict | None = None, fig_style: dict | None = None) -> tuple[str, list[str]]:
    """The replication script, and notes on anything that could not be included."""
    o = ds.origin or {}
    notes = []
    today = dt.date.today().isoformat()
    head = [
        f'"""Replication script generated by EconLab on {today}.',
        "",
    ]
    if rq:
        head += [f"Research question: {rq.get('question', '')}", ""]
    head += [
        "Reproduces the data preparation, every model and the publication outputs.",
        "",
        "    pip install -r requirements.txt",
        "    python analysis.py",
        "",
        "Results are written to output/.",
        '"""',
        "",
        "from pathlib import Path",
        "",
        "import pandas as pd",
        "",
        "from econlab import advanced, cleaning, figures, models, publish",
        "from econlab import causal, dpanel, inference, pardl",
        "from econlab.data import Dataset, gaps, longest_run, merge_data, prepare, transform",
        "",
        "HERE = Path(__file__).resolve().parent",
        'OUT = HERE / "output"',
        'for sub in ("tables", "figures", "results"):',
        "    (OUT / sub).mkdir(parents=True, exist_ok=True)",
        "",
        "",
        "def save_csv(obj, name):",
        '    """Save a result table (if there is one)."""',
        "    if isinstance(obj, pd.DataFrame) and not obj.empty:",
        '        obj.to_csv(OUT / "results" / f"{name}.csv")',
        "",
        "",
        "# 1. Data " + "-" * 80,
        f"# Source: {o.get('source', ds.source)}",
        "# The exact data used are in data/raw_data.parquet (and .csv, for reading).",
    ]
    if o.get("fetch"):
        head.append("# To download them again from the World Bank instead (values may have been revised since):")
        head += ["#   " + ln for ln in o["fetch"].splitlines()]
    head += [
        'raw = pd.read_parquet(HERE / "data" / "raw_data.parquet")',
        f"LABELS = {lit(dict(o.get('labels', {})))}",
        f"ds = Dataset(raw, time={o.get('time')!r}, entity={o.get('entity')!r}, labels=LABELS,",
        f"             source={o.get('source', '')!r})",
        "",
    ]
    body = []
    # Models, placed after the cleaning step they followed.
    blocks = []      # (position, code)
    names = {}
    for kind, m in models_run.items():
        if not _valid(m, ds):
            notes.append(f"{m['title']}: estimated on an earlier version of the data (later undone "
                         "or replaced), so it is not in the script. Re-run it to include it.")
            continue
        v = kind if kind not in ("var", "dpanel", "pardl") else f"{kind}_res"  # not a module name
        names[kind] = v
        code = m["code"].replace(OUT, v)
        save = "\n".join(f'save_csv({s.format(v=v)}, "{kind}_{s.split(".")[-1]}")' for s in SAVE.get(kind, []))
        fig = FIGURE.get(kind)
        figcode = ""
        if fig:
            figcode = (f"with figures.style(**FIG_STYLE):\n"
                       f"    fig = {fig.format(v=v)}\n"
                       f'    (OUT / "figures" / "{kind}.pdf").write_bytes(figures.save(fig, "pdf"))\n'
                       f"with figures.style(**FIG_STYLE):\n"
                       f"    fig = {fig.format(v=v)}\n"
                       f'    (OUT / "figures" / "{kind}.png").write_bytes(figures.save(fig, "png", 300))')
        blocks.append((len(m["steps"]), f"# {m['title']}\n{code}\nprint({v!r}, 'done')\n{save}"
                       + (f"\n{figcode}" if figcode else "")))
    pin_vars = []
    for j, p in enumerate(pins):
        if not _valid(p, ds):
            notes.append(f"Table column(s) from {p['title']}: estimated on an earlier version of the "
                         "data, so left out of the script.")
            pin_vars.append(None)
            continue
        v = f"m{j + 1}"
        pin_vars.append(v)
        blocks.append((len(p["steps"]), f"# For the publication table: {p['title']}\n"
                       + p["code"].replace(OUT, v)))

    steps = list(ds.steps)
    body.append("# 2. Data preparation and models, in the order they were done " + "-" * 30)
    for i in range(len(steps) + 1):
        for pos, code in blocks:
            if pos == i:
                body += [code, ""]
        if i < len(steps):
            body += [f"# Step {i + 1}", steps[i], ""]
    body += ['ds.df.to_csv(OUT / "analysis_data.csv", index=False)', ""]

    # Publication table
    spec = table_spec or {}
    order = spec.get("order") or [(j, k) for j, p in enumerate(pins) for k in range(len(p["cols"]))]
    cols = []
    for j, k in order:
        if j < len(pins) and pin_vars[j]:
            kw = dict(pins[j]["cols"][k])
            name = spec.get("names", {}).get(f"{j}:{k}")
            if name:
                kw["name"] = name
            cols.append(call("publish.column_from", pins[j]["kind"], Raw(pin_vars[j]),
                             Raw("ds.labels"), **kw))
    if cols:
        body.append("# 3. Publication table " + "-" * 70)
        body.append("columns = [\n" + ",\n".join("    " + c.replace("\n", "\n    ") for c in cols) + ",\n]")
        body.append("table = " + call("publish.regression_table", Raw("columns"), Raw("ds.labels"),
                                      second=spec.get("second", "se"), digits=spec.get("digits", 3),
                                      stars=spec.get("stars", "*** p<0.01, ** p<0.05, * p<0.1"),
                                      title=spec.get("title", ""), notes=spec.get("notes", ""),
                                      drop=tuple(spec.get("drop", ()))))
        body += ['(OUT / "tables" / "table.tex").write_text(publish.to_latex(table), encoding="utf-8")',
                 '(OUT / "tables" / "table.html").write_text(publish.to_html(table), encoding="utf-8")',
                 '(OUT / "tables" / "table.md").write_text(publish.to_markdown(table), encoding="utf-8")',
                 '(OUT / "tables" / "table.docx").write_bytes(publish.to_docx(table))',
                 '(OUT / "tables" / "table.csv").write_bytes(publish.to_csv(table))',
                 '(OUT / "tables" / "table.xlsx").write_bytes(publish.to_xlsx(table))',
                 '(OUT / "tables" / "table.pdf").write_bytes(publish.to_pdf(table))',
                 "with figures.style(**FIG_STYLE):",
                 "    fig = figures.coef_plot(columns, ds.labels)",
                 '    (OUT / "figures" / "coefficients.pdf").write_bytes(figures.save(fig, "pdf"))',
                 "print(publish.to_frame(table).to_string())", ""]
    body.append('print("Done. Results are in", OUT)')
    style = fig_style or {"font": "Serif (Times-like)", "palette": "Colour"}
    head.insert(head.index("def save_csv(obj, name):") - 1, f"FIG_STYLE = {lit(style)}\n")
    return "\n".join(head + body) + "\n", notes


def commit() -> str:
    """The git commit of this app, so the script installs the same code."""
    import subprocess
    from pathlib import Path
    try:
        root = Path(__file__).resolve().parent.parent
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "main"
    except Exception:
        return "main"


def requirements(sha: str | None = None) -> str:
    sha = sha or commit()
    pins = []
    for pkg in ("pandas", "numpy", "scipy", "statsmodels", "linearmodels", "matplotlib",
                "python-docx", "pyarrow", "requests", "openpyxl", "rdrobust", "rddensity"):
        try:
            pins.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pins.append(pkg)
    return (f"# EconLab at the exact version that produced these results\n"
            f"econlab @ git+{REPO}@{sha}\n" + "\n".join(pins) + "\n")


def readme(ds, rq, notes: list[str], files: list[str], sha: str) -> str:
    o = ds.origin or {}
    lines = ["# Replication package", "",
             f"Generated by EconLab on {dt.date.today().isoformat()} (code version `{sha[:10]}`).", ""]
    if rq:
        lines += ["## Research question", "", rq.get("question", ""), ""]
        if rq.get("context"):
            lines += [f"Sample: {rq['context']}", ""]
    lines += ["## How to reproduce", "",
              "Python 3.10 or newer:", "", "```", "pip install -r requirements.txt",
              "python analysis.py", "```", "",
              "Stata (16 or newer) and R versions of every model are included too: run "
              "`do analysis.do` in Stata or `source(\"analysis.R\")` in R from this folder. They "
              "read each model's exact estimation sample from `data/models/` and save all "
              "coefficients to `output/stata_coefficients.csv` / `output/r_coefficients.csv`. "
              "Coefficients match the Python results; standard errors can differ slightly where "
              "packages use different small-sample corrections.", "",
              "This reruns the data preparation and every model, and writes tables, figures and "
              "result files to `output/`. The package versions are pinned, so the numbers match "
              "the ones reported.", "",
              "## Data", "",
              f"- Source: {o.get('source', ds.source)}",
              "- `data/raw_data.parquet` (and `.csv`): the data exactly as loaded, before any "
              "cleaning.",
              "- `data/analysis_data.csv`: the data after the preparation steps, for checking.",
              "- `data/codebook.csv`: variable names and descriptions."]
    if o.get("fetch"):
        lines.append("- `analysis.py` shows, in comments, how to download the raw data again from "
                     "the World Bank API.")
    if ds.steps:
        lines += ["", f"The script applies {len(ds.steps)} preparation step(s) in order "
                      "(see section 2 of `analysis.py`)."]
    lines += ["", "## Files", ""] + [f"- `{f}`" for f in sorted(files)]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    lines += ["", "World Bank data: World Development Indicators, CC BY 4.0." if o.get("fetch") else ""]
    return "\n".join(lines).rstrip() + "\n"


def package(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(f"replication/{name}", data.encode("utf-8") if isinstance(data, str) else data)
    return buf.getvalue()


def codebook(ds) -> bytes:
    rows = [{"variable": c, "description": ds.labels.get(c, c),
             "non_missing": int(ds.df[c].notna().sum())} for c in ds.df.columns]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def origin_json(ds) -> str:
    o = {k: v for k, v in (ds.origin or {}).items() if k != "raw"}
    return json.dumps(o, indent=2, default=str)
