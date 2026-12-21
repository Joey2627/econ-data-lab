import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from econlab import codegen as cg
from econlab import figures as fg
from econlab import publish as pb
from econlab import statar
from econlab import ui

ui.header("Publish", "Journal-ready tables and figures, and a replication package with the data "
          "and code that reproduce every result.", image="card_ols.png", eyebrow="Publication")
ds = ui.require_dataset()
pins = st.session_state.setdefault("pins", [])
spec = st.session_state.setdefault("table_spec", {})
tab_t, tab_f, tab_r = st.tabs([":material/table: Regression tables", ":material/image: Figures",
                               ":material/inventory_2: Replication package"])

# --- Tables -------------------------------------------------------------------------------------
with tab_t:
    if not pins:
        st.info("No models in the table yet. Estimate a model (OLS, IV, quantile, panel, "
                "difference-in-differences, ARDL or ARIMA) and click **Add to publication table** "
                "below its results. Add several to compare them side by side.",
                icon=":material/push_pin:")
    else:
        flat = [(j, k, c) for j, p in enumerate(pins) for k, c in enumerate(p["columns"])]
        names = spec.setdefault("names", {})
        prev_order = spec.get("order") or [(j, k) for j, k, _ in flat]
        rank = {jk: i for i, jk in enumerate(prev_order)}
        editor = pd.DataFrame([{
            "key": f"{j}:{k}", "Include": (j, k) in rank, "Order": rank.get((j, k), len(rank) + i) + 1,
            "Heading": names.get(f"{j}:{k}", c.name), "Model": pins[j]["title"],
            "Dependent variable": c.depvar} for i, (j, k, c) in enumerate(flat)])
        st.markdown("##### Columns")
        ed = st.data_editor(editor, hide_index=True, width="stretch", key="pub_editor",
                            disabled=["key", "Model", "Dependent variable"],
                            column_config={"key": None,
                                           "Order": st.column_config.NumberColumn(min_value=1, step=1),
                                           "Heading": st.column_config.TextColumn(
                                               help="The column heading, e.g. 'Baseline' or 'FE'")})
        chosen = ed[ed["Include"]].sort_values("Order")
        order = [tuple(int(v) for v in s.split(":")) for s in chosen["key"]]
        names = {r["key"]: r["Heading"] for _, r in ed.iterrows()
                 if r["Heading"] != pins[int(r["key"].split(":")[0])]["columns"][int(r["key"].split(":")[1])].name}

        st.markdown("##### Layout")
        c1, c2, c3, c4 = st.columns(4)
        title = c1.text_input("Title", spec.get("title", "Regression results"))
        second = c2.selectbox("Below each coefficient", list(pb.SECOND), index=list(pb.SECOND).index(
            spec.get("second", "se")), format_func={"se": "Standard error", "t": "t-statistic",
                                                    "ci": "95% confidence interval", "p": "p-value",
                                                    "none": "Nothing"}.get)
        digits = c3.number_input("Decimals", 1, 6, spec.get("digits", 3))
        stars = c4.selectbox("Significance stars", list(pb.STAR_SETS),
                             index=list(pb.STAR_SETS).index(spec.get("stars", list(pb.STAR_SETS)[0])))
        all_vars = list(dict.fromkeys(v for j, k in order for v in pins[j]["columns"][k].coefs.index))
        c1, c2 = st.columns([1, 2])
        drop = c1.multiselect("Hide coefficients", all_vars, default=[v for v in spec.get("drop", [])
                                                                       if v in all_vars],
                              format_func=lambda v: "Constant" if v == "const" else ds.label(v))
        notes = c2.text_input("Extra note", spec.get("notes", ""),
                              placeholder="e.g. Data: World Bank WDI, 1995–2023.")
        spec.update(order=order, names=names, title=title, second=second, digits=int(digits),
                    stars=stars, drop=drop, notes=notes)

        if not order:
            st.warning("Include at least one column.")
        else:
            cols = []
            for j, k in order:
                c = pins[j]["columns"][k]
                if f"{j}:{k}" in names:
                    c = pb.Column(**{**c.__dict__, "name": names[f"{j}:{k}"]})
                cols.append(c)
            table = pb.regression_table(cols, ds.labels, drop=tuple(drop), second=second,
                                        digits=int(digits), stars=stars, title=title, notes=notes)
            st.markdown("##### Preview")
            with st.container(border=True):
                st.html(pb.to_html(table))
            c = st.columns(7)
            c[0].download_button("LaTeX (.tex)", pb.to_latex(table), "table.tex", "text/x-tex",
                                 icon=":material/description:", width="stretch")
            c[1].download_button("Word (.docx)", pb.to_docx(table), "table.docx",
                                 "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                 icon=":material/article:", width="stretch")
            c[5].download_button("PDF", lambda: pb.to_pdf(table), "table.pdf", "application/pdf",
                                 icon=":material/picture_as_pdf:", width="stretch")
            c[6].download_button("Excel", lambda: pb.to_xlsx(table), "table.xlsx",
                                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                 icon=":material/grid_on:", width="stretch")
            c[2].download_button("HTML", pb.to_html(table), "table.html", "text/html",
                                 icon=":material/code:", width="stretch")
            c[3].download_button("Markdown", pb.to_markdown(table), "table.md", "text/markdown",
                                 icon=":material/notes:", width="stretch")
            c[4].download_button("CSV", pb.to_csv(table), "table.csv", "text/csv",
                                 icon=":material/table:", width="stretch")
            with st.expander("LaTeX code"):
                st.code(pb.to_latex(table), language="latex")
            st.caption("LaTeX needs \\usepackage{booktabs} and \\usepackage{threeparttable}. The Word "
                       "file opens as an editable table in Times New Roman with journal rules.")
        if st.button("Clear the table", icon=":material/delete:"):
            st.session_state["pins"] = []
            st.session_state["table_spec"] = {}
            st.rerun()

# --- Figures ------------------------------------------------------------------------------------
with tab_f:
    lab = ds.label
    options = {}
    if pins:
        options["Coefficient plot (models in the publication table)"] = "coef"
    if st.session_state.get("did_out"):
        options["Difference-in-differences: event study"] = "event"
        options["Difference-in-differences: trends by group"] = "trends"
    if st.session_state.get("var_out") and st.session_state["var_out"][0] == "var":
        options["VAR: impulse responses"] = "irf"
    if st.session_state.get("ar_out"):
        options["ARIMA: forecast"] = "forecast"
    if st.session_state.get("qr_out"):
        options["Quantile regression: effect across quantiles"] = "quantile"
    if st.session_state.get("ardl_out"):
        options["ARDL: CUSUM stability test"] = "cusum"
    if ds.time:
        options["Data: a variable over time"] = "series"
    if not options:
        st.info("Run a model first; its figures appear here.")
    else:
        c1, c2 = st.columns([2, 1])
        which = options[c1.selectbox("Figure", list(options))]
        size_name = c2.selectbox("Size", list(fg.SIZES),
                                 index=2 if which == "irf" else 0)
        c1, c2, c3 = st.columns(3)
        font = c1.selectbox("Font", list(fg.FONTS))
        palette = c2.selectbox("Colours", list(fg.PALETTES))
        dpi = c3.select_slider("PNG resolution (dpi)", [150, 300, 600], 300)
        st.session_state["fig_style"] = {"font": font, "palette": palette}
        size = fg.SIZES[size_name]
        extra = {}
        if which == "quantile":
            o = st.session_state["qr_out"][0]
            xs_q = [v for v in o.wide["variable"].unique() if v != "const"]
            extra["x"] = st.selectbox("Variable", xs_q, format_func=lab)
        if which == "series":
            c1, c2 = st.columns(2)
            extra["var"] = c1.selectbox("Variable", ds.variables(), format_func=lab, key="fig_var")
            if ds.entity:
                extra["units"] = c2.multiselect("Units (up to 6)", ds.entities(), max_selections=6,
                                                default=ds.entities()[:3], key="fig_units")

        def make():
            if which == "coef":
                cols = [pins[j]["columns"][k] for j, k in (spec.get("order") or
                        [(j, k) for j, p in enumerate(pins) for k in range(len(p["cols"]))])]
                return fg.coef_plot(cols, ds.labels, size=size)
            if which == "event":
                o, y = st.session_state["did_out"]
                return fg.event_study(o.event, size=size, ylabel=f"Effect on {lab(y)}"[:45])
            if which == "trends":
                o, y = st.session_state["did_out"]
                st_ = o.data.loc[o.data["treated"] == 1, "first_treat"].dropna().unique()
                return fg.trends(o.trends, ds.time, st_[0] if len(st_) == 1 else None, size=size,
                                 ylabel=lab(y))
            if which == "irf":
                o = st.session_state["var_out"][1]
                return fg.irf_grid(o.irf, list(o.data.columns), ds.labels, size=size)
            if which == "forecast":
                o, y = st.session_state["ar_out"][0], st.session_state["ar_out"][1]
                return fg.forecast(o.fitted, o.forecast, st.session_state["ar_out"][4], size=size,
                                   ylabel=lab(y))
            if which == "quantile":
                o = st.session_state["qr_out"][0]
                return fg.quantile_process(o.wide, o.ols, extra["x"], size=size, label=lab(extra["x"]))
            if which == "cusum":
                from econlab import models
                o = st.session_state["ardl_out"][0]
                cs = models.cusum(o.ardl)
                times = st.session_state["ardl_out"][3]
                x = [times[i] for i in cs["row"]] if len(times) > cs["row"].max() else None
                return fg.cusum(cs, x, size=size)
            return fg.series(ds.df, ds.time, extra["var"], ds.entity, extra.get("units") or None,
                             size=size, ylabel=lab(extra["var"]))

        try:
            with fg.style(font, palette):
                preview = fg.save(make(), "png", 200)
            l, m, r = st.columns([1, 3, 1]) if size[0] < 5 else (None, st.container(), None)
            with m:
                st.image(preview, width="stretch" if size[0] >= 5 else "content")
            c = st.columns(3)
            for col, fmt, mime in zip(c, ("pdf", "svg", "png"),
                                      ("application/pdf", "image/svg+xml", "image/png")):
                with fg.style(font, palette):
                    data = fg.save(make(), fmt, dpi)
                col.download_button(f"{fmt.upper()}" + (f" ({dpi} dpi)" if fmt == "png" else " (vector)"),
                                    data, f"figure_{which}.{fmt}", mime, width="stretch",
                                    icon=":material/download:")
            st.caption("PDF and SVG are vector graphics: they stay sharp at any size and are what "
                       "most journals ask for. Fonts are embedded.")
        except Exception as err:
            st.error(f"Could not draw this figure: {err}")

# --- Replication package ----------------------------------------------------------------------
GETTERS = {
    "ols": lambda: st.session_state.get("ols_out"),
    "panel": lambda: (st.session_state.get("pn_out") or [None, None])[1]
    if (st.session_state.get("pn_out") or ["x"])[0] == "fit" else None,
    "iv": lambda: (st.session_state.get("iv_out") or [None])[0],
    "quantile": lambda: (st.session_state.get("qr_out") or [None])[0],
    "did": lambda: (st.session_state.get("did_out") or [None])[0],
    "ardl": lambda: (st.session_state.get("ardl_out") or [None])[0],
    "var": lambda: (st.session_state.get("var_out") or [None, None])[1]
    if (st.session_state.get("var_out") or ["x"])[0] == "var" else None,
    "arima": lambda: (st.session_state.get("ar_out") or [None])[0],
}
COMPARE = {"ols": ("table", "Coefficient"), "panel": ("table", "Coefficient"),
           "iv": ("table", "Coefficient"), "quantile": ("wide", "coef"),
           "did": ("table", "Coefficient"), "ardl": ("long_run", "Coefficient"),
           "var": ("granger", "F statistic"), "arima": ("forecast", "forecast")}


def run_script(files: dict) -> tuple[bool, str, dict]:
    """Run the generated script in a fresh folder; return (ok, log, output files)."""
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, data in files.items():
            p = tmp / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        env = {**os.environ, "PYTHONPATH": str(root), "MPLBACKEND": "Agg"}
        r = subprocess.run([sys.executable, "-X", "utf8", "analysis.py"], cwd=tmp,
                           env=env, capture_output=True, text=True, timeout=300)
        outs = {}
        if (tmp / "output").exists():
            for p in (tmp / "output").rglob("*"):
                if p.is_file():
                    outs[str(p.relative_to(tmp)).replace("\\", "/")] = p.read_bytes()
        return r.returncode == 0, (r.stdout + "\n" + r.stderr)[-4000:], outs


def verify(outs: dict, models_run: dict) -> list[dict]:
    import io
    rows = []
    for kind, m in models_run.items():
        obj = GETTERS[kind]()
        attr, col = COMPARE[kind]
        f = f"output/results/{kind}_{attr}.csv"
        if obj is None or f not in outs:
            continue
        mine = getattr(obj, attr)
        theirs = pd.read_csv(io.BytesIO(outs[f]))
        a = pd.to_numeric(mine[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(theirs[col], errors="coerce").to_numpy(dtype=float)
        same = len(a) == len(b) and np.allclose(a, b, rtol=1e-7, atol=1e-10, equal_nan=True)
        rows.append({"Result": m["title"], "Compared": f"{len(a)} values of {col.lower()}",
                     "Reproduced exactly?": "✅ Yes" if same else "❌ No"})
    return rows


with tab_r:
    if ds.origin is None:
        st.warning("This data was loaded before reproducibility tracking was available. Load it "
                   "again from the Data page so every step can be recorded.")
        st.page_link(ui.DATA_PAGE, label="Go to Data", icon=":material/database:")
    else:
        models_run = st.session_state.get("recipe_models", {})
        sha = cg.commit()
        code, notes = cg.script(ds, models_run, pins, spec if pins else None, ui.get_rq(),
                                st.session_state.get("fig_style"))
        sr_files, sr_skipped = statar.build({k: m for k, m in models_run.items() if cg._valid(m, ds)},
                                            ds.labels, ui.get_rq())
        c1, c2, c3 = st.columns(3)
        c1.metric("Preparation steps", len(ds.steps))
        c2.metric("Models", sum(cg._valid(m, ds) for m in models_run.values()))
        c3.metric("Table columns", sum(len(p["cols"]) for p in pins if cg._valid(p, ds)))
        for n in notes:
            st.warning(n)
        st.markdown("The package contains the raw data, `analysis.py` (data preparation, every model "
                    "and the publication outputs, in the order you did them), **`analysis.do` for "
                    "Stata and `analysis.R` for R** (the same models, on each model's exact "
                    "estimation sample), pinned package versions, a codebook and a README. "
                    "**Build** runs the Python script from scratch and checks it reproduces your "
                    "results before you download it.")
        if st.button("Build and verify the replication package", type="primary",
                     icon=":material/inventory_2:"):
            raw = ds.origin["raw"]
            files = {
                "analysis.py": code,
                "requirements.txt": cg.requirements(sha),
                "data/raw_data.parquet": raw.to_parquet(index=False),
                "data/raw_data.csv": raw.to_csv(index=False),
                "data/codebook.csv": cg.codebook(ds),
                "data/provenance.json": cg.origin_json(ds),
            }
            with st.spinner("Running analysis.py from scratch..."):
                try:
                    ok, log, outs = run_script({k: v for k, v in files.items()
                                                if k.startswith("data/") or k == "analysis.py"})
                except subprocess.TimeoutExpired:
                    ok, log, outs = False, "The script took longer than 5 minutes.", {}
            checks = verify(outs, {k: m for k, m in models_run.items() if cg._valid(m, ds)}) if ok else []
            if "output/analysis_data.csv" in outs:
                files["data/analysis_data.csv"] = outs.pop("output/analysis_data.csv")
            files.update(outs)
            files.update(sr_files)
            files["README.md"] = cg.readme(ds, ui.get_rq(), notes, list(files) + ["README.md"], sha)
            st.session_state["repl"] = {"zip": cg.package(files), "ok": ok, "log": log,
                                        "checks": checks, "files": sorted(files)}
        rp = st.session_state.get("repl")
        if rp:
            if rp["ok"]:
                good = all(c["Reproduced exactly?"].startswith("✅") for c in rp["checks"])
                (st.success if good else st.warning)(
                    "The script ran from scratch and " + (
                        f"reproduced all {len(rp['checks'])} result(s) exactly." if good and rp["checks"]
                        else "finished." if good else "some results differ; see below."))
                if rp["checks"]:
                    st.dataframe(pd.DataFrame(rp["checks"]), hide_index=True, width="stretch")
            else:
                st.error("The script stopped with an error, so the package may be incomplete.")
                st.code(rp["log"], language=None)
            st.download_button("Download replication package (.zip)", rp["zip"],
                               "replication_package.zip", "application/zip", type="primary",
                               icon=":material/download:")
            with st.expander(f"Files in the package ({len(rp['files'])})"):
                st.code("\n".join(f"replication/{f}" for f in rp["files"]), language=None)
        st.markdown("##### Code")
        langs = [":material/code: Python"] + ([":material/data_object: Stata", ":material/functions: R"]
                                               if sr_files else [])
        tabs = st.tabs(langs)
        with tabs[0]:
            st.download_button("Download analysis.py", code, "analysis.py", "text/x-python",
                               icon=":material/download:")
            st.code(code, language="python", line_numbers=True)
        if sr_files:
            data_zip = cg.package({k: v for k, v in sr_files.items()})
            with tabs[1]:
                st.caption("Built-in Stata commands where possible (regress, xtreg, ivregress, qreg, "
                           "var, arima); reghdfe, xtscc, ardl and estout are installed from SSC only "
                           "when a model needs them. Coefficients match EconLab's; standard errors "
                           "can differ slightly where Stata applies other small-sample corrections, "
                           "as noted in the code.")
                c1, c2 = st.columns(2)
                c1.download_button("Download analysis.do", sr_files["analysis.do"], "analysis.do",
                                   "text/plain", icon=":material/download:", width="stretch")
                c2.download_button("Do-file, R script and model data (.zip)", data_zip,
                                   "stata_r_code.zip", "application/zip",
                                   icon=":material/folder_zip:", width="stretch")
                st.code(sr_files["analysis.do"], language="stata", line_numbers=True)
            with tabs[2]:
                st.caption("Uses lm + sandwich/lmtest, fixest, plm, ivreg, quantreg, ARDL, vars and "
                           "forecast; missing packages are installed on first run.")
                c1, c2 = st.columns(2)
                c1.download_button("Download analysis.R", sr_files["analysis.R"], "analysis.R",
                                   "text/plain", icon=":material/download:", width="stretch")
                c2.download_button("Do-file, R script and model data (.zip)", data_zip,
                                   "stata_r_code.zip", "application/zip", key="sr_zip_r",
                                   icon=":material/folder_zip:", width="stretch")
                st.code(sr_files["analysis.R"], language="r", line_numbers=True)
        if sr_skipped:
            st.caption("Not in the Stata/R code (estimated before this feature; re-run to include): "
                       + "; ".join(sr_skipped))

ui.footer()
