"""Publication-ready regression tables (like Stata's esttab or R's stargazer).

A *column* is one model: coefficients, standard errors, p-values, extra rows
(fixed effects: Yes/No) and statistics (N, R²). `regression_table` lines up
several columns; the `to_*` functions export the result. No Streamlit here.
"""

from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from econlab.interpret import plural


@dataclass
class Column:
    name: str                 # heading, e.g. "OLS" or "FE"
    depvar: str               # dependent variable (label)
    coefs: pd.DataFrame       # index: variable; Coefficient, Std. error, p-value (+ t or z)
    extra: dict = field(default_factory=dict)   # e.g. {"Country fixed effects": "Yes"}
    stats: dict = field(default_factory=dict)   # e.g. {"Observations": 432, "R²": 0.15}
    se_note: str = ""         # e.g. "robust (HC1)"
    kind: str = ""


# --- columns from estimation results ------------------------------------------------------

def _coefs(t: pd.DataFrame) -> pd.DataFrame:
    stat = next((c for c in ("t", "z") if c in t.columns), None)
    keep = ["Coefficient", "Std. error", "p-value"] + ([stat] if stat else [])
    out = t[keep].copy()
    if stat:
        out = out.rename(columns={stat: "stat"})
    else:
        out["stat"] = out["Coefficient"] / out["Std. error"]
    return out


def column_from(kind: str, out, labels: dict | None = None, depvar: str = "", name: str = "",
                se_note: str = "", **kw) -> Column:
    """Build a table column from any regression-type result in EconLab."""
    labels = labels or {}
    dv = labels.get(depvar, depvar)
    if kind == "ols":
        s = out.stats["Value"]
        return Column(name or "OLS", dv, _coefs(out.table), {},
                      {"Observations": out.nobs, "R²": s["R-squared"],
                       "Adjusted R²": s["Adjusted R-squared"]}, se_note, kind)
    if kind == "iv":
        s = out.stats["Value"]
        fs = out.first_stage["First-stage F"]
        return Column(name or "2SLS", dv, _coefs(out.table),
                      {"Instrumented": ", ".join(labels.get(i, i) for i in out.first_stage.index)},
                      {"Observations": out.nobs,
                       **({"R²": s["R-squared"]} if "R-squared" in s else
                          {"Within R²": s.get("R-squared (within)", float("nan"))}),
                       "First-stage F (min.)": float(fs.min())}, se_note, kind)
    if kind == "quantile":
        q = kw.get("q") or min(out.tables, key=lambda v: abs(v - 0.5))
        return Column(name or f"Q({q:g})", dv, _coefs(out.tables[q]), {},
                      {"Observations": out.nobs, "Pseudo R²": out.pseudo_r2[q]}, se_note, kind)
    if kind == "panel":
        model = kw.get("model", "fe")
        entity, time = kw.get("entity", "Unit"), kw.get("time", "Period")
        s = out.stats["Value"]
        r2 = s.get("R-squared (within)") if model in ("fe", "twfe", "te", "fd") else s.get("R-squared")
        short = {"fe": "FE", "twfe": "Two-way FE", "re": "RE", "pooled": "Pooled OLS",
                 "te": "Time FE", "between": "Between", "fd": "First diff."}.get(model, model)
        return Column(name or short, dv, _coefs(out.table),
                      {f"{entity.title()} fixed effects": "Yes" if model in ("fe", "twfe") else "No",
                       f"{time.title()} fixed effects": "Yes" if model in ("twfe", "te") else "No"},
                      {"Observations": out.nobs, "R²" + (" (within)" if model in ("fe", "twfe", "te")
                                                          else ""): r2,
                       plural(entity).title(): out.entities}, se_note, kind)
    if kind == "did":
        entity, time = kw.get("entity", "Unit"), kw.get("time", "Period")
        t = _coefs(out.table).rename(index={"D": "Treated × post", "treated × post": "Treated × post",
                                            "treated": "Treated", "post": "Post"})
        s = out.stats["Value"]
        twfe = out.method == "twfe"
        return Column(name or ("DiD (TWFE)" if twfe else "DiD"), dv, t,
                      {f"{entity.title()} fixed effects": "Yes" if twfe else "No",
                       f"{time.title()} fixed effects": "Yes" if twfe else "No"},
                      {"Observations": out.nobs, "Treated units": int(s["Treated units"]),
                       "Control units": int(s["Control units"])}, se_note or "Clustered by unit", kind)
    if kind == "ardl":
        part = kw.get("part", "long")
        if part == "long":
            t = _coefs(out.long_run)
            e = _coefs(out.ecm)
            e.index = ["Error-correction term"]
            t = pd.concat([t, e])
        else:
            t = _coefs(out.table)
        return Column(name or ("ARDL long run" if part == "long" else "ARDL short run"), dv, t,
                      {"Model": out.stats.loc["Model", "Value"]},
                      {"Observations": int(out.stats.loc["Observations", "Value"]),
                       "Bounds F": out.bounds["F statistic"]}, se_note, kind)
    if kind == "var":
        eq = kw.get("equation") or out.result.names[0]
        r = out.result
        t = pd.DataFrame({"Coefficient": r.params[eq], "Std. error": r.stderr[eq],
                          "p-value": r.pvalues[eq], "stat": r.tvalues[eq]})
        t.index = [_var_term(i, labels) for i in t.index]
        return Column(name or labels.get(eq, eq)[:24], labels.get(eq, eq), t,
                      {"Lags": str(out.lag)}, {"Observations": int(r.nobs)}, se_note, kind)
    if kind == "iv_ols":   # the OLS column next to an IV estimate
        return Column(name or "OLS", dv, _coefs(out.ols_table), {},
                      {"Observations": out.nobs}, se_note, "ols")
    if kind == "arima":
        return Column(name or out.stats.loc["Model", "Value"].split(" ")[0], dv, _coefs(out.table),
                      {}, {"Observations": int(out.stats.loc["Observations", "Value"]),
                           "AIC": float(out.stats.loc["AIC", "Value"])}, se_note, kind)
    if kind == "staggered":
        t = out.overall.rename(columns={"z": "stat"})[["Coefficient", "Std. error", "p-value", "stat"]]
        t = t.iloc[:1].rename(index={t.index[0]: "ATT (Callaway-Sant'Anna)"})
        s = out.stats["Value"]
        return Column(name or "CS DiD", dv, t, {"Comparison group": str(s.get("Comparison group", ""))},
                      {"Observations": int(s.get("Observations", 0)), "Units": int(s.get("Units", 0)),
                       "Cohorts": int(s.get("Treatment cohorts", 0))},
                      se_note or "Clustered by unit", kind)
    if kind == "rdd":
        e = out.estimate
        conv, rob = e.loc["Conventional"], e.loc["Robust"]
        t = pd.DataFrame({"Coefficient": [conv["Coefficient"]], "Std. error": [rob["Std. error"]],
                          "p-value": [rob["p-value"]], "stat": [rob["z"]]},
                         index=["RD estimate" if not out.fuzzy else "RD estimate (fuzzy)"])
        s = out.stats["Value"]
        h = out.h if np.isscalar(out.h) else float(np.mean(out.h))
        return Column(name or "RD", dv, t, {"Polynomial": f"Local {'linear' if out.p == 1 else 'quadratic'}",
                                            "Kernel": out.kernel.title()},
                      {"Observations": int(s["Observations"]),
                       "Effective obs.": int(s["Effective obs. left (within h)"]
                                             + s["Effective obs. right (within h)"]),
                       "Bandwidth": float(h)},
                      se_note or "Robust bias-corrected (CCT 2014)", kind)
    if kind == "dpanel":
        t = _coefs(out.table)
        t = t[~t.index.str.startswith("year_")]
        entity = kw.get("entity", "Unit")
        T = out.tests.set_index("Test")["p-value"]
        pick = lambda key: next((float(v) for k, v in T.items() if k.startswith(key)), None)
        st = {"Observations": out.nobs, plural(entity).title(): out.n_groups,
              "Instruments": out.n_instruments}
        for lab, key in (("AR(2) p-value", "Arellano-Bond AR(2)"), ("Hansen p-value", "Hansen J")):
            v = pick(key)
            if v is not None:
                st[lab] = v
        has_t = any(out.table.index.str.startswith("year_"))
        return Column(name or ("System GMM" if out.method == "system" else "Difference GMM"), dv, t,
                      {f"{kw.get('time', 'Period').title()} fixed effects": "Yes" if has_t else "No"},
                      st, se_note or ("Windmeijer-corrected" if out.steps == "two" else "Robust"), kind)
    if kind == "pardl":   # out: dict estimator -> PanelARDLOutput (or one output)
        e = kw.get("estimator", "pmg")
        o = out[e] if isinstance(out, dict) else out
        t = _coefs(o.long_run)
        sr = _coefs(o.short_run)
        if "ECT" in sr.index:
            ect = sr.loc[["ECT"]]
            ect.index = ["Error-correction term"]
            t = pd.concat([t, ect])
        entity = kw.get("entity", "Unit")
        return Column(name or e.upper(), dv, t, {"Model": str(o.stats.loc["ARDL order", "Value"])},
                      {"Observations": o.nobs, plural(entity).title(): int(o.stats.loc["Units", "Value"])},
                      se_note or ("Clustered by unit" if e == "dfe" and "Clustered" in
                                  str(o.stats["Value"].get("Standard errors", "")) else ""), kind)
    raise ValueError(f"No table column for {kind}.")


def _var_term(term: str, labels: dict) -> str:
    """'L2.gdp' -> 'GDP growth (t−2)'."""
    m = re.match(r"L(\d+)\.(.+)", term)
    if m:
        return f"{labels.get(m.group(2), m.group(2))} (t−{m.group(1)})"
    return term


# --- the table ---------------------------------------------------------------------------

STAR_SETS = {"*** p<0.01, ** p<0.05, * p<0.1": (0.01, 0.05, 0.10),
             "*** p<0.001, ** p<0.01, * p<0.05": (0.001, 0.01, 0.05),
             "No stars": ()}
SECOND = {"se": "Standard errors in parentheses", "t": "t-statistics in parentheses",
          "ci": "95% confidence intervals in brackets", "p": "p-values in parentheses",
          "none": ""}


@dataclass
class Table:
    header: list[str]             # model numbers "(1)", "(2)"
    names: list[str]              # model names
    depvars: list[str]
    rows: list[tuple]             # (label, [cells], kind) kind: coef / second / extra / stat
    notes: str
    title: str = ""


def _fmt(v, digits) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, str):
        return v
    return f"{v:,.{digits}f}"


def _stars(p, levels) -> str:
    if not levels or p is None or not np.isfinite(p):
        return ""
    return "*" * sum(p < lv for lv in levels)


def regression_table(columns: list[Column], labels: dict | None = None, order: list[str] | None = None,
                     drop: tuple = (), second: str = "se", digits: int = 3,
                     stars: str = "*** p<0.01, ** p<0.05, * p<0.1", title: str = "",
                     notes: str = "", const_last: bool = True) -> Table:
    labels = labels or {}
    levels = STAR_SETS.get(stars, ())
    variables = []
    for c in columns:
        for v in c.coefs.index:
            if v not in variables and v not in drop:
                variables.append(v)
    if order:
        variables = [v for v in order if v in variables] + [v for v in variables if v not in order]
    if const_last:
        for k in ("const", "Intercept"):
            if k in variables:
                variables.remove(k)
                variables.append(k)
    rows = []
    for v in variables:
        lab = "Constant" if v in ("const", "Intercept") else labels.get(v, v)
        cells, cells2 = [], []
        for c in columns:
            if v not in c.coefs.index:
                cells.append("")
                cells2.append("")
                continue
            r = c.coefs.loc[v]
            cells.append(_fmt(float(r["Coefficient"]), digits) + _stars(r["p-value"], levels))
            if second == "se":
                cells2.append(f"({_fmt(float(r['Std. error']), digits)})")
            elif second == "t":
                cells2.append(f"({_fmt(float(r['stat']), 2)})")
            elif second == "p":
                cells2.append(f"({_fmt(float(r['p-value']), 3)})")
            elif second == "ci":
                lo = r["Coefficient"] - 1.96 * r["Std. error"]
                hi = r["Coefficient"] + 1.96 * r["Std. error"]
                cells2.append(f"[{_fmt(float(lo), digits)}, {_fmt(float(hi), digits)}]")
            else:
                cells2.append("")
        rows.append((lab, cells, "coef"))
        if second != "none":
            rows.append(("", cells2, "second"))
    extras = list(dict.fromkeys(k for c in columns for k in c.extra))
    for k in extras:
        blank = "No" if k.endswith("fixed effects") else ""   # OLS etc. have no fixed effects
        rows.append((k, [str(c.extra.get(k, blank)) for c in columns], "extra"))
    stat_keys = list(dict.fromkeys(k for c in columns for k in c.stats))
    for k in stat_keys:
        rows.append((k, [_fmt(c.stats.get(k), 0 if isinstance(c.stats.get(k), (int, np.integer))
                               else digits) for c in columns], "stat"))
    parts = [SECOND[second]] if SECOND[second] else []
    ses = list(dict.fromkeys(c.se_note for c in columns if c.se_note))
    if len(ses) == 1:
        parts.append(f"Standard errors: {ses[0]}")
    elif ses:
        parts.append("Standard errors: " + "; ".join(f"({i + 1}) {c.se_note}" for i, c in
                                                     enumerate(columns) if c.se_note))
    if levels:
        parts.append(stars)
    if notes:
        parts.append(notes)
    return Table([f"({i + 1})" for i in range(len(columns))], [c.name for c in columns],
                 [c.depvar for c in columns], rows, ". ".join(p.rstrip(".") for p in parts) + ".",
                 title)


def to_frame(t: Table) -> pd.DataFrame:
    cols = [f"{h} {n}" for h, n in zip(t.header, t.names)]
    d = pd.DataFrame([cells for _, cells, _ in t.rows], columns=cols,
                     index=[lab for lab, _, _ in t.rows])
    d.index.name = ""
    return d


def _same(xs) -> bool:
    return len(set(xs)) == 1


def _rule_before(kind: str, prev: str | None) -> bool:
    """A thin rule above the first coefficient, the first extra row and the first statistic."""
    return (prev is None or (kind in ("extra", "stat") and prev in ("coef", "second"))
            or (kind == "stat" and prev == "extra"))


# --- exports ------------------------------------------------------------------------------

_LATEX = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
          "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "²": r"$^2$", "×": r"$\times$",
          "≤": r"$\leq$", "Δ": r"$\Delta$", "–": "--", "—": "---"}


def latex_escape(s: str) -> str:
    return "".join(_LATEX.get(ch, ch) for ch in str(s))


def _latex_cell(c: str) -> str:
    m = re.match(r"^(.*?)(\*+)$", c)
    if m:
        return f"{latex_escape(m.group(1))}$^{{{m.group(2)}}}$"
    return latex_escape(c)


def to_latex(t: Table, label: str = "tab:results") -> str:
    n = len(t.header)
    out = [r"% Requires \usepackage{booktabs} and \usepackage{threeparttable}",
           r"\begin{table}[htbp]", r"\centering"]
    if t.title:
        out.append(rf"\caption{{{latex_escape(t.title)}}}")
    out += [rf"\label{{{label}}}", r"\begin{threeparttable}",
            rf"\begin{{tabular}}{{l*{{{n}}}{{c}}}}", r"\toprule"]
    out.append(" & " + " & ".join(t.header) + r" \\")
    out.append(" & " + " & ".join(latex_escape(x) for x in t.names) + r" \\")
    if _same(t.depvars):
        out.append(r"\midrule")
        out.append(rf"\multicolumn{{{n + 1}}}{{l}}{{\textit{{Dependent variable:}} "
                   rf"{latex_escape(t.depvars[0])}}} \\")
    else:
        out.append(r"\textit{Dep. var.} & " + " & ".join(latex_escape(x) for x in t.depvars) + r" \\")
    prev = None
    for lab, cells, kind in t.rows:
        if _rule_before(kind, prev):
            out.append(r"\midrule")
        out.append(latex_escape(lab) + " & " + " & ".join(_latex_cell(c) for c in cells) + r" \\")
        prev = kind
    out += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[flushleft]", r"\footnotesize",
            rf"\item \textit{{Notes:}} {latex_escape(t.notes)}", r"\end{tablenotes}",
            r"\end{threeparttable}", r"\end{table}"]
    return "\n".join(out) + "\n"


def to_html(t: Table, font: str = "'Times New Roman', Times, serif") -> str:
    e = html.escape
    n = len(t.header)
    css = (f"font-family:{font};font-size:11pt;border-collapse:collapse;margin:0 auto;"
           "color:#000;background:#fff")
    rule = "border-top:1.5px solid #000"
    thin = "border-top:0.75px solid #000"
    h = [f'<table style="{css}">']
    if t.title:
        h.append(f'<caption style="caption-side:top;font-weight:bold;padding:6px;text-align:center">'
                 f'{e(t.title)}</caption>')
    td = "padding:2px 14px;text-align:center"
    h.append(f'<tr><td style="{rule}"></td>' + "".join(f'<td style="{td};{rule}">{e(x)}</td>'
                                                       for x in t.header) + "</tr>")
    h.append('<tr><td></td>' + "".join(f'<td style="{td}">{e(x)}</td>' for x in t.names) + "</tr>")
    if _same(t.depvars):
        h.append(f'<tr><td colspan="{n + 1}" style="padding:2px 4px;{thin}"><i>Dependent variable:'
                 f'</i> {e(t.depvars[0])}</td></tr>')
    else:
        h.append(f'<tr><td style="padding:2px 4px;{thin}"><i>Dep. var.</i></td>'
                 + "".join(f'<td style="{td};{thin}">{e(x)}</td>' for x in t.depvars) + "</tr>")
    prev = None
    for lab, cells, kind in t.rows:
        top = thin if _rule_before(kind, prev) else ""
        h.append(f'<tr><td style="padding:2px 4px;text-align:left;{top}">{e(lab)}</td>'
                 + "".join(f'<td style="{td};{top}">{e(c)}</td>' for c in cells) + "</tr>")
        prev = kind
    h.append(f'<tr><td colspan="{n + 1}" style="{rule};padding:4px;font-size:9pt;text-align:left">'
             f'<i>Notes:</i> {e(t.notes)}</td></tr></table>')
    return "\n".join(h)


def to_markdown(t: Table) -> str:
    lines = ["| | " + " | ".join(f"{h} {n}" for h, n in zip(t.header, t.names)) + " |",
             "|---|" + "---|" * len(t.header)]
    if _same(t.depvars):
        lines.append(f"| *Dependent variable:* {t.depvars[0]} |" + " |" * len(t.header))
    for lab, cells, _ in t.rows:
        lines.append(f"| {lab} | " + " | ".join(c.replace("*", r"\*") for c in cells) + " |")
    return (f"**{t.title}**\n\n" if t.title else "") + "\n".join(lines) + f"\n\n*Notes:* {t.notes}\n"


def to_docx(t: Table, font: str = "Times New Roman") -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = font, Pt(10)
    if t.title:
        p = doc.add_paragraph()
        r = p.add_run(t.title)
        r.bold = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    n = len(t.header)
    rows = [("", t.header, "head"), ("", t.names, "head")]
    if _same(t.depvars):
        rows.append((f"Dependent variable: {t.depvars[0]}", [""] * n, "dep"))
    else:
        rows.append(("Dep. var.", t.depvars, "dep"))
    rows += t.rows
    table = doc.add_table(rows=len(rows), cols=n + 1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    def border(cell, side, size=8):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders")
            tcPr.append(b)
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:color"), "000000")
        b.append(el)

    prev = "head"
    for i, (lab, cells, kind) in enumerate(rows):
        body_prev = None if prev in ("head", "dep") else prev
        r = table.rows[i]
        vals = [lab, *cells]
        for j, v in enumerate(vals):
            cell = r.cells[j]
            cell.text = ""
            par = cell.paragraphs[0]
            run = par.add_run(str(v))
            run.font.size = Pt(10)
            run.font.name = font
            if kind == "dep" and j == 0:
                run.italic = True
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(0)
            if i == 0:
                border(cell, "top", 12)
            if kind == "dep" or (kind not in ("head", "dep") and _rule_before(kind, body_prev)):
                border(cell, "top", 6)
            if i == len(rows) - 1:
                border(cell, "bottom", 12)
        if kind == "dep" and _same(t.depvars):
            r.cells[0].merge(r.cells[n])
        prev = kind
    p = doc.add_paragraph()
    r = p.add_run("Notes: ")
    r.italic = True
    r.font.size = Pt(9)
    r2 = p.add_run(t.notes)
    r2.font.size = Pt(9)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def to_csv(t: Table) -> bytes:
    return to_frame(t).to_csv().encode("utf-8")


def _all_rows(t: Table) -> list[tuple]:
    """Header rows plus body rows, as (label, cells, kind), for the layout-based exporters."""
    n = len(t.header)
    rows = [("", t.header, "head"), ("", t.names, "head")]
    if _same(t.depvars):
        rows.append((f"Dependent variable: {t.depvars[0]}", [""] * n, "dep"))
    else:
        rows.append(("Dep. var.", t.depvars, "dep"))
    return rows + list(t.rows)


def to_xlsx(t: Table, font: str = "Times New Roman") -> bytes:
    """The table as an Excel workbook: journal rules, centred cells, notes below."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Table"
    thick, thin = Side(style="medium"), Side(style="thin")
    r0 = 1
    n = len(t.header)
    if t.title:
        ws.cell(1, 1, t.title).font = Font(name=font, bold=True, size=11)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n + 1)
        ws.cell(1, 1).alignment = Alignment(horizontal="center")
        r0 = 2
    rows = _all_rows(t)
    prev = "head"
    for i, (lab, cells, kind) in enumerate(rows):
        r = r0 + i
        body_prev = None if prev in ("head", "dep") else prev
        top = thick if i == 0 else thin if (kind == "dep" or (kind not in ("head", "dep")
                                                              and _rule_before(kind, body_prev))) else None
        bottom = thick if i == len(rows) - 1 else None
        for j, v in enumerate([lab, *cells]):
            c = ws.cell(r, j + 1, v)
            c.font = Font(name=font, size=10, italic=(kind == "dep" and j == 0))
            c.alignment = Alignment(horizontal="left" if j == 0 else "center")
            if top or bottom:
                c.border = Border(top=top, bottom=bottom)
        if kind == "dep" and _same(t.depvars):
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=n + 1)
        prev = kind
    nr = r0 + len(rows) + 1
    ws.cell(nr, 1, f"Notes: {t.notes}").font = Font(name=font, size=9, italic=True)
    ws.column_dimensions["A"].width = max(18, min(48, max(len(str(l)) for l, _, k in rows
                                                       if k != "dep") + 2))
    for j in range(n):
        letter = get_column_letter(j + 2)
        ws.column_dimensions[letter].width = max(12, max(len(str(c[j])) for _, c, _ in rows) + 3)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def to_pdf(t: Table, font: str = "serif", fmt: str = "pdf") -> bytes:
    """The table as a one-page vector PDF (booktabs-style rules), drawn with matplotlib."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _all_rows(t)
    n = len(t.header)
    lab_w = max(14, min(42, max(len(str(l)) for l, _, k in rows if k != "dep")))
    col_w = [max(9, max(len(str(c[j])) for _, c, _ in rows)) for j in range(n)]
    cw = 0.075                                    # inches per character at 9pt
    widths = [lab_w * cw + 0.2] + [w * cw + 0.25 for w in col_w]
    W = sum(widths) + 0.6
    notes = textwrap.wrap("Notes: " + t.notes, max(40, int((W - 0.6) / 0.065)))
    lh = 0.2
    H = (len(rows) + len(notes) + (2 if t.title else 1)) * lh + 0.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    x0 = 0.3
    xs = [x0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    right = x0 + sum(widths)
    y = 0.3
    if t.title:
        ax.text(W / 2, y, t.title, ha="center", va="center", fontsize=10, fontweight="bold",
                family=font)
        y += lh * 1.3

    def rule(yy, lw):
        ax.plot([x0, right], [yy, yy], color="black", lw=lw)

    rule(y - lh / 2, 1.2)
    prev = "head"
    for lab, cells, kind in rows:
        body_prev = None if prev in ("head", "dep") else prev
        if kind == "dep" or (kind not in ("head", "dep") and _rule_before(kind, body_prev)):
            rule(y - lh / 2, 0.6)
        ax.text(xs[0], y, lab, ha="left", va="center", fontsize=9, family=font,
                style="italic" if kind == "dep" else "normal")
        if not (kind == "dep" and _same(t.depvars)):
            for j, c in enumerate(cells):
                ax.text(xs[j + 1] + widths[j + 1] / 2, y, str(c), ha="center", va="center",
                        fontsize=9, family=font)
        y += lh
        prev = kind
    rule(y - lh / 2, 1.2)
    y += lh * 0.4
    for line in notes:
        ax.text(x0, y, line, ha="left", va="center", fontsize=7.5, family=font)
        y += lh * 0.85
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=200)
    plt.close(fig)
    return buf.getvalue()
