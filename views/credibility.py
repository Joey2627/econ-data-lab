import pandas as pd
import streamlit as st

from econlab import credibility as cred
from econlab import research as rs
from econlab import ui

ui.header("Credibility report", "How much weight can your results bear? Every model you estimate "
          "is checked for transparency, data, identification, specification, inference and "
          "robustness.", image="card_ols.png", eyebrow="Research design")

ds = ui.get_dataset()
labels = ds.labels if ds else {}
rq = ui.get_rq()
if rq:
    ui.research_banner(ds)
else:
    st.page_link(ui.RQ_PAGE, label="No research question yet: state one so results can be checked "
                 "against it", icon=":material/help:")

results = st.session_state.get("cred", {})
if not results:
    st.info("No models checked yet. Estimate a model on any regression or time-series page; its "
            "credibility check appears there and in this report.")
else:
    rows = []
    for kind, r in results.items():
        a = r.get("answer")
        rows.append({"Model": r["title"], "Score": r["score"], "Grade": r["grade"],
                     "Answer to the research question": a["headline"] if a else "(no question set)",
                     "Problems": sum(c.status == "fail" for c in r["checks"]),
                     "Warnings": sum(c.status == "warn" for c in r["checks"])})
    table = pd.DataFrame(rows).sort_values("Score", ascending=False)
    st.markdown("### Overview")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Score": st.column_config.ProgressColumn(
                     "Score", min_value=0, max_value=100, format="%d")})

    # Overall reading
    best = table.iloc[0]
    answers = [r["answer"] for r in results.values() if r.get("answer")]
    agree = {a["status"] for a in answers if a["status"] != "na"}
    pts = [f"The most credible result is **{best['Model']}** ({best['Score']}/100, {best['Grade']})."]
    if answers:
        if agree <= {"supported", "found"} and agree:
            pts.append("**Every model that answers the question supports the hypothesis**: the "
                       "finding is consistent across methods.")
        elif "contradicted" in agree and ({"supported", "found"} & agree):
            pts.append("**The models disagree**: some support the hypothesis and some contradict "
                       "it. Report both and explain which method you trust and why.")
        elif agree <= {"not_supported", "none"} and agree:
            pts.append("**No model finds a significant effect.** A well-powered null result is "
                       "still a finding; check the sample size before concluding there is no effect.")
        else:
            pts.append("The evidence is **mixed or weak**: some models give only weak or partial "
                       "support.")
    fails = pd.Series([c.name for r in results.values() for c in r["checks"] if c.status == "fail"])
    if len(fails):
        top = fails.value_counts().head(3)
        pts.append("Most common problems: " + ", ".join(f"{n} ({k}×)" for n, k in top.items()) + ".")
    ui.interpretation(pts, key="cred_overall", title="Overall assessment")

    st.markdown("### Model by model")
    for kind, r in sorted(results.items(), key=lambda kv: -kv[1]["score"]):
        with st.expander(f"{r['title']} · {r['score']}/100 · {r['grade']}"):
            a = r.get("answer")
            if a:
                st.markdown(f"**{a['headline']}.** {a['detail']}")
            order = {"fail": 0, "warn": 1, "pass": 2, "info": 3}
            st.dataframe(cred.to_frame(sorted(r["checks"], key=lambda c: order[c.status])),
                         hide_index=True, width="stretch")
            if r.get("robustness") is not None:
                st.markdown("**Robustness checks**")
                st.dataframe(ui.fmt_table(r["robustness"]), hide_index=True, width="stretch")

    # Report as Markdown
    lines = ["# Research credibility report", ""]
    if rq:
        h0, h1 = rs.hypotheses(rq, labels)
        lines += [f"**Research question:** {rq['question']}", f"- H0: {h0}", f"- H1: {h1}"]
        if rq.get("context"):
            lines.append(f"- Sample: {rq['context']}")
        lines.append("")
    for kind, r in sorted(results.items(), key=lambda kv: -kv[1]["score"]):
        lines += [f"## {r['title']}: {r['score']}/100 ({r['grade']})", ""]
        if r.get("answer"):
            lines += [f"**{r['answer']['headline']}.** {r['answer']['detail']}", ""]
        for c in r["checks"]:
            lines.append(f"- {cred.ICON[c.status]} **{c.area} · {c.name}:** {c.detail}"
                         + (f" *Fix:* {c.fix}" if c.fix else ""))
        if r.get("robustness") is not None:
            rb = r["robustness"]
            lines += ["", "Robustness:"]
            for _, s in rb.iterrows():
                coef = "" if pd.isna(s["Coefficient"]) else f"{s['Coefficient']:.4g}, "
                lines.append(f"- {s['Specification']}: {coef}holds: {s['Result holds?']}")
        lines.append("")
    st.download_button("Download the report (Markdown)", "\n".join(lines).encode("utf-8"),
                       "credibility_report.md", "text/markdown", icon=":material/download:")

with st.expander("What the checker looks at"):
    st.markdown("""
| Area | Questions asked |
|---|---|
| **Transparency** | Was the hypothesis written before the results? How many specifications were tried? |
| **Data** | Enough observations per parameter? Enough units, periods, treated units? |
| **Identification** | Can the estimate be read as causal: fixed effects, instruments, parallel trends? |
| **Specification** | Functional form, stationarity, stability (CUSUM), error correction, white-noise residuals |
| **Inference** | Are standard errors robust or clustered as the data require? Enough clusters? |
| **Robustness** | Does the key result survive other standard errors, outliers, sub-periods, other estimators, dropping a unit? |

Points: ✅ pass = 1, ⚠️ warning = ½, ❌ problem = 0 (ℹ️ notes are not scored);
identification checks count double, because they decide whether a result can be read as causal. 80+ is *Strong*,
60–79 *Moderate*, below 60 *Weak*. The score measures how much weight a result can bear; it does not
replace judgement about the economics.
""")

ui.footer()
