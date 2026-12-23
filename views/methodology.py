import datetime as dt

import streamlit as st

from econlab import ai
from econlab import methodology as meth
from econlab import ui

ui.header("Methodology draft", "A data and methodology section written from what you actually "
          "did: your question, data source and preparation, the models and settings you chose, "
          "the tests they passed or failed, and the robustness checks.",
          image="card_ols.png", eyebrow="Publish")

ds = ui.get_dataset()
if ds is None:
    st.info("Load data and estimate a model first: the draft is written from your analysis.")
    st.page_link(ui.DATA_PAGE, label="Go to Data", icon=":material/database:")
    st.stop()

rq = ui.get_rq()
if rq:
    first = st.session_state.get("first_run", {})
    rq = {**rq, "late": any(t < rq.get("saved_at", 0) for t in first.values())}


def _current(entry: dict) -> bool:
    """A model whose variables are still in the data."""
    y = (entry.get("spec") or {}).get("y")
    return y is None or y in ds.df.columns


models_run = {k: v for k, v in st.session_state.get("recipe_models", {}).items() if _current(v)}
cred = st.session_state.get("cred", {})
prof = ui.get_profile(ds)

if not models_run:
    st.warning("No models estimated yet. The draft below covers the question and the data; "
               "estimate a model to add the estimation strategy, diagnostics and robustness.")

draft_md, refs = meth.draft(ds, rq, prof, models_run, cred, today=dt.date.today())
log = meth.decisions(ds, rq, prof, models_run, cred)

tab_draft, tab_log, tab_ai = st.tabs(["Draft", "Decision log", "Polish with Claude"])

with tab_draft:
    st.caption("Every sentence comes from a recorded decision or result. Edit freely before you "
               "use it: it is a starting point, not a finished text.")
    with st.container(border=True):
        st.markdown(draft_md)
        if refs:
            st.markdown("### References")
            st.markdown("\n".join(f"- {r}" for r in refs))
    full = draft_md + ("\n\n### References\n\n" + "\n".join(f"- {r}" for r in refs) if refs else "")
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Download (Markdown)", full.encode("utf-8"), "methodology.md",
                       "text/markdown", icon=":material/download:")
    c2.download_button("Download (Word)", meth.to_docx(draft_md, refs), "methodology.docx",
                       "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                       icon=":material/description:")

with tab_log:
    st.caption("Each analytical decision and its justification, in the order it was taken. "
               "Useful for a pre-analysis plan, an appendix or a supervisor meeting.")
    st.dataframe(log, hide_index=True, width="stretch",
                 column_config={"Decision": st.column_config.TextColumn(width="large"),
                                "Justification": st.column_config.TextColumn(width="large")})
    st.download_button("Download the decision log (CSV)", log.to_csv(index=False).encode("utf-8"),
                       "decision_log.csv", "text/csv", icon=":material/download:")

with tab_ai:
    key = ui.ai_key()
    if not key:
        st.info("Claude can turn the draft into polished academic prose. To switch this on, add "
                "an Anthropic API key to the app's secrets:", icon=":material/key:")
        st.code('ANTHROPIC_API_KEY = "sk-ant-..."', language="toml")
        st.caption("On Streamlit Cloud: Manage app → Settings → Secrets. Locally: "
                   ".streamlit/secrets.toml or the ANTHROPIC_API_KEY environment variable. The "
                   "rule-based draft in the first tab works without it.")
    else:
        st.caption(f"Claude ({ai.MODEL}) rewrites the draft using only the facts in your analysis "
                   "record: the same citations, settings and test results, plus a limitations "
                   "paragraph for anything that failed. What is sent: variable names and labels, "
                   "your research question, a description of the sample (units, years, observations), "
                   "model settings, test results and the draft. Not the data rows. "
                   "See the privacy policy (Legal, in the menu).")
        streamed = False
        if st.button("Write the polished version", type="primary", icon=":material/auto_awesome:",
                     disabled=not models_run):
            streamed = True
            facts = meth.facts(ds, rq, prof, models_run, cred)
            try:
                text = st.write_stream(ai.methodology(key, draft_md, facts, refs))
                st.session_state["ai_methods"] = (draft_md, text)
            except ai.AIError as err:
                st.error(str(err))
        saved = st.session_state.get("ai_methods")
        if saved and saved[0] == draft_md:
            if not streamed:
                with st.container(border=True):
                    st.markdown(saved[1])
            text = saved[1]
            st.markdown("### References")
            st.markdown("\n".join(f"- {r}" for r in refs))
            c1, c2, _ = st.columns([1, 1, 2])
            body = text + "\n\n### References\n\n" + "\n".join(f"- {r}" for r in refs)
            c1.download_button("Download (Markdown)", body.encode("utf-8"),
                               "methodology_polished.md", "text/markdown",
                               icon=":material/download:", key="dl_ai_md")
            c2.download_button("Download (Word)", meth.to_docx("## Data and methodology\n\n" + text,
                                                               refs),
                               "methodology_polished.docx",
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                               icon=":material/description:", key="dl_ai_docx")
            st.caption("Check the polished text against the draft and your results before using "
                       "it: you are the author.")
        elif saved:
            st.caption("Your analysis has changed since the last polished version: write it again.")

ui.footer()
