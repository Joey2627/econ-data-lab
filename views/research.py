import time

import streamlit as st

from econlab import advisor, ai
from econlab import research as rs
from econlab import ui

ui.header("Research question", "Say what you want to find out before you estimate. Every model "
          "you run is then checked against it, and the credibility report records it.",
          image="card_explore.png", eyebrow="Research design")

ds = ui.get_dataset()
if ds is None:
    st.info("Load data first, so you can pick the outcome and the key variable.")
    st.page_link(ui.DATA_PAGE, label="Go to Data", icon=":material/database:")
    st.stop()

rq = st.session_state.get("rq") or {}
vars_ = ds.variables()
prof = ui.get_profile(ds)


def use(s: dict):
    """Save a suggested question as the research question."""
    st.session_state["rq"] = {"type": s["type"], "y": s["y"], "x": s.get("x"),
                              "expected": s.get("expected", "any"), "question": s["question"],
                              "auto_q": False, "context": rq.get("context", ""),
                              "saved_at": time.time()}
    if st.session_state.get("runs"):
        st.toast("Saved. You have already run models, so the credibility check will note that "
                 "the hypothesis came after some results.", icon="⚠️")
    st.rerun()


with st.container(border=True):
    st.markdown("#### Research-question assistant")
    t_rule, t_ai = st.tabs(["Suggested from your data", "Ask Claude"])
    with t_rule:
        sugg = advisor.suggest_questions(prof)
        if not sugg:
            st.caption("The assistant needs at least two numeric variables.")
        else:
            st.caption(f"Questions your data can answer ({prof.summary()}). Pick one to start "
                       "from, then refine it below.")
        for i, s in enumerate(sugg):
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(f"**{s['question']}**  \n:gray[{rs.QUESTION_TYPES[s['type']]} · {s['why']}]")
            if c2.button("Use this", key=f"rq_sugg_{i}", icon=":material/check:"):
                use(s)
    with t_ai:
        key = ui.ai_key()
        if not key:
            st.info("Describe your idea in your own words and Claude turns it into precise, "
                    "answerable questions using your variables. To switch this on, add an "
                    "Anthropic API key to the app's secrets (ANTHROPIC_API_KEY).",
                    icon=":material/key:")
        else:
            idea = st.text_area("Your idea, in your own words", key="rq_idea", height=90,
                                placeholder="e.g. I think remittances help households invest, "
                                            "especially when the exchange rate falls")
            st.caption("Sent to Anthropic's Claude API: your idea, your variables' names, labels "
                       "and descriptions, and summary facts such as their type and share missing. "
                       "Not the data rows. Don't type personal information. "
                       "See the privacy policy (Legal, in the menu).")
            if st.button("Suggest questions", icon=":material/auto_awesome:"):
                with st.spinner("Claude is reading your variables..."):
                    try:
                        st.session_state["rq_ai"] = ai.suggest_questions(key, idea, prof,
                                                                         ds.labels, ds.meta)
                    except ai.AIError as err:
                        st.error(str(err))
            out = st.session_state.get("rq_ai")
            if out:
                if out.get("comment"):
                    st.markdown(out["comment"])
                for i, s in enumerate(out.get("suggestions", [])):
                    with st.container(border=True):
                        st.markdown(f"**{s['question']}**")
                        st.markdown(f"- **Type:** {rs.QUESTION_TYPES.get(s['type'], s['type'])}\n"
                                    f"- **Outcome:** {ds.label(s['y'])}"
                                    + (f" · **Key variable:** {ds.label(s['x'])}" if s.get("x") else "")
                                    + f"\n- **Expected:** {rs.EXPECTED.get(s['expected'], s['expected'])}"
                                    f"\n- **Mechanism:** {s['mechanism']}"
                                    f"\n- **Threats to a causal reading:** {s['threats']}"
                                    f"\n- **Method:** {s['method']}")
                        if st.button("Use this", key=f"rq_ai_use_{i}", icon=":material/check:"):
                            use(s)

with st.container(border=True):
    st.markdown("#### 1. What kind of question is it?")
    types = list(rs.QUESTION_TYPES)
    qtype = st.radio("Question type", types, format_func=rs.QUESTION_TYPES.get,
                     index=types.index(rq.get("type", "effect")), label_visibility="collapsed")

    st.markdown("#### 2. Which variables?")
    c1, c2 = st.columns(2)
    y = c1.selectbox("Outcome (y): what you want to explain or forecast", vars_,
                     index=vars_.index(rq["y"]) if rq.get("y") in vars_ else 0, format_func=ds.label)
    x_opts = [None, *[v for v in vars_ if v != y]]
    x_label = {"causal": "Treatment or policy variable (optional: you can define treated units "
                         "on the difference-in-differences page)",
               "forecast": "Key variable (optional for a forecast)"}.get(
        qtype, "Key explanatory variable (x): the one your question is about")
    if "x" in rq and rq["x"] in x_opts:          # keep a saved choice, including "(none)"
        x_index = x_opts.index(rq["x"])
    else:
        x_index = 1 if qtype not in ("causal", "forecast") and len(x_opts) > 1 else 0
    x = c2.selectbox(x_label, x_opts, index=x_index,
                     format_func=lambda v: "(none)" if v is None else ds.label(v))

    st.markdown("#### 3. What do you expect?")
    exp_keys = list(rs.EXPECTED)
    labels_exp = dict(rs.EXPECTED)
    if qtype == "forecast":
        labels_exp = {"positive": "y will rise", "negative": "y will fall", "any": "No expectation"}
    expected = st.radio("Expected direction", exp_keys, format_func=labels_exp.get, horizontal=True,
                        index=exp_keys.index(rq.get("expected", "any")), label_visibility="collapsed")

    draft = {"type": qtype, "y": y, "x": x, "expected": expected}
    st.markdown("#### 4. Write the question")
    own = "" if rq.get("auto_q", True) else rq.get("question", "")
    question = st.text_area("Research question", value=own,
                            placeholder=rs.default_question(draft, ds.labels), height=80,
                            help="Leave empty to use the suggested wording.")
    context = st.text_input("Sample and context (optional)", value=rq.get("context", ""),
                            placeholder="e.g. ECOWAS countries, 1990–2023, annual data")
    h0, h1 = rs.hypotheses(draft, ds.labels)
    st.caption(f"**H0:** {h0}  \n**H1:** {h1}")

    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Save research question", type="primary", icon=":material/check:"):
        st.session_state["rq"] = {**draft, "question": question.strip() or
                                  rs.default_question(draft, ds.labels),
                                  "auto_q": not question.strip(),
                                  "context": context.strip(), "saved_at": time.time()}
        if st.session_state.get("runs"):
            st.toast("Saved. You have already run models, so the credibility check will note "
                     "that the hypothesis came after some results.", icon="⚠️")
        st.rerun()
    if c2.button("Clear", disabled=not rq):
        st.session_state.pop("rq", None)
        st.rerun()

saved = ui.get_rq()
if saved:
    st.markdown("### Your research design")
    h0, h1 = rs.hypotheses(saved, ds.labels)
    ui.research_banner(ds)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Null hypothesis (H0):** {h0}")
        st.markdown(f"**Alternative (H1):** {h1}")
        if saved.get("context"):
            st.markdown(f"**Sample:** {saved['context']}")
        st.caption(f"Saved {time.strftime('%H:%M', time.localtime(saved['saved_at']))}. "
                   "Results are judged at the 5% level.")
    with c2:
        st.markdown("**Can your data answer it?**")
        icons = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
        for status, text in advisor.feasibility(prof, saved, ds.df):
            st.markdown(f"{icons[status]} {text}")
    st.markdown("**Methods that fit this question and your data**")
    recs = [r for r in advisor.recommend(prof, saved) if r.score >= 35][:3]
    cols = st.columns(len(recs) or 1)
    for col, r in zip(cols, recs):
        with col.container(border=True):
            st.markdown(f'<span class="el-fit {ui.FIT_COLOR[r.fit]}">{r.fit}</span> '
                        f"<b>{r.title}</b>", unsafe_allow_html=True)
            if r.why:
                st.caption(r.why[0])
            st.page_link(r.page, label="Open", icon=":material/arrow_forward:")
    st.page_link(ui.ADVISOR_PAGE, label="Why these? See the full model advisor",
                 icon=":material/explore:")
    st.info("The variables you chose are filled in automatically on the estimation pages. Each "
            "result then shows whether it supports the hypothesis, and a credibility score.",
            icon=":material/lightbulb:")

with st.expander("What makes a good research question?"):
    st.markdown("""
- **Specific:** one outcome, one key variable, one population and period ("Do remittances raise
  private investment in ECOWAS countries, 1990–2023?"), not "What drives growth?".
- **Answerable with the data:** both variables must be measured for enough units and years.
- **Directional:** say which way you expect the effect to go, and why (the mechanism). A
  hypothesis written before seeing results is far more convincing than one written after.
- **Matched to a method:** association (OLS, panel), causal effect (DiD, IV), long run (ARDL,
  Johansen), dynamics (VAR) or forecast (ARIMA). The suggestions above follow from the type.
- **Falsifiable:** decide in advance what result would count against your hypothesis.
""")

ui.footer()
