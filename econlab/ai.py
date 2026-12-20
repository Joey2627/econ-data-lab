"""Optional help from Claude: refine research questions and polish the methodology draft.

Only works when an Anthropic API key is set (ANTHROPIC_API_KEY in the Streamlit secrets or
the environment); everything else in EconLab is rule-based and works without it.

What is sent: variable names and labels, the data structure, model settings, test results
and the rule-based draft. The data themselves are never sent. No Streamlit here.
"""

from __future__ import annotations

import json
import os

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"   # re-run a declined request on another model


class AIError(RuntimeError):
    """A readable reason the AI request failed."""


def api_key(secrets=None) -> str | None:
    """The key from Streamlit secrets (preferred) or the environment."""
    try:
        if secrets is not None and "ANTHROPIC_API_KEY" in secrets:
            return str(secrets["ANTHROPIC_API_KEY"]) or None
    except Exception:
        pass
    return os.environ.get("ANTHROPIC_API_KEY") or None


def _client(key: str):
    import anthropic
    return anthropic.Anthropic(api_key=key)


def _request(**kw) -> dict:
    return {"model": MODEL, "betas": [FALLBACK_BETA], "fallbacks": "default", **kw}


def _errors():
    import anthropic
    return anthropic


def _raise(err) -> None:
    a = _errors()
    if isinstance(err, a.AuthenticationError):
        raise AIError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in the app's "
                      "secrets.") from err
    if isinstance(err, a.PermissionDeniedError):
        raise AIError("This API key is not allowed to use the model.") from err
    if isinstance(err, a.RateLimitError):
        raise AIError("Claude is busy (rate limit). Wait a minute and try again.") from err
    if isinstance(err, a.BadRequestError):
        raise AIError(f"The request was not accepted: {err.message}") from err
    if isinstance(err, a.APIStatusError):
        raise AIError(f"Claude returned an error ({err.status_code}). Try again later.") from err
    if isinstance(err, a.APIConnectionError):
        raise AIError("Could not reach the Anthropic API (network error).") from err
    raise err


def stream(key: str, system: str, prompt: str, effort: str = "high", max_tokens: int = 32000):
    """Yield Claude's answer as it is written. Raises AIError on failure or refusal."""
    a = _errors()
    try:
        with _client(key).beta.messages.stream(
                **_request(max_tokens=max_tokens, system=system,
                           output_config={"effort": effort},
                           messages=[{"role": "user", "content": prompt}])) as s:
            for text in s.text_stream:
                yield text
            final = s.get_final_message()
    except a.APIError as err:
        _raise(err)
    if final.stop_reason == "refusal":
        raise AIError("Claude declined this request.")
    if final.stop_reason == "max_tokens":
        yield "\n\n*(Cut off at the length limit.)*"


def structured(key: str, system: str, prompt: str, schema: dict, effort: str = "medium",
               max_tokens: int = 16000) -> dict:
    """One request whose answer must match a JSON schema."""
    a = _errors()
    try:
        r = _client(key).beta.messages.create(
            **_request(max_tokens=max_tokens, system=system,
                       output_config={"effort": effort,
                                      "format": {"type": "json_schema", "schema": schema}},
                       messages=[{"role": "user", "content": prompt}]))
    except a.APIError as err:
        _raise(err)
    if r.stop_reason == "refusal":
        raise AIError("Claude declined this request.")
    if r.stop_reason == "max_tokens":
        raise AIError("The answer was cut off; try a shorter request.")
    text = next((b.text for b in r.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        raise AIError("Claude's answer could not be read.") from err


# --- research-question assistant -------------------------------------------------------

RQ_SYSTEM = """You help economics students and researchers turn an idea into a precise, \
answerable research question for EconLab, a browser app for econometrics.

EconLab supports five question types:
- effect: how x is related to y (association): OLS, panel fixed/random effects, quantile regression
- causal: the causal effect of a policy, shock or treatment: difference-in-differences, IV/2SLS
- longrun: a long-run (cointegrating) relationship: unit-root tests, ARDL bounds test, Johansen
- dynamic: whether x helps predict y over time: VAR, Granger causality, impulse responses
- forecast: where y is heading: ARIMA, VAR

Rules:
- Use only variables that exist in the dataset described by the user; give their column names \
exactly as listed. Never assume data that are not there.
- Make each question specific: one outcome, one key variable, the population and the period.
- Give the expected sign and the economic mechanism behind it, briefly.
- Be honest about identification: say what would threaten a causal reading (reverse causality, \
omitted variables, measurement), and prefer an 'effect' question when the data offer no credible \
design for a causal one.
- Recommend the EconLab method that fits the question and the data structure.
- Write plainly, for a student. Keep each field short."""


def rq_schema(columns: list[str]) -> dict:
    col = {"type": "string", "enum": list(columns)}
    return {
        "type": "object",
        "properties": {
            "comment": {"type": "string",
                        "description": "One or two sentences on the idea and the data."},
            "suggestions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "type": {"type": "string",
                                 "enum": ["effect", "causal", "longrun", "dynamic", "forecast"]},
                        "y": col,
                        "x": {"type": "string", "enum": [""] + list(columns),
                              "description": "Key variable column, or empty for none."},
                        "expected": {"type": "string", "enum": ["positive", "negative", "any"]},
                        "mechanism": {"type": "string"},
                        "threats": {"type": "string"},
                        "method": {"type": "string"},
                    },
                    "required": ["question", "type", "y", "x", "expected", "mechanism",
                                 "threats", "method"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["comment", "suggestions"],
        "additionalProperties": False,
    }


def dataset_brief(prof, labels: dict, meta: dict | None = None, max_vars: int = 80) -> str:
    """What Claude needs to know about the data: structure and variables (no values)."""
    lines = [f"Data structure: {prof.summary()}."]
    if prof.entity:
        lines.append(f"Unit column: {prof.entity}. Time column: {prof.time}.")
    lines.append("Variables (column | label | type | % missing | order of integration screen):")
    for v in list(prof.variables.values())[:max_vars]:
        desc = ((meta or {}).get(v.name) or {}).get("description", "")
        lines.append(f"- {v.name} | {v.label} | {v.kind} | {100 * v.missing:.0f}% | {v.order}"
                     + (f" | {desc[:160]}" if desc else ""))
    return "\n".join(lines)


def suggest_questions(key: str, idea: str, prof, labels: dict, meta: dict | None = None) -> dict:
    cols = list(prof.variables)
    prompt = (f"<dataset>\n{dataset_brief(prof, labels, meta)}\n</dataset>\n\n"
              f"<idea>\n{idea.strip() or '(no idea yet: suggest good questions for these data)'}\n"
              "</idea>\n\nSuggest two or three research questions.")
    out = structured(key, RQ_SYSTEM, prompt, rq_schema(cols))
    for s in out.get("suggestions", []):
        if s.get("y") not in cols:
            s["y"] = cols[0]
        s["x"] = s.get("x") or None
        if s["x"] not in cols:
            s["x"] = None
    return out


# --- methodology writer ----------------------------------------------------------------

METHODS_SYSTEM = """You are an experienced applied econometrician and academic editor. You \
write the data and methodology section of an empirical economics paper from a record of the \
analysis that was actually carried out.

Rules:
- Use only the facts in the analysis record and the draft. Do not invent data sources, sample \
sizes, tests, results, settings or motivations that are not there.
- Keep every citation exactly as it appears in the draft, in (Author, Year) form, and do not add \
references that are not in the reference list.
- Keep the equations, in LaTeX between $$ signs.
- Explain why each method suits this data and question, using the reasons in the record.
- Report weaknesses honestly: if a check failed or warned (classical standard errors, few \
clusters, weak instruments, failed pre-trend tests, a hypothesis stated after the results, a \
fragile robustness check), say so in a short 'Limitations' subsection at the end.
- Formal academic prose, first person plural ('we estimate'), no bullet points except the \
variable table. Use Markdown: ### for subsection headings.
- Output the section only: no preamble, and no reference list (it is added separately)."""


def methodology(key: str, draft_md: str, facts: dict, references: list[str]):
    """Stream a polished methodology section written from the rule-based draft."""
    prompt = ("<analysis_record>\n" + json.dumps(facts, indent=1, default=str) +
              "\n</analysis_record>\n\n<draft>\n" + draft_md + "\n</draft>\n\n<references>\n"
              + "\n".join(references) + "\n</references>\n\n"
              "Rewrite the draft as a polished data and methodology section.")
    return stream(key, METHODS_SYSTEM, prompt, effort="high")
