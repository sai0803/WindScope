"""LLM-written executive summary for the EYA report, enforced by the numeric guardrail.

The model gets a facts dict (already in display units) and writes prose.
Any number in the draft that is not in the facts fails the check; the draft is
regenerated once with the offending numbers listed, and if it still fails the
text is returned with the violations so the UI can show them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from . import guardrail, llm
from .tools import present_summary

MODEL = "claude-opus-5-5"

PROMPT = """Write the executive summary of an energy yield assessment report from the facts below.

Rules:
- About 180 words, plain prose, no headings, no bullet points.
- Use only numbers that appear in the facts, copied exactly or rounded to fewer decimals. Do not add, subtract,
  multiply, convert units or compute percentages yourself.
- Cover: measurement campaign and data recovery, wind climate at hub height and long-term correction, turbine and
  fleet, gross to net energy and losses, P50 and P90, and the main driver of uncertainty.
- Tone: an independent engineer's report, factual and cautious.

Facts (JSON):
{facts}"""


@dataclass
class Narrative:
    text: str
    unverified_numbers: list
    attempts: int


def facts_from_summary(summary: dict, extra: dict | None = None) -> dict:
    f = present_summary(summary)
    if extra:
        f.update(extra)
    return f


EYA_PROMPT = """Draft three sections of an energy yield assessment report from the facts below:
1. Executive summary (about 120 words)
2. Energy yield results (about 120 words; overall and by phase if phases are given)
3. Losses and uncertainty (about 100 words; list each loss category with its value)

Rules:
- Plain prose under the three headings, no bullet points, no tables.
- Use only numbers that appear in the facts, copied exactly or rounded to fewer decimals. Do not add, subtract,
  multiply, convert units or compute percentages yourself. If a number you would like is not in the facts, leave it out.
- Mention QA findings only as given in the facts.
- Tone: an independent engineer's report, factual and cautious. The gross and wake values come from WindPRO;
  say so once.

Facts (JSON):
{facts}"""


def round_facts(obj, nd: int = 3):
    if isinstance(obj, float):
        return round(obj, nd if abs(obj) < 100 else 1)
    if isinstance(obj, dict):
        return {k: round_facts(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_facts(v, nd) for v in obj]
    return obj


def generate(summary: dict, client=None, model: str = MODEL, extra: dict | None = None,
             prompt: str = PROMPT, facts: dict | None = None) -> Narrative:
    if client is None:
        cfg = llm.from_settings()
        if cfg is None:
            raise RuntimeError("No LLM key set: GROQ_API_KEY (free) or ANTHROPIC_API_KEY")
        client, _, model = cfg
    facts = facts if facts is not None else facts_from_summary(summary, extra)
    allowed = guardrail.collect_values(facts)
    messages = [{"role": "user", "content": prompt.format(facts=json.dumps(facts, indent=1, default=str))}]
    text, bad = "", []
    for attempt in (1, 2):
        resp = client.beta.messages.create(model=model, max_tokens=8000, messages=messages,
                                           output_config={"effort": "medium"},
                                           betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if resp.stop_reason == "refusal":
            return Narrative("", [], attempt)
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        bad = guardrail.check(text, allowed)
        if not bad:
            return Narrative(text, [], attempt)
        messages += [{"role": "assistant", "content": resp.content},
                     {"role": "user", "content": f"These numbers are not in the facts: {', '.join(bad)}. "
                                                 "Rewrite the summary using only numbers from the facts."}]
    return Narrative(text, bad, 2)
