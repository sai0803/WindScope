"""LLM-written executive summary for the EYA report, enforced by the numeric guardrail.

The model gets a facts dict (already in display units) and writes prose.
Any number in the draft that is not in the facts fails the check; the draft is
regenerated once with the offending numbers listed, and if it still fails the
text is returned with the violations so the UI can show them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from . import guardrail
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


def generate(summary: dict, client=None, model: str = MODEL, extra: dict | None = None) -> Narrative:
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    facts = facts_from_summary(summary, extra)
    allowed = guardrail.collect_values(facts)
    messages = [{"role": "user", "content": PROMPT.format(facts=json.dumps(facts, indent=1))}]
    text, bad = "", []
    for attempt in (1, 2):
        resp = client.beta.messages.create(model=model, max_tokens=4000, messages=messages,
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
