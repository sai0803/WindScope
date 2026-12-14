"""Tool-calling analyst assistant (manual agentic loop) on Groq or the Claude API, see llm.py.

A manual loop rather than a managed agent because the tools run in-process on
the dataframes the dashboard already holds, and because the loop is where the
guardrail lives: every tool call and result is recorded, and the final answer
is checked against the numbers those tools returned.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .tools import TOOL_SPECS, ToolContext
from . import guardrail, llm

MODEL = "claude-opus-5-5"

SYSTEM = """You are the analyst assistant inside WindScope, a wind resource and energy yield assessment tool.

Rules you must follow:
- You never calculate, estimate, convert or round numbers yourself. Every number you state must be copied from a tool
  result in this conversation, at the same or coarser precision. Tool results already include MWh and GWh.
- If a question needs a number no tool provides, say which input or tool is missing instead of working it out.
- Use explain_method before explaining how something is computed, and keep explanations faithful to it.
- Use exact turbine names from list_turbines when calling run_scenario or compare_scenarios.
- Answer like a senior wind resource engineer: short, direct, with the key numbers and one line on what drives them."""


@dataclass
class Turn:
    answer: str
    tool_calls: list = field(default_factory=list)   # [(name, input, result)]
    unverified_numbers: list = field(default_factory=list)
    stop_reason: str = ""


class Assistant:
    def __init__(self, ctx: ToolContext, client=None, model: str = MODEL, max_steps: int = 8):
        if client is None:
            cfg = llm.from_settings()
            if cfg is None:
                raise RuntimeError("No LLM key set: GROQ_API_KEY (free) or ANTHROPIC_API_KEY")
            client, _, model = cfg
        self.client, self.ctx, self.model, self.max_steps = client, ctx, model, max_steps
        self.messages: list = []

    def _execute(self, name: str, args: dict):
        fn = getattr(self.ctx, name, None)
        if fn is None or name not in {t["name"] for t in TOOL_SPECS}:
            return {"error": f"unknown tool {name}"}, True
        try:
            return fn(**args), False
        except Exception as e:  # report the failure to the model instead of crashing the chat
            return {"error": f"{type(e).__name__}: {e}"}, True

    def ask(self, question: str) -> Turn:
        self.messages.append({"role": "user", "content": question})
        calls, values = [], []
        for _ in range(self.max_steps):
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=16000, system=SYSTEM, tools=TOOL_SPECS, messages=self.messages,
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
            self.messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "refusal":
                return Turn("The request was declined.", calls, [], "refusal")
            uses = [b for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason != "tool_use" or not uses:
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
                bad = guardrail.check(text, values)
                return Turn(text, calls, bad, resp.stop_reason)
            results = []
            for u in uses:
                out, is_err = self._execute(u.name, dict(u.input))
                calls.append((u.name, dict(u.input), out))
                values.extend(guardrail.collect_values(out))
                results.append({"type": "tool_result", "tool_use_id": u.id,
                                "content": json.dumps(out, default=str), "is_error": is_err})
            self.messages.append({"role": "user", "content": results})
        return Turn("Stopped after too many tool steps.", calls, [], "max_steps")
