"""LLM provider switch: Groq (free tier, default) or Anthropic.

The assistant and the narrative are written against one request shape (system, messages with
tool_use / tool_result blocks, tools with input_schema). Anthropic's SDK takes that shape directly.
GroqClient translates it to Groq's OpenAI-compatible chat completions endpoint and translates the
reply back, so the tool loop, the guardrail and the offline tests are the same for both providers.

Groq is called over plain HTTPS with the standard library, so it needs no extra package.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from types import SimpleNamespace as NS

from ..net import urlopen

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"      # free tier, supports tool calling
ANTHROPIC_MODEL = "claude-opus-5-5"
PROVIDERS = ("groq", "anthropic")


class LLMError(RuntimeError):
    pass


class DailyLimit(LLMError):
    """The free tier's daily allowance is used up; retrying soon will not help."""


def _http_post(url: str, payload: dict, headers: dict, timeout: float = 120, retries: int = 2) -> dict:
    """POST JSON. On a free-tier rate limit (429) wait as Groq asks (at most 60 s) and retry."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        if e.code == 429:
            try:
                wait = float(e.headers.get("retry-after", 10))
            except (TypeError, ValueError):
                wait = 10.0
            if wait > 120:                      # a per-minute limit clears in seconds, so this is the daily one
                raise DailyLimit("Groq free-tier daily limit reached. Try again tomorrow.") from e
        if e.code == 429 and retries > 0:
            time.sleep(min(max(wait, 1.0), 60.0))
            return _http_post(url, payload, headers, timeout, retries - 1)
        if e.code == 429:
            raise LLMError("Groq free-tier rate limit reached. Wait a minute and try again.") from e
        if e.code == 401:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.") from e
        if e.code == 400 and "tool_use_failed" in body and retries > 0:      # the model wrote a malformed tool call
            return _http_post(url, payload, headers, timeout, retries - 1)
        raise LLMError(f"Groq HTTP {e.code}: {body}") from e


def _block(b, key):
    return b.get(key) if isinstance(b, dict) else getattr(b, key, None)


def to_openai_messages(system: str | None, messages: list) -> list:
    """Anthropic-style messages -> OpenAI-style chat messages."""
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "".join(_block(b, "text") or "" for b in content if _block(b, "type") == "text")
            calls = [{"id": _block(b, "id"), "type": "function",
                      "function": {"name": _block(b, "name"), "arguments": json.dumps(_block(b, "input") or {})}}
                     for b in content if _block(b, "type") == "tool_use"]
            msg = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            texts = []
            for b in content:
                if _block(b, "type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": _block(b, "tool_use_id"),
                                "content": str(_block(b, "content"))})
                elif _block(b, "type") == "text":
                    texts.append(_block(b, "text"))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def to_openai_tools(tools: list) -> list:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t["input_schema"]}} for t in tools]


STOP = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def from_openai_response(data: dict):
    choice = data["choices"][0]
    msg = choice["message"]
    content = []
    if msg.get("content"):
        content.append(NS(type="text", text=msg["content"]))
    for c in msg.get("tool_calls") or []:
        try:
            args = json.loads(c["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        content.append(NS(type="tool_use", id=c["id"], name=c["function"]["name"], input=args))
    stop = STOP.get(choice.get("finish_reason"), "end_turn")
    if content and content[-1].type == "tool_use":
        stop = "tool_use"
    u = data.get("usage") or {}
    usage = NS(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0))
    return NS(stop_reason=stop, content=content, usage=usage)


class GroqClient:
    """Exposes client.beta.messages.create(...) like the Anthropic SDK, backed by Groq."""

    def __init__(self, api_key: str, model: str = GROQ_MODEL, max_tokens: int = 2048, post=_http_post):
        self.api_key, self.model, self.max_tokens, self._post = api_key, model, max_tokens, post
        self.beta = NS(messages=NS(create=self._create))
        self.messages = self.beta.messages

    def _create(self, *, messages, system=None, tools=None, max_tokens=None, **_ignored):
        # model, betas, fallbacks and output_config are Anthropic-only and ignored here
        payload = {"model": self.model, "messages": to_openai_messages(system, messages),
                   "max_tokens": min(max_tokens or self.max_tokens, self.max_tokens), "temperature": 0.2}
        if tools:
            payload["tools"] = to_openai_tools(tools)
            payload["tool_choice"] = "auto"
        # Groq refuses Python's default client name (HTTP 403, code 1010), so the app gives its own
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": "WindScope/3.0"}
        return from_openai_response(self._post(GROQ_URL, payload, headers))


def make_client(provider: str, api_key: str, model: str | None = None):
    if provider == "groq":
        return GroqClient(api_key, model or GROQ_MODEL)
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    raise ValueError(f"unknown provider {provider}")


def from_settings(get=os.environ.get):
    """Pick the provider from settings. LLM_PROVIDER wins; otherwise Groq if GROQ_API_KEY is set, then Anthropic.

    Returns (client, provider, model) or None when no key is configured.
    """
    provider = (get("LLM_PROVIDER") or "").lower()
    if not provider:
        provider = "groq" if get("GROQ_API_KEY") else "anthropic" if get("ANTHROPIC_API_KEY") else ""
    if provider not in PROVIDERS:
        return None
    key = get("GROQ_API_KEY" if provider == "groq" else "ANTHROPIC_API_KEY")
    if not key:
        return None
    model = get("LLM_MODEL") or (GROQ_MODEL if provider == "groq" else ANTHROPIC_MODEL)
    return make_client(provider, key, model), provider, model
