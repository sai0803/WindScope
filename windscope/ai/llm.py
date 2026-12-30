"""One question to a language model on Groq's free tier, over plain HTTPS with the standard library."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from ..net import urlopen

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
MAX_TOKENS = 4000                       # the model's own reasoning counts too; the free tier allows 8000 a minute


class LLMError(RuntimeError):
    pass


def _http_post(url: str, payload: dict, headers: dict, timeout: float = 120, retries: int = 2) -> dict:
    """POST JSON. On a rate limit (429) wait as Groq asks (at most 60 s) and retry."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        if e.code == 401:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .streamlit/secrets.toml.") from e
        if e.code != 429:
            raise LLMError(f"Groq HTTP {e.code}: {body}") from e
        try:
            wait = float(e.headers.get("retry-after", 10))
        except (TypeError, ValueError):
            wait = 10.0
        if wait > 120:                  # a per-minute limit clears in seconds, so this is the daily one
            raise LLMError("Groq's free daily limit is reached. Try again tomorrow.") from e
        if retries <= 0:
            raise LLMError("Groq's free limit per minute is reached. Wait a minute and try again.") from e
        time.sleep(min(max(wait, 1.0), 60.0))
        return _http_post(url, payload, headers, timeout, retries - 1)


class Groq:
    def __init__(self, api_key: str, model: str | None = None, post=_http_post):
        self.api_key, self.model, self._post = api_key.strip(), model or MODEL, post

    def ask(self, prompt: str) -> str:
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "max_completion_tokens": MAX_TOKENS, "temperature": 0.2}
        if "gpt-oss" in self.model:
            payload["reasoning_effort"] = "low"
        # Groq refuses Python's default client name (HTTP 403, code 1010), so the app gives its own
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": "WindScope/4.0"}
        reply = self._post(URL, payload, headers)
        try:
            return reply["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("Groq sent an answer that could not be read. Try again.") from e
