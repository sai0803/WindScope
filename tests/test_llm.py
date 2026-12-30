"""The Groq call, offline."""
import io
import urllib.error

import pytest

from windscope.ai import llm


def test_request_and_answer():
    seen = {}

    def post(url, payload, headers):
        seen.update(url=url, payload=payload, headers=headers)
        return {"choices": [{"message": {"content": "hello"}}]}
    assert llm.Groq(" k\n", post=post).ask("hi") == "hello"
    assert seen["url"] == llm.URL and seen["headers"]["Authorization"] == "Bearer k"
    assert seen["headers"]["User-Agent"].startswith("WindScope")       # Groq blocks Python's default client name
    assert seen["payload"]["model"] == llm.MODEL and seen["payload"]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in (llm.Groq("k", "llama", post).ask("hi") and seen["payload"])


def test_answer_without_text_is_empty_and_a_broken_one_is_an_error():
    assert llm.Groq("k", post=lambda *a: {"choices": [{"message": {"content": None}}]}).ask("hi") == ""
    with pytest.raises(llm.LLMError, match="could not be read"):
        llm.Groq("k", post=lambda *a: {"error": "x"}).ask("hi")


@pytest.mark.parametrize("code,after,says", [(401, None, "API key"), (429, "5000", "daily"), (429, "1", "per minute"), (500, None, "HTTP 500")])
def test_errors_are_explained(monkeypatch, code, after, says):
    def fail(req, timeout):
        raise urllib.error.HTTPError(llm.URL, code, "x", {"retry-after": after} if after else {}, io.BytesIO(b"body"))
    monkeypatch.setattr(llm, "urlopen", fail)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(llm.LLMError, match=says):
        llm.Groq("k").ask("hi")
