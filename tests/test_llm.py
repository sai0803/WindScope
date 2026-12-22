"""Groq adapter: request translation, response translation, and the full assistant loop through it (offline)."""
import json

from windscope.ai import llm, narrative
from windscope.ai.assistant import Assistant


def _reply(content=None, tool_calls=None, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": content, "tool_calls": tool_calls}}]}


class FakePost:
    def __init__(self, replies):
        self.replies, self.payloads = list(replies), []

    def __call__(self, url, payload, headers):
        assert url == llm.GROQ_URL and headers["Authorization"] == "Bearer k"
        assert headers["User-Agent"].startswith("WindScope")       # Groq blocks Python's default client name
        self.payloads.append(json.loads(json.dumps(payload)))
        return self.replies.pop(0)


def test_assistant_loop_through_groq(ctx):
    S = ctx.get_assessment_summary()
    post = FakePost([
        _reply(tool_calls=[{"id": "c1", "type": "function",
                            "function": {"name": "get_assessment_summary", "arguments": "{}"}}], finish="tool_calls"),
        _reply(f"Net AEP P50 is {S['net_aep_gwh']} GWh/yr, about 999.9 more."),
    ])
    a = Assistant(ctx, client=llm.GroqClient("k", post=post))
    turn = a.ask("What is the P50?")
    assert turn.tool_calls[0][0] == "get_assessment_summary"
    assert turn.unverified_numbers == ["999.9"]
    first, second = post.payloads
    assert first["model"] == llm.GROQ_MODEL and first["messages"][0]["role"] == "system"
    assert first["tools"][0]["function"]["parameters"]["type"] == "object"
    assert "strict" not in first["tools"][0]
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second["messages"][2]["tool_calls"][0]["id"] == "c1"
    assert second["messages"][3]["tool_call_id"] == "c1"


def test_narrative_through_groq():
    facts = {"net_p50_gwh": 761.3, "p90_gwh": 663.8}
    post = FakePost([_reply("Net P50 is 761.3 GWh and P90 is 663.8 GWh.")])
    n = narrative.generate({}, client=llm.GroqClient("k", post=post), prompt=narrative.EYA_PROMPT, facts=facts)
    assert n.text and not n.unverified_numbers and n.attempts == 1


def test_from_settings_prefers_free_groq():
    env = {"GROQ_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}
    client, provider, model = llm.from_settings(env.get)
    assert provider == "groq" and isinstance(client, llm.GroqClient) and model == llm.GROQ_MODEL
    assert llm.from_settings({}.get) is None
    assert llm.from_settings({"LLM_PROVIDER": "groq"}.get) is None
