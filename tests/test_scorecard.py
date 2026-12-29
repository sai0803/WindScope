"""The scorecard itself: cases are sound, scoring can fail, and an interrupted run resumes."""
import json

import pytest

from windscope.agent import standin
from windscope.ai.llm import DailyLimit
from windscope.evals import cases, scorecard


def test_fifty_unique_cases():
    ids = [c.id for c in cases.all_cases()]
    assert len(ids) == len(set(ids)) == 50


def test_overlap():
    assert scorecard.overlap("2025-01-01", "2025-01-11", "2025-01-06", "2025-01-16") == pytest.approx(1 / 3)
    assert scorecard.overlap("2025-01-01", "2025-01-02", "2025-02-01", "2025-02-02") == 0


def test_silent_agent_fails_faulty_cases():
    """An agent that never asks must not score: the approval rules also keep it from producing files."""
    class Silent(standin.RulesClient):
        def _next(self, done, last, first, questions, final):
            return super()._next(done, last, first, [], final)
    c = next(c for c in cases.all_cases() if c.id == "m05")
    r = scorecard.score(c, scorecard.simulate(c, Silent(), "silent"))
    assert not r["passed"] and not r["found"] and not r["outcome"]


def test_saved_baseline_matches_the_code(root):
    """The published rules score is what the code gives today (every fifth case, to keep the suite quick)."""
    saved = {r["id"]: r["passed"] for r in json.loads((root / "docs/scorecard/rules.json").read_text())["rows"]}
    assert len(saved) == 50
    for c in cases.all_cases()[::5]:
        assert scorecard.score(c, scorecard.simulate(c, standin.RulesClient(), "r"))["passed"] == saved[c.id], c.id


def test_run_stops_at_the_daily_limit_and_resumes(tmp_path):
    some = [c for c in cases.all_cases() if c.job == "eya"][:3]
    path = tmp_path / "r.json"

    class Limited(standin.RulesClient):
        left = 7

        def _create(self, **kw):
            self.left -= 1
            if self.left < 0:
                raise DailyLimit("limit")
            return super()._create(**kw)
    r = scorecard.run(Limited(), "m", path, some, log=lambda *_: None)
    assert r["totals"]["cases"] == 1
    r = scorecard.run(standin.RulesClient(), "m", path, some, log=lambda *_: None)
    assert r["totals"]["cases"] == 3
    with pytest.raises(ValueError):
        scorecard.run(standin.RulesClient(), "other", path, some)
