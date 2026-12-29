"""Run the scorecard from the command line.

    python -m windscope.evals --rules           stand-in rules, no key needed, under a minute
    python -m windscope.evals                   the real model from your settings; stops at the daily limit, resumes next time
    python -m windscope.evals --limit 5         only the next 5 cases
"""
from __future__ import annotations

import argparse
import os
import re
from functools import partial
from pathlib import Path

import toml          # comes with Streamlit

from ..agent import standin
from ..ai import llm
from . import scorecard

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "scorecard"


def _settings():
    p = ROOT / ".streamlit" / "secrets.toml"
    secrets = toml.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return lambda k: secrets.get(k) or os.environ.get(k)


def main():
    a = argparse.ArgumentParser(prog="python -m windscope.evals")
    a.add_argument("--rules", action="store_true", help="use the stand-in rules instead of a model")
    a.add_argument("--limit", type=int, help="run at most this many new cases")
    a.add_argument("--fresh", action="store_true", help="delete this model's saved results and start again")
    a = a.parse_args()
    if a.rules:
        client, model = standin.RulesClient(), standin.MODEL
    else:
        cfg = llm.from_settings(_settings())
        if cfg is None:
            raise SystemExit("No key found. Put GROQ_API_KEY in .streamlit/secrets.toml, or use --rules.")
        client, _, model = cfg
        if isinstance(client, llm.GroqClient):
            client._post = partial(llm._http_post, retries=8)      # wait out the per-minute limit
    path = OUT / (("rules" if a.rules else re.sub(r"[^\w.-]+", "_", model)) + ".json")
    if a.fresh and path.exists():
        path.unlink()
    t = scorecard.run(client, model, path, limit=a.limit)["totals"]
    print(f"\n{model}: {t['passed']} of {t['cases']} cases passed. Issues found {t['issues_found_pct']} %, "
          f"questions justified {t['questions_justified_pct']} %.\nSaved to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
