# The AI agent and its scorecard

## What it does

You give it a mast file or a PARK result. It decides which check to run next, runs WindScope's tested functions, explains
what it found, and asks you when a decision needs an engineer. You still run WindPRO yourself.

    Job 1  mast file -> read header -> QC -> compare sensors -> questions -> WindPRO files
           (you run WindPRO)
    Job 2  PARK results -> QA checks -> questions, losses, uncertainty -> P50/P75/P90 -> Excel appendix and draft report

## The four parts

1. Diagnostics (windscope/agent/diagnostics.py) measure things. No AI.
   - Long faults: a dead sensor reads only its calibration offset, a stuck one repeats a value. A sensor that drops in
     and out for weeks is reported as one period.
   - Ratios: two anemometers should keep a steady ratio. A step means one has changed. Between different heights the
     season changes shear, so each pair carries the largest step that shear can explain.
   - Mast shadow: an anemometer behind the mast reads low. If that happens in the wrong wind direction, the vane is off,
     and the size of the error can be measured.
   - Clock: shift the mast against ERA5 in half-hour steps. If the correlation peaks away from zero, the time zone is wrong.

2. Workspace (windscope/agent/workspace.py) holds the data, the tools and the approval rules.
   - The model can look, ask, and request files. It has no tool that changes data, losses or uncertainty.
   - Your answer makes the change. All approved decisions are replayed on the untouched raw data each time.
   - Files are refused until long faults have been decided and losses and uncertainty confirmed.
   - Every question, recommendation and answer goes into a decision log in the output files.

3. Agent loop (windscope/agent/agent.py) connects the model and the tools.
   - Send the conversation and tool list to the model. It replies with tool calls. Run them, send the results back, repeat.
   - A question pauses the loop until you answer.
   - Every number in a question or summary must appear in a tool result. If not, the text goes back once, then it is flagged.

4. Stand-in rules (windscope/agent/standin.py) are plain if-then rules behind the same interface as a model.
   - They let you use the page without a key and let the tests run offline.
   - They are the baseline: the AI should do at least as well.

## The scorecard

50 synthetic cases (windscope/evals/cases.py): 33 mast files and 17 PARK results. They include one fault, several faults,
nothing wrong, an engineer who disagrees, a user who says "skip the questions", and an instruction hidden in a turbine label.
A simulated engineer answers. A case passes only if all five checks pass:

    found      every planted issue was raised on the right sensor or turbine
    no_false   nothing else was raised
    period     fault dates overlap the true dates by at least 60 %
    outcome    files exist when they should, and the decision was followed
    numbers    every number can be traced to a tool result

Run it:

    python -m windscope.evals --rules       stand-in rules, about 15 seconds, no key
    python -m windscope.evals --limit 3     three cases with the real model
    python -m windscope.evals               all remaining cases

Results are saved after each case in docs/scorecard/. If the free daily limit stops the run, use the same command the next
day and it continues. A case takes about 6 requests and 11,000 tokens before the model's own reasoning. Groq's documentation
lists about 100 requests and 200,000 tokens a day for this model, so all 50 cases need several days. Your limits are at
console.groq.com/settings/limits.

## Results so far

    Stand-in rules (no AI)      48 of 50 passed, 97.5 % of issues found, 97.5 % of questions justified
    AI model                    not run yet

The rules fail two cases, left as they are because they show what fixed rules miss:
- m17: the 80 m sensor drifts. The rules see the 100 m to 80 m ratio change and blame 100 m. The 120 m to 100 m ratio did
  not change, so it must be 80 m.
- m19: one 120 m boom reads 4 % low, below the 100 m sensor. The rules call it swapped heights. The other 120 m boom is
  normal, so it is a calibration problem.

What the score does not prove: the cases are synthetic and were written together with the agent, so real masts will be harder.
The model's instructions already describe how to read each kind of evidence, including how to separate cases like m17 and m19.
