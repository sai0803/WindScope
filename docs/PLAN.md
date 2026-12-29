# WindScope plan

Rules: engineering calcs hand-written and tested against windpowerlib first; AI comes last and
only calls tested functions; every number shown to the user comes from code, never from the LLM.

## Phases

1. Setup, data loading, QC                                  done
2. Weibull, shear, density, power curve, AEP, P-values      done
3. Streamlit dashboard (dark SCADA style) + scenarios        done
4. AI analytics layer (below)                               done (4e as keyword retrieval)
5. Tests, methodology docs                                  done; deploy + push pending GitHub repo

6. V2: EYA copilot around WindPRO                            done
   mast ingest and QC -> WindPRO exports; WindPRO results -> Excel appendix, QA, AI draft text;
   checker for existing appendices

7. V3: AI analyst agent                                      done; model score pending
   agent with engineer approval enforced in code, 50-case scorecard with a no-AI baseline
   next: document assistant with page citations over public guidelines, then a Model Context Protocol server

## AI analytics layer (phase 4)

Chosen because each one maps to a real pain point in WRA/EYA work, so it is defensible in an interview.

4a. Power curve anomaly detection on SCADA data
    Fit the expected power curve from data (binned median), then an IsolationForest on
    (wind speed, power, residual, pitch/rotor features if present). Classify flagged points
    into curtailment, under-performance, stuck/zero output. Output: lost energy estimate per
    category. Hiring managers in O&M and asset management care about this directly.

4b. ML gap filling for mast data
    Reconstruct QC-removed records of the top anemometer from the other heights, direction,
    hour and the reference series with gradient boosting. Evaluated on artificially removed
    blocks, compared against the classic linear-ratio fill. Raises data recovery honestly.
    (ML long-term correction / MCP stays in the separate flagship project; WindScope
    links to it rather than duplicating it.)

4c. Tool-calling analyst assistant
    Chat panel where the user asks "what is P90 with a 5 MW turbine at 140 m and 8% wake?".
    The LLM picks and parameterises tested functions (run_scenario, weibull_fit, etc.) and
    explains the result. It is never allowed to do arithmetic itself.

4d. Auto-generated EYA report narrative with a numeric guardrail
    The LLM writes the summary section of the report from a JSON of computed results. A checker
    extracts every number in the text and rejects the draft if any number is not in the results.
    This is the "LLM never computes numbers" rule enforced in code, a strong interview story.

4e. Optional: retrieval over the methodology docs so the assistant can cite which method and
    which standard clause a number came from.

## Interview talking points to prepare per module
- why three Weibull methods and why WAsP preserves energy
- why the WindPRO density correction differs from IEC above rated
- why MoMM instead of a plain mean when months are missing
- why the vertical QC check only compares sensors that passed their own checks
- energy sensitivity to wind speed (~1.3-2x) and how speed uncertainty becomes energy uncertainty
