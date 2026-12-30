# WindScope

Two tools that take over the slow, manual work on either side of WindPRO. Flow and wake modelling stay in WindPRO.

1. Mast data validation. Give it the raw logger file. It finds and removes the faulty readings, says why for each one, and writes a clean
   time series for WindPRO and a QC report.
2. WindPRO results to EYA Excel. Give it the PARK "Result to file" export. It applies losses and uncertainty and writes the EYA report
   tables: site and phase sheets with live formulas, power curve chart, UTM coordinates, logo, A4 print pages.

## How AI is used

- A fault model (gradient-boosted trees) compares every sensor with what the rest of the mast implies, and finds faults that fixed rules
  miss, such as a cup that still turns but reads 20 % low.
- It learns from masts an engineer has already cleaned. Each mast is scored before it is learned from, so the accuracy shown is for
  data the model had not seen.
- Periods that stay doubtful go to a language model (Groq, openai/gpt-oss-120b). It gets measured evidence only, never the data, the site name,
  coordinates or dates. An answer that quotes a number it was not given is rejected.
- No energy number comes from a language model. The EYA tables are plain, tested calculations.

## Accuracy

    A public real mast it never saw,           95.4 % of what the engineer removed was found (rules alone 80.3 %),
    against its engineer's own flags           0.1 % of what the engineer kept was removed
    Faults planted in that mast's real wind    anemometers: 90.5 % of faulty readings found (rules alone 4.5 %)
                                               vanes: 99.3 %, healthy readings removed: 0.46 %
                                               mean speed of a damaged anemometer: 3.3 % off before, 0.2 % after
    40 made-up masts not used for training     anemometers: 91.5 %, vanes: 49.1 % (many have only one vane)
    EYA Excel formulas                         evaluated in the tests, equal to the Python calculation

Most of the engineer's flags are three sensors that failed for months, which is easy. Icing and errors under about 12 % are the weak spots.
The Accuracy tab measures it on your own masts, by comparing with a file you cleaned. Details: docs/AUTO_VALIDATION.md

## Run

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Step by step for a Mac or Windows: docs/RUN_LOCALLY.md. The Groq key is free and optional (GROQ_API_KEY in .streamlit/secrets.toml).
Tests: pytest -q. They run offline.

## What is inside

    streamlit_app.py, app/       the two tools
    windscope/ingest/            mast file reader (NRG, Windographer, Campbell, CSV, Excel), boom merge
    windscope/qc.py              rules: range, stuck, spikes, dead sensor, vertical consistency
    windscope/autoqc/            fault model, doubtful periods, learning from cleaned masts
    windscope/ai/                the Groq call and the check on numbers it quotes
    windscope/export/            time series file for WindPRO
    windscope/eya/               PARK reader, losses and P-values, Excel tables, layout checks
    docs/AUTO_VALIDATION.md      how the validation works, results and limits
    docs/METHODOLOGY.md          how each result is computed

## Data

All sample data is made up (scripts/make_sample_data.py). No client or employer data is included.
