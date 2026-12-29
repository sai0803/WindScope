# WindScope

Wind resource and energy yield assessment from met mast data, with an AI analytics layer on top.

Upload 10-min mast data and a long-term reference, pick a turbine, set loss and uncertainty assumptions, and get the
wind resource assessment (WRA) and energy yield assessment (EYA): QC, wind rose, Weibull, diurnal shear, hub-height
density, long-term correction, gross and net AEP, P50/P90 and scenario comparison. The AI layer adds power curve
anomaly detection on SCADA, ML gap filling, a tool-calling analyst assistant and an LLM-written report summary.

## Where it fits in a real project

WindScope does not try to replace WindPRO or WAsP. Flow and wake modelling stay in WindPRO. WindScope takes over
the slow, error-prone work on either side of it:

    1. Mast data to WindPRO       raw mast file (NRG, CSV, Excel) -> sensor table from the file header -> automatic
                                  validation (rules plus a fault model that learns from your cleaned masts) -> mast-shadow boom merge -> QC log
                                  -> ERA5 reference fetch and screening (r2, time-zone lag) -> WindPRO-ready time
                                  series txt and WAsP .tab
    2. WindPRO results to EYA     PARK "Result to file" export -> loss and uncertainty cascade per WTG -> P50/P75/P90
                                  and PLF per WTG and per phase -> Excel report tables (site, phases, power curve
                                  chart, UTM coordinates, logo, A4 print pages) with live formulas -> layout and
                                  result QA -> AI-drafted report sections with the numeric guardrail
    3. Check an existing appendix finds mislabelled P tables, hard-coded capacity constants, formula ranges that miss
                                  rows, columns that differ from the WindPRO export and uncertainty inputs, in any
                                  EYA workbook built the usual way
    4. Resource and yield         the single-mast WRA/EYA engine below (V1), for quick screening and teaching

An AI agent can run workflows 1 and 2 for you. It chooses the next check, runs the tested functions, explains problems such
as a dead anemometer or a wrong time zone, and stops for the engineer's decision. It cannot change data or assumptions
itself: approvals are enforced in code. A 50-case scorecard measures how often it is right. See docs/AGENT.md.

Design rule: every engineering number comes from hand-written, tested code. The LLM chooses which tested function to
call and explains the result; a numeric guardrail rejects any number in its text that the tools did not return.

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q
    streamlit run streamlit_app.py

The assistant and the AI-drafted report text need an LLM key. The default is Groq's free tier (model
openai/gpt-oss-120b): get a key at console.groq.com/keys and put GROQ_API_KEY in .streamlit/secrets.toml (see
secrets.toml.example) or in the app's Secrets on Streamlit Cloud. Setting LLM_PROVIDER = "anthropic" with
ANTHROPIC_API_KEY switches to Claude. Everything else runs without a key.

## What is inside

    windscope/io.py          logger CSV loading, standard column names, regular time axis
    windscope/qc.py          range, flatline, spike, vertical-consistency checks, recovery rates
    windscope/resource.py    monthly / diurnal means, MoMM, wind rose, sector stats, representative TI
    windscope/weibull.py     Weibull fits: MLE, moments (Justus), WAsP (energy-preserving)
    windscope/shear.py       power / log law, alpha and z0 fits, diurnal-alpha extrapolation
    windscope/density.py     hub-height air density from T and P
    windscope/powercurve.py  power curves, IEC and WindPRO-style density correction
    windscope/longterm.py    variance-ratio MCP per direction sector
    windscope/aep.py         gross AEP (time series, calendar-weighted, Weibull), losses, net AEP, P-values
    windscope/scenarios.py   turbine / hub height / fleet comparison through the full chain
    windscope/pipeline.py    one tested path from raw data to P90, used by the dashboard and the assistant
    windscope/ingest/          SymphoniePRO txt reader, boom merge, ERA5 (Open-Meteo) fetch and reference screening
    windscope/autoqc/          automatic validation: fault model, doubtful periods, learning from cleaned masts
    windscope/export/          WindPRO time series txt, WAsP .tab writer and reader
    windscope/eya/park.py      WindPRO PARK result reader (xlsx or txt, header and separator detection)
    windscope/eya/cascade.py   per-WTG and per-phase loss cascade, PLF, P-values
    windscope/eya/excel.py     Excel EYA appendix with live formulas, one sheet per phase, QA and summary sheets
    windscope/eya/qa.py        layout QA (spacing ellipse, duplicates, outliers) and workbook checker
    windscope/ai/anomaly.py    SCADA power curve anomalies: empirical curve, z-scores, IsolationForest, rules, lost energy
    windscope/ai/gapfill.py    gradient boosting gap filling with block hold-out evaluation vs ratio baseline
    windscope/ai/tools.py      the functions the assistant may call
    windscope/ai/assistant.py  tool-calling loop with numeric guardrail
    windscope/ai/llm.py        provider switch: Groq (free, default) or Anthropic, one request shape for both
    windscope/ai/narrative.py  report summary generation, checked and regenerated on failure
    windscope/ai/guardrail.py  number extraction and precision-aware matching
    windscope/agent/           the agent: diagnostics, tools with approval rules, loop, no-AI stand-in rules
    windscope/evals/           50-case scorecard: python -m windscope.evals --rules
    streamlit_app.py, app/     dashboard, one page per workflow
    scripts/                   synthetic sample data generators
    docs/RUN_LOCALLY.md        step-by-step setup on Windows or a Mac, free Groq key
    docs/AUTO_VALIDATION.md    how automatic validation works, what it learned from, results and limits
    docs/AGENT.md              how the agent and the scorecard work
    docs/METHODOLOGY.md        methods, one section per topic (also the assistant's retrieval corpus)

## Validation

    Hellman power law, log law             vs windpowerlib.wind_speed      exact
    Ideal-gas density                      vs windpowerlib.density         < 0.1 %
    Power curve interpolation              vs windpowerlib.power_output    exact
    Variable-exponent density correction   vs windpowerlib                 exact
    Shear + power curve chain              vs windpowerlib.ModelChain      exact
    Weibull MLE                            vs scipy.stats.weibull_min.fit  < 0.01 %
    Weibull vs time-series AEP             same synthetic sample           < 0.5 %
    Variance ratio MCP                     recovers a known linear relation exactly, preserves variance
    Anomaly detector (synthetic labels)    downtime P/R 1.00/1.00, curtailment 1.00/0.82, sensor drift 0.96/0.96,
                                           underperformance 0.63/0.81, any anomaly 0.87/0.92
    Gap filling (6 h hidden blocks)        RMSE 0.045 m/s vs 0.077 m/s for the ratio method

    Excel appendix formulas               evaluated with pycel             equal to the Python cascade
    Workbook checker                       seeded faults in a synthetic appendix are all found

    Automatic validation (planted faults)  91.8 % of faulty anemometer readings removed, 0.21 % of healthy ones; rules alone 17.3 %

    Agent scorecard, stand-in rules       48 of 50 cases (baseline without AI; the model has not been scored yet)

AI tests use a fake client, so the suite runs offline and free.

## Data

All sample data is synthetic (scripts/make_sample_data.py, scripts/make_sample_scada.py, scripts/make_sample_v2.py), loosely modelled on a
South Indian inland site: strong SW monsoon from about 255 deg, weaker NE monsoon from about 75 deg, high night-time
shear. Power curves are generic, not OEM curves; windpowerlib's open turbine library is also available. No client
or employer data is included.

## Limitations

- Single-mast, single-point assessment: no flow model or wake model, so wake loss is an input.
- The LT series is hourly (reference resolution); 10-min variability inside the hour is not reconstructed.
- Uncertainty components are user inputs, not derived.
- The ML MCP version lives in a separate project.
- Wake losses come from WindPRO; WindScope does not compute them.
- The ERA5 fetch uses the Open-Meteo archive API, whose free tier is for non-commercial use. For client work use a
  licensed source (Copernicus CDS, a commercial API) and upload the series instead.
