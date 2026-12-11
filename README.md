# WindScope

Wind resource and energy yield assessment from met mast data, with an AI analytics layer on top.

Upload 10-min mast data and a long-term reference, pick a turbine, set loss and uncertainty assumptions, and get the
wind resource assessment (WRA) and energy yield assessment (EYA): QC, wind rose, Weibull, diurnal shear, hub-height
density, long-term correction, gross and net AEP, P50/P90 and scenario comparison. The AI layer adds power curve
anomaly detection on SCADA, ML gap filling, a tool-calling analyst assistant and an LLM-written report summary.

Design rule: every engineering number comes from hand-written, tested code. The LLM chooses which tested function to
call and explains the result; a numeric guardrail rejects any number in its text that the tools did not return.

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q
    streamlit run streamlit_app.py

The assistant and report narrative need an Anthropic API key in ANTHROPIC_API_KEY or .streamlit/secrets.toml
(see secrets.toml.example). Everything else runs without it.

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
    windscope/ai/anomaly.py    SCADA power curve anomalies: empirical curve, z-scores, IsolationForest, rules, lost energy
    windscope/ai/gapfill.py    gradient boosting gap filling with block hold-out evaluation vs ratio baseline
    windscope/ai/tools.py      the functions the assistant may call
    windscope/ai/assistant.py  Claude tool-calling loop with numeric guardrail
    windscope/ai/narrative.py  report summary generation, checked and regenerated on failure
    windscope/ai/guardrail.py  number extraction and precision-aware matching
    streamlit_app.py, app/     dashboard
    scripts/                   synthetic sample data generators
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

AI tests use a fake client, so the suite runs offline and free.

## Data

All sample data is synthetic (scripts/make_sample_data.py, scripts/make_sample_scada.py), loosely modelled on a
South Indian inland site: strong SW monsoon from about 255 deg, weaker NE monsoon from about 75 deg, high night-time
shear. Power curves are generic, not OEM curves; windpowerlib's open turbine library is also available. No client
or employer data is included.

## Limitations

- Single-mast, single-point assessment: no flow model or wake model, so wake loss is an input.
- The LT series is hourly (reference resolution); 10-min variability inside the hour is not reconstructed.
- Uncertainty components are user inputs, not derived.
- The ML MCP version lives in a separate project.
