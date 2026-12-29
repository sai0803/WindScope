# Interview notes

Short answers to the questions a hiring manager is likely to ask, with where to point in the code.

## Engineering

Why three Weibull methods? MLE fits the histogram, but energy goes with v^3, so the WAsP fit, which preserves the mean
cube exactly, is the one to trust for yield. Moments is a quick check. In monsoon climates a single Weibull fits badly
(two seasons), so AEP comes from the time series and Weibull AEP is only a cross-check. weibull.py, test_weibull.py.

Why a diurnal shear profile rather than one alpha? Night-time stable boundary layers give alpha around 0.27 on the
sample site, daytime around 0.12. One alpha moves energy between day and night, and with a power curve that is not
linear that biases AEP. shear.extrapolate_hourly_alpha.

Why MoMM and calendar-weighted AEP? A 15-month campaign has Oct-Dec twice; a plain mean overweights the low-wind
months. Weighting each calendar month by its days removes that. resource.long_term_mean_of_monthly_means,
aep.gross_aep_calendar_weighted.

Why variance ratio and not linear regression for MCP? Least squares regresses toward the mean, shrinking the predicted
variance, which under-predicts high winds and energy. Variance ratio keeps the site variance. longterm.py.

IEC vs WindPRO density correction? IEC scales speed with (rho/rho0)^(1/3) everywhere. WindPRO's exponent rises to 2/3
above 12.5 m/s so the curve is not over-corrected near rated. Validated exactly against windpowerlib.

Why multiplicative losses? Each loss acts on the energy left after the previous one: 10 % and 10 % is 19 %.

Why is the 10-year P90 higher than the 1-year P90? Inter-annual variability averages out over years, sigma_IAV/sqrt(N).

What does energy sensitivity mean? Percent energy change per percent wind speed change (about 1.2-2 here). It converts a
2 % anemometer uncertainty into an energy uncertainty.

## AI and ML

Why hybrid rules plus IsolationForest for anomalies? Rules are exact and explainable for faults you can define (zero
output with wind, flat plateau). The ML score catches what you did not define. Precision and recall are measured on
labelled synthetic data; on real SCADA the labels would come from the turbine status log.

Why is underperformance recall high but precision lower? A -12 % pitch fault sits inside the scatter of single 10-min
points, so detection relies on the 1-day rolling median; on fault days some healthy records get swept in. Event-level
scoring would rate it higher.

Why evaluate gap filling on blocks? Real gaps are blocks, and 10-min data is strongly autocorrelated, so random single
holes flatter every method.

How do you stop the LLM inventing numbers? It never computes: tools return values in every unit it may quote, the
system prompt forbids arithmetic, and guardrail.check compares every number in the answer with the tool results at
the precision it is written with. Failing narratives are regenerated once; failing chat answers are flagged in the UI.

Why a manual tool loop? The tools run in-process on the dashboard's data, and the loop is where the trace and the
guardrail live, so every answer is auditable.

## V2: the copilot around WindPRO

Why not build a flow model? WindPRO and WAsP are validated and accepted by lenders; a new model would not be. The time
goes into the steps around them: cleaning mast exports, preparing WindPRO inputs, and turning PARK results into the
EYA appendix and report. That is what WindScope automates.

Why the offset check? A dead anemometer reads its calibration offset, which passes range and spike checks. Requiring
another anemometer above 2 m/s separates a dead sensor from a real calm.

Why a workbook checker? Appendices are copied between projects. A sorted AEP table next to an unsorted P table, or a
capacity constant left from the last turbine, gives wrong P90s per WTG without any error. The checker finds both.

Where is the AI in V2? It drafts the executive summary, results and loss/uncertainty sections from the computed tables.
Every number in the draft is checked against those tables by the same guardrail as V1.

Why is the LLM provider switchable? The tool loop and guardrail are written against one request shape. A small adapter
(llm.py) translates it to Groq's OpenAI-compatible API, so the free tier works for the demo and Claude can be used for
client work, with the same tests. Since the model never computes numbers, swapping it does not change any result.

## V3: the agent

What makes it an agent and not a chatbot? The model decides the next step from what it just learned, runs it with a tool, and
continues until the job is done. A chatbot only answers.

What if the AI is wrong? It cannot change anything. It can only ask, and the engineer's answer makes the change. Files are
refused until the required questions are answered. These are checks in Python, not requests in the prompt.

What about an instruction hidden in an input file? Text in files is treated as data, and even if the model were fooled it has no
tool that approves anything. Case e17 tests this.

How do you know it works? 50 cases with known answers, including healthy files, because an agent that always finds a fault is
useless. The same cases run on plain if-then rules, so the AI has to beat a baseline.

Why did you not fix the two cases the rules fail? They show what the AI should add: weighing several pieces of evidence.
Tuning rules until they pass 50 of 50 would only prove that they fit those 50.

How do you find a vane error without another vane? The mast slows the wind behind it. Two opposite booms show where that shadow
falls, and the boom bearings say where it should fall. The difference is the vane error.

## Automatic validation

What does it do? It predicts what each sensor should read from the others on the mast and learns which differences are faults.

Why your own model and not an LLM? An LLM cannot judge a hundred thousand readings, and nobody could check its answer. Decision trees on
20 measured features take seconds, cost nothing and can be tested. The LLM only settles the few doubtful periods.

What is it trained on? Made-up masts with planted faults, because then the right answer is known. After that, raw and cleaned files of real
masts: whatever the engineer removed is a fault.

How do you avoid fooling yourself? Test masts are never training masts, and a real mast is scored before the model learns from it. A
random split of readings would leak, because neighbouring readings of one fault are almost copies of each other.

Where does it fail? Turned vanes: with two vanes that disagree, nothing says which one is wrong. So it asks.

## Resume entry

WindScope, wind resource and energy yield assessment platform (Python, Streamlit, scikit-learn, LLM tool calling via Groq / Claude API).
- Built a WRA/EYA engine (QC, Weibull, diurnal shear, density, variance-ratio MCP, losses, P50/P90) validated
  against windpowerlib, automated tests and CI.
- Added SCADA power curve anomaly detection (IsolationForest plus physics rules) with lost-energy attribution,
  92 % recall on labelled faults.
- Built an EYA copilot around WindPRO: SymphoniePRO ingest and QC with dead-sensor and mast-shadow handling,
  ERA5 screening, WindPRO exports, and PARK results to a formula-driven Excel appendix with automated QA.
- Built an LLM analyst assistant that only calls tested functions, with a numeric guardrail that rejects any
  number not produced by the engine.
- Built an AI agent that automates mast data QC, loss and uncertainty calculations and reporting around WindPRO, with engineer
  approval enforced in code, and a 50-case evaluation against a rule-based baseline. (Add the model's score once it has run.)
