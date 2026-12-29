# WindScope methodology

Each section below is one topic. The assistant's explain_method tool returns these sections verbatim, so the
explanations a user gets in chat are the same ones reviewed here.

## Data loading
Logger CSVs are renamed to a standard scheme (WS_<h>, WS_<h>_SD, WD_<h>, T_<h>, P_<h>) through a column map, then
reindexed onto a continuous 10-minute axis so missing records become explicit NaN rows. Recovery rates are counted
against that full axis, not against the rows the logger happened to write.

## Quality control
Checks per channel: plausible range, flatline (same value for 6 or more consecutive valid records above 0.5 m/s, so true
calms are not flagged), isolated spikes (a jump away from both neighbours larger than 6 robust sigma of first
differences), and vertical consistency between adjacent anemometers (difference above 5 m/s). The vertical check only
compares records where both sensors passed their own checks, so a stuck sensor does not get its healthy neighbour
removed. Flags are stored separately from data, raw data is never overwritten, and every removal can be traced to a check.
Limitation: with two sensors the vertical check cannot tell which one is wrong; with three it could vote, and the ML
anomaly layer is the general answer.

## Annual mean wind speed
The mean of monthly means (MoMM) averages all valid instances of each calendar month and then averages the 12 months
weighted by days. A 15-month campaign counts three months twice, and gaps cluster in some seasons; a plain mean of all
records is biased by both. Months below 80 % coverage are excluded.

## Weibull fitting
Three methods are offered. Maximum likelihood fits the whole histogram best. Moments (Justus) uses
k = (sd/mean)^-1.086. The WAsP method fixes the mean cube of wind speed (so the mean power density is exact) and the
observed fraction of time above the mean speed. Because energy goes with the cube of speed, WAsP is preferred for yield.
A single Weibull is a poor fit for bimodal monsoon climates, which is why gross AEP is computed from the time series and
the Weibull AEP is only a cross-check.

## Wind shear
Power law v2 = v1 (h2/h1)^alpha, alpha fitted by least squares on log mean speed against log height using concurrent
records only. Log law v2 = v1 ln((h2-d)/z0) / ln((h1-d)/z0) with displacement d = 0.7 x obstacle height. For hub-height
extrapolation a median alpha per hour of day is applied to each record, because night-time stable conditions give much
higher shear than daytime convective conditions, and a single alpha would misplace energy across the day.

## Air density
rho = p / (R_d T) with R_d = 287.058 J/(kg K). Temperature is moved to hub height with the standard lapse rate of
-6.5 K/km and pressure with the hypsometric equation. Without a barometer, ISA pressure at site elevation is used.

## Power curve and density correction
Power curves are linearly interpolated, with zero output below cut-in and above cut-out. Two density corrections:
IEC 61400-12-1 for pitch-regulated turbines normalises wind speed with v (rho/rho0)^(1/3). The WindPRO / Svenningsen
method shifts the curve's speeds with an exponent of 1/3 below 7.5 m/s rising to 2/3 above 12.5 m/s, which avoids
over-correcting near rated power. The WindPRO method is validated exactly against windpowerlib.

## Long-term correction
The variance ratio MCP method: v_site = mu_s + (sd_s/sd_r)(v_ref - mu_r), fitted per 30-degree sector on concurrent
hourly data, with an all-data fit for sectors with fewer than 100 hours. Unlike least squares it preserves the variance
of the site series, so the predicted distribution and the energy are not squashed. The fitted relation is then applied
to the full 20-year reference to build a long-term site series. A machine learning version of MCP is a separate project.

## Gross energy
Gross AEP = mean turbine power over the long-term hub-height series x 8766 hours. For the measured period alone, mean
power is computed per calendar month and weighted by days (the energy equivalent of MoMM). The Weibull integration
P(v) f(v) over 0.05 m/s bins with exact CDF bin probabilities is a cross-check.

## Losses
Losses are applied multiplicatively in the standard EYA categories: wake, availability, electrical, turbine
performance, environmental, curtailment, other. Net = gross x product of (1 - loss). Each loss acts on what remains after
the previous one, which is why 10 % plus 10 % is 19 %, not 20 %.

## Uncertainty and P-values
Independent uncertainty components in % of energy are combined by root sum of squares. Inter-annual variability shrinks
with the square root of the number of years, which is why a 10-year P90 is higher than a 1-year P90. Assuming a normal
distribution, P_x = P50 (1 - z_x sigma), with z = 1.2816 for P90. Wind speed uncertainties convert to energy through the
sensitivity ratio (percent energy change per percent wind speed change), typically 1.2 to 2.5.

## Power curve anomaly detection
An empirical power curve is built from the SCADA data itself as a binned median, refitted after removing points beyond
3 robust sigma. Each record gets a residual z-score. A 1-day rolling median of z, computed only over partial-load
records, exposes sustained shifts. An IsolationForest scores how unusual each record is across wind speed, power,
residuals, power variability, pitch and rotor speed. Rules then assign categories: zero output with wind is downtime,
a flat power plateau well below the curve is curtailment, a sustained negative shift is underperformance, a sustained
positive shift usually means the nacelle anemometer reads low. Lost energy is the expected minus actual output summed
over the downtime, curtailment and underperformance records. On the synthetic data the detector is scored against
known labels with precision and recall.

## ML gap filling
A gradient boosting regressor predicts the top anemometer from the lower anemometers, turbulence intensity, direction,
hour, month and the reference series. It is evaluated by hiding blocks of 6 hours of valid data, filling them with the
model and with the classic ratio method, and comparing RMSE and bias. Only records where at least one predictor exists
are filled, and filled records are flagged so they can be excluded.

## AI assistant and the numeric guardrail
The language model never calculates. It chooses which tested function to call and with what inputs, and explains the
result. Every number in its final answer and in the generated report narrative is checked against the numbers the tools
returned: a number passes if it equals a tool value at the precision it is written with. Answers with unverified
numbers are flagged in the interface and the narrative is regenerated once with the offending numbers listed.

## Reading a SymphoniePRO export
The NRG SymphoniePRO txt export carries the site properties and a sensor history in its header: channel, sensor type,
height, boom bearing, scale factor and offset. WindScope reads these and names each column by kind and height
(WS_120_NNW, WD_118, T_115, P_119). Two anemometers at one height keep their boom direction in the name.

## Dead-sensor (offset) check
A disconnected analog sensor does not read zero, it reads its calibration offset. An anemometer reading exactly its
offset is flagged only when another anemometer reads above 2 m/s at the same time, so genuine calms are kept.
Temperature, pressure and humidity readings equal to the offset are flagged directly.

## Mast-shadow boom merge
With two booms at one height, each boom is in the mast shadow when the wind comes from within 30 degrees of the
direction opposite its boom. The merged series uses the upwind boom in its partner's shadow sector, the mean of both
elsewhere, and the surviving boom when the other failed QC. The source of every record is kept.

## QC log
Every flag is turned into contiguous periods (channel, check, start, end, records, hours) so the log can go into the
report appendix as it is.

## Reference data screening
ERA5 at 100 m is fetched for the grid nodes around the mast. Mast data is converted from the logger time zone to UTC,
and the hourly correlation is computed at lags of -6 to +6 hours. A best lag that is not zero almost always means a
time-zone mismatch, not physics. Hourly, daily and monthly r2 and the site-to-reference ratio are reported per node.

## WindPRO exports
The time series export is tab separated with blanks for missing values, which WindPRO's meteo object imports directly.
The WAsP .tab file holds the sector-wise frequency table (12 sectors, 1 m/s bins, per mille).

## EYA cascade
Gross and wake loss per WTG come from the WindPRO PARK result (gross = result / efficiency). Other losses combine
multiplicatively: D = product of (1 - loss_i). Array loss = 1 - (1 - wake) D. Net P50 = gross (1 - array loss).
PLF = net / (rated MW x 8766 h). With total uncertainty sigma in % of energy, P_x = NORMINV(1 - x, P50, sigma P50),
so P90 = P50 (1 - 1.2816 sigma). The Excel appendix writes these as live formulas so a reviewer can trace each cell.
Phase sheets link to the losses, uncertainty and capacity basis on the first sheet. The basis and the hours sit in column V,
outside the printed area. When the export has only longitude and latitude, easting and northing are computed with the
Krueger series (WGS84 UTM, one zone for the whole site), which agrees with pyproj to less than a millimetre.

## Layout and result QA
Spacing is checked with an ellipse, 7 rotor diameters along the prevailing wind axis and 5 across. Wake loss outliers
use a robust z-score above 3.5; gross yield is regressed on free wind speed and residuals above 4 robust sigma are
flagged. Duplicate labels, missing values, hub heights that differ from the stated one, gross capacity factors outside
15 to 60 % and a capacity basis that differs from the power curve's maximum are also reported.

## Workbook checker
For an existing appendix the checker compares the WTG labels of the AEP table and the P table row by row, looks for
hard-coded capacity x hours constants in formulas, checks that every formula range over the WTG table covers all its
rows, and reports the uncertainty input. When the workbook also holds the WindPRO export, elevation, gross, wake and wind
speed are compared with it per turbine; a column with the same values in another order is reported as pasted against the
wrong turbines. These are the faults that survive copy-paste between projects.
