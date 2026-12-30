# WindScope methods

How each result is computed, one section per topic.

# Mast data validation

## Reading a SymphoniePRO export
The NRG SymphoniePRO txt export carries the site properties and a sensor history in its header: channel, sensor type,
height, boom bearing, scale factor and offset. WindScope reads these and names each column by kind and height
(WS_120_NNW, WD_118, T_115, P_119). Two anemometers at one height keep their boom direction in the name.

## Data loading
Logger files are renamed to a standard scheme (WS_<h>, WS_<h>_SD, WD_<h>, T_<h>, P_<h>) through the sensor table, then
reindexed onto a continuous 10-minute axis so missing records become explicit NaN rows. Recovery rates are counted
against that full axis, not against the rows the logger happened to write.

## Quality control
Checks per channel: plausible range, flatline (same value for 6 or more consecutive valid records above 0.5 m/s, so true
calms are not flagged), isolated spikes (a jump away from both neighbours larger than 6 robust sigma of first
differences), and vertical consistency between adjacent anemometers (difference above 5 m/s). The vertical check only
compares records where both sensors passed their own checks, so a stuck sensor does not get its healthy neighbour
removed. Flags are stored separately from data, raw data is never overwritten, and every removal can be traced to a check.
Limitation: with two sensors the vertical check cannot tell which one is wrong. It compares single anemometers per height, so
heights with two booms are left to the fault model (AUTO_VALIDATION.md).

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

## File for WindPRO
The time series export is tab separated with blanks for removed values, which WindPRO's meteo object imports directly.

# WindPRO results to EYA Excel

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
