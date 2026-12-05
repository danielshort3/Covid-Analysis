# Seven-day adult ICU occupancy evaluation protocol

This protocol fixes the choices for a retrospective test on dates beyond the original June 2023 snapshot. The forecast unit is one eligible state or territory on one calendar day. Each state-day receives equal weight.

## Outcomes and inputs

A positive means the reported adult ICU bed utilization in the same state was at least 90% on any of the following seven calendar dates. Require a reported current occupancy and all seven future occupancies. Reindex the calendar inside each state. Leave missing dates missing and exclude examples with incomplete outcomes. Preserve reported ratios above one. Treat negative utilization or counts as missing.

Use the four utilization series in the original notebook: adult ICU beds, inpatient beds, inpatients with COVID-19, and adult ICU beds occupied by patients with COVID-19. Include their same-day reported ratios, numerators, denominators and coverage counts; one-day changes; trailing means over 7 and 14 dates using available observations; the difference of those means; and lags of 1, 3, 7 and 14 calendar days for each ratio. Encode state using training data only. XGBoost handles missing numeric predictors. Compute every predictor from the current day or earlier within the same state before filtering outcome rows.

## Development and holdout

| Purpose | Input snapshot | First forecast date | Last forecast date |
| --- | --- | --- | --- |
| Fit preprocessing, class weight and trees | Original repository CSV | First eligible date | 2022-06-23 |
| Choose number of trees by validation ROC AUC | Original repository CSV | 2022-07-01 | 2022-12-24 |
| Select the alert cutoff | Original repository CSV | 2023-01-01 | 2023-06-10 |
| Final evaluation | HHS RAW series g62h-syeh | 2023-07-01 | 2024-04-20 |

The seven outcome days of the last training forecast precede validation. The same rule separates validation from calibration. Obtain at least 14 June 2023 warm-up days for the final period and observations through April 27, 2024 for its outcomes. Record the SHA-256 digests of the two extracts. Reporting-day vintages are unavailable: these are retrospective measurements and the agency can revise history.

## Model and decision rule

Use CPU XGBoost with 1,200 trees maximum, depth 6, learning rate 0.02, row/column sampling 0.8, histogram trees, seed 42 and one training thread. The positive class weight is training negatives divided by training positives. Select the best validation ROC AUC iteration with 50-round early stopping. Do not refit using validation, calibration or holdout. Freeze XGBoost and its alert cutoff before scoring the later extract.

Among distinct calibration scores, evaluate thresholds that issue at least one alert using score greater than or equal to the cutoff. Retain thresholds with empirical precision of at least 75%. Choose highest recall, then highest precision, then highest cutoff. If none qualify, report the absent operating point and ranking metrics. An empty alert set has undefined precision. Include the simple persistence rule on the same eligible rows: alert when current reported adult ICU occupancy is at least 90%, and rank by current occupancy.

For each rule report eligible rows, jurisdictions, date range, positives, prevalence, alerts, true positives, false positives, false negatives, precision and recall. For continuous scores report average precision and ROC AUC. Count overlapping forecast dates separately and label the unit as a state-day; these counts do not measure independent hospital incidents. Report the observed comparison regardless of which method wins. Preserve the original map scores and feature figure as historical artifacts.
