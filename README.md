# Seven-day ICU occupancy forecasting

From July 1, 2023 through April 20, 2024, a warning based on current adult ICU occupancy caught **94 of 308 positive state-days**. A class-weighted XGBoost model caught **29**. Every model alert was correct in this period, but it caught only three of the 214 positive state-days that began below 90% occupancy. [Executed notebook](covid_analysis.ipynb)

One forecast covers one state or territory on one day. The outcome is positive if reported adult ICU occupancy reaches at least 90% on any of the following seven calendar dates. The test includes **15,930 state-days across 54 jurisdictions**. Positive outcomes accounted for **1.93%** of those rows. Overlapping windows can describe the same stretch of high occupancy.

| Later-period result | Current occupancy at least 90% | XGBoost at frozen cutoff |
| --- | ---: | ---: |
| Alerts issued | 119 | 29 |
| Correct alerts | 94 | 29 |
| False alarms | 25 | 0 |
| Missed positive state-days | 214 | 279 |
| Precision | 79.0% | 100% |
| Recall | 30.5% | 9.4% |
| Average precision | 0.521 | 0.446 |
| ROC AUC | 0.906 | 0.940 |

The simple rule caught more positive state-days and had higher average precision when ranked by current occupancy. XGBoost ranked better by ROC AUC, and its 29 alerts came from the District of Columbia, Georgia and Rhode Island. Twenty-six of those alerts occurred when adult ICU occupancy was already at or above 90%. [State-day predictions](results/test-predictions.csv) · [Exact results](results/evaluation.json)

## Did the alerts catch separate threshold crossings?

In a secondary review, 25 observed crossings followed seven consecutive days
below 90% in the same jurisdiction. The three early model alerts all preceded
one crossing. The first came five days before it. That leaves 24 crossings
without an early signal, so I would decline to use the model as a warning system.

Run `python event_review.py` on the existing test file. The rule requires
seven observed preceding calendar days in the test window. It excludes
crossings close to the beginning of the sample or gaps. Events are descriptive
and need not be independent. The original frozen daily evaluation remains primary.

## Could a recent trend give earlier warning?

The original current-occupancy rule cannot give advance warning while the
jurisdiction is below 90%. I compared XGBoost with a seven-day straight-line
trend that can issue an alert before the threshold is reached. **I would
withhold both rules.** The trend missed every qualifying crossing. XGBoost
missed 24 of 25.

| Below-90% alerts | XGBoost | Seven-day trend |
| --- | ---: | ---: |
| Calibration alerts, Jan 1–Jun 10, 2023 | 7 | 7 |
| Later alerts, Jul 1, 2023–Apr 20, 2024 | 3 | 25 |
| Later crossings warned | 1 of 25 (4%) | 0 of 25 (0%) |
| First lead time among warned crossings | 5 days (one event) | No detections |
| Later false alerts | 0 | 25 |
| False alerts per 30-day jurisdiction-month | 0 | 0.047 |

I matched the early alert counts on the calibration data and held both
cutoffs fixed. The later alert counts diverged. The trend generated 18
alerts in American Samoa and seven in the U.S. Virgin Islands. The pooled
false-alert rate hides that concentration. The three XGBoost alerts all
preceded the same Rhode Island crossing.

### How to reproduce the comparison

Run `python trend_review.py` and compare the output with
[the saved results](results/trend-review.json). Run
`python -m unittest -v test_trend_review` to check it. Both commands use
only the Python standard library. The script checks the input hashes,
recalculates labels and verifies the saved predictions against the
original aggregate metrics. It does not refit XGBoost.

1. Restrict alerts from either rule to eligible dates with current occupancy
   below 90%. For each such date, fit a line through the last seven daily
   occupancies in that jurisdiction, including the forecast day. Use its
   value seven days ahead as a ranking score. The line can extrapolate above
   one. Its value is neither a probability nor a physical capacity estimate.
2. Keep the original XGBoost cutoff. On the 8,635 below-threshold calibration
   days, pick the trend cutoff that most closely matches the seven early
   XGBoost alerts. Include all ties and prefer fewer alerts when two counts
   are equally close. The selected trend cutoff was 1.224489795918. Neither
   method warned of any of the 11 qualifying calibration crossings.
3. Freeze both cutoffs. Compare alerts on the same 15,811 below-threshold
   dates in the later evaluation. For each crossing defined above, use the
   earliest alert in its seven preceding days for lead time. Count at most
   one detection per crossing.
4. A false alert means no reading reached 90% in the next seven dates.
   Repeated warnings count separately toward workload. An alert followed by
   high occupancy without seven prior days below 90% can be correct on the daily
   target but contributes no event detection. The exposure denominator is
   all 15,930 monitored state-days divided by 30, or 531 jurisdiction-months,
   including days on which alerts were suppressed.

This is an **exploratory retrospective comparison**. I had already reviewed
the later XGBoost results before specifying the trend. There are only 25
events, some near one another. Both early alerts and reporting revisions can
cluster by jurisdiction. A new period would be needed for an independent
test. [Method and code](trend_review.py) · [Original protocol](PROTOCOL.md)

## Why the analysis changed

The original notebook calculated the maximum future occupancy across adjacent rows from different states. It also misaligned historical predictors after resetting row indices. It passed the old test data to preprocessing and the early-stopping setup, then assessed the precision target on those dates. Rebuilding calendar windows within each state changed **889 of 18,630 comparable archived labels**. For a Louisiana forecast on July 7, 2022, the original assigned maximum was 91.6%. Louisiana’s own maximum on July 8–14 was 74.8%. [Original notebook](https://github.com/danielshort3/Covid-Analysis/blob/eb8fb705e0ec570ba7f5634fdc843418ccd5e473/covid_analysis.ipynb)

The portfolio’s historical map uses the [archived scores](icu_breach_probabilities.csv). The [historical feature figure](SHAP_features.png) also predates this re-evaluation.

## How the test works

| Purpose | Forecast dates | Eligible state-days | Positive |
| --- | --- | ---: | ---: |
| Fit model and preprocessing | July 11, 2020–June 23, 2022 | 37,815 | 1,792 |
| Early stopping | July 1–December 24, 2022 | 9,558 | 183 |
| Choose alert cutoff | January 1–June 10, 2023 | 8,694 | 176 |
| Final evaluation | July 1, 2023–April 20, 2024 | 15,930 | 308 |

The four input series describe adult ICU utilization, inpatient bed utilization, the share of inpatients with COVID-19 and adult ICU utilization by patients with COVID-19. Predictors include reported counts and trailing measures available in those historical rows. Each example requires observed current adult ICU utilization and seven complete following dates. Calendar gaps between the development periods keep training and validation outcomes on their own sides of the split. [Feature and outcome code](icu_evaluation.py)

Early stopping selected 147 trees. On calibration, the cutoff that caught the most positive state-days at a minimum of 75% precision was 0.855694. It issued 37 alerts, with 31 correct (83.8% precision). The later test used that cutoff and the fitted model. Scores from this class-weighted model express relative risk. The archive includes revised reports and cannot reconstruct exactly what every jurisdiction had submitted on each forecast date. [Frozen protocol](PROTOCOL.md) · [Calibration predictions](results/calibration-predictions.csv)

## Reproduce the results

The repository includes both input snapshots. The development file ends June 17, 2023. The later extract adds 14 warm-up dates before July 1 and ends April 27, 2024, seven days after the last forecast. File hashes and the exact request are in the [source manifest](data/sources.json). [HHS RAW state-level hospital series](https://catalog.data.gov/dataset/covid-19-reported-patient-impact-and-hospital-capacity-by-state-timeseries-raw)

Run these commands from the repository root using [uv](https://docs.astral.sh/uv/).

```sh
uv sync --frozen
uv run --frozen python -m unittest -v
uv run --frozen python run_notebook.py
uv run --frozen python verify_evaluation.py
```

The verifier independently joins the raw occupancy records by state and date, then recomputes the calibration cutoff, alert counts and ranking metrics from the saved predictions using the Python standard library.
