"""Retrospective comparison of fixed XGBoost alerts and a seven-day trend.

Run from the repository root. Only the standard library and archived files are needed.
"""
from collections import Counter
from itertools import accumulate
import json
from pathlib import Path
from statistics import median

from verify_evaluation import DAY, check_scores, complete_weeks, iso_day, observed_occupancy


def trend_score(observed, state, today):
    """Rank using a straight line through days t-6 ... t evaluated at t+7."""
    week = [observed.get((state, today - i * DAY)) for i in range(6, -1, -1)]
    if None in week:
        raise ValueError("Incomplete seven-day history")
    # Center the time axis at t-3. The seven squared offsets sum to 28.
    slope = sum(i * y for i, y in enumerate(week, -3)) / 28
    return round(sum(week) / 7 + 10 * slope, 12)


def budget_cutoff(scores, budget):
    """Choose the nearest attainable alert count. Prefer fewer alerts on a tie."""
    counts = Counter(scores)
    cutoffs = sorted(counts, reverse=True)
    totals = accumulate(counts[x] for x in cutoffs)
    choices = [(abs(n - budget), n, cutoff) for n, cutoff in zip(totals, cutoffs)]
    choices.append((abs(budget), 0, None))
    return min(choices)[2]


def read_period(source, summary, period):
    # Verify predictions against raw occupancy, including seven future labels.
    observed = observed_occupancy(source)
    truth = complete_weeks(observed, summary["date_windows"][period])
    rows = check_scores(period, summary, truth)
    scores = {}
    for row in rows:
        state, today = key = row["state"], iso_day(row["date"])
        if truth[key][0] < 0.9:
            scores[key] = {"xgboost": float(row["xgboost_score"]),
                           "trend": trend_score(observed, state, today)}
    return truth, scores


def crossings(truth):
    """Keep the original event_review.py requirement of seven in-window dates."""
    events = {}
    for (state, today), (current, _) in truth.items():
        if current < 0.90:
            continue
        previous = {(state, today - n * DAY): n for n in range(1, 8)}
        if all(k in truth and truth[k][0] < 0.90 for k in previous):
            events[state, today] = previous
    return events


def evaluate(truth, events, alerts):
    # Distinguish repeated alerts before the same event from distinct detections.
    leads = []
    matched = set()
    for previous in events.values():
        hits = alerts.intersection(previous)
        if hits:
            matched.update(hits)
            leads.append(max(previous[k] for k in hits))
    false = sum(truth[key][1] < 0.9 for key in alerts)
    return {
        "alerts": len(alerts),
        "alerts_by_jurisdiction": dict(sorted(Counter(state for state, _ in alerts).items())),
        "alerts_before_qualifying_crossings": len(matched),
        "other_alerts_followed_by_high_occupancy": len(alerts) - len(matched) - false,
        "false_alerts": false,
        "false_alerts_per_30_day_jurisdiction_month": round(30 * false / len(truth), 6),
        "crossings_warned": len(leads),
        "event_recall": round(len(leads) / len(events), 6) if events else None,
        "median_first_lead_days": median(leads) if leads else None,
        "first_leads_in_days": sorted(leads),
    }


def compare(truth, scores, cutoffs):
    events = crossings(truth)
    report = {
        "state_days": len(truth),
        "below_threshold_days": len(scores),
        "jurisdiction_months_30d": len(truth) / 30,
        "qualifying_crossings": len(events),
    }
    for method, cutoff in cutoffs.items():
        alerts = {k for k, row in scores.items() if cutoff is not None and row[method] >= cutoff}
        report[method] = evaluate(truth, events, alerts)
    return report


def review():
    manifest = json.loads(Path("data/sources.json").read_text(encoding="utf-8"))
    summary = json.loads(Path("results/evaluation.json").read_text(encoding="utf-8"))
    early, scores = read_period(manifest["development"], summary, "calibration")
    xgb_cutoff = summary["xgboost_cutoff"]
    budget = sum(s["xgboost"] >= xgb_cutoff for s in scores.values())
    cutoffs = {
        "xgboost": xgb_cutoff,
        "trend": budget_cutoff([s["trend"] for s in scores.values()], budget),
    }
    # Freeze both thresholds before opening the already-reviewed later snapshot.
    later, later_scores = read_period(manifest["holdout"], summary, "test")
    return {
        "cutoffs": cutoffs,
        "calibration": compare(early, scores, cutoffs),
        "test": compare(later, later_scores, cutoffs),
    }


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
