"""Recompute eligibility, labels, cutoffs and metrics directly from the saved CSVs."""

import csv
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from itertools import groupby
import json
from math import isclose
from pathlib import Path


DAY = timedelta(days=1)
OCCUPANCY = "adult_icu_bed_utilization"


def iso_day(text):
    return date.fromisoformat(text[:10].replace("/", "-"))


def observed_occupancy(source):
    path = Path(source["path"])
    assert sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == source["sha256"]
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["state"], iso_day(row["date"])
            assert key not in values
            value = float(row[OCCUPANCY]) if row[OCCUPANCY] else None
            values[key] = value if value is not None and value >= 0 else None
    return values


def complete_weeks(observed, window):
    start, end = map(iso_day, window)
    selected = {}
    for (state, today), current in observed.items():
        if start <= today <= end and current is not None:
            future = [observed.get((state, today + offset * DAY)) for offset in range(1, 8)]
            if None not in future:
                selected[state, today] = (current, max(future))
    return selected


def ranked_groups(rows, column):
    ordered = sorted(rows, key=lambda row: float(row[column]), reverse=True)
    for threshold, tied in groupby(ordered, key=lambda row: float(row[column])):
        counts = Counter(int(row["breach_next7"]) for row in tied)
        yield threshold, counts[1], counts[0]


def ranking_and_cutoff(rows, column, calibrate=False):
    positives = sum(int(row["breach_next7"]) for row in rows)
    negatives = len(rows) - positives
    seen_pos = seen_neg = 0
    average_precision = concordant = 0.0
    options = []
    for threshold, pos, neg in ranked_groups(rows, column):
        seen_pos += pos
        seen_neg += neg
        precision = seen_pos / (seen_pos + seen_neg)
        if positives:
            average_precision += (pos / positives) * precision
            if calibrate and precision >= 0.75:
                options.append((seen_pos / positives, precision, threshold))
        concordant += pos * (negatives - seen_neg) + 0.5 * pos * neg
    return (average_precision if positives else None,
            concordant / (positives * negatives) if positives and negatives else None,
            max(options)[2] if options else None)


def check_value(value, published):
    if value is None:
        assert published is None
    else:
        assert isclose(value, published, rel_tol=0, abs_tol=1e-12), (value, published)


def check_summary(basic, truth):
    assert len(truth) == basic["rows"]
    assert len({key[0] for key in truth}) == basic["jurisdictions"]
    dates = [key[1] for key in truth]
    assert [min(dates).isoformat(), max(dates).isoformat()] == [basic["first_date"], basic["last_date"]]
    assert sum(peak >= 0.90 for _, peak in truth.values()) == basic["positives"]
    check_value(basic["positives"] / len(truth), basic["prevalence"])


def check_scores(name, summary, truth):
    with Path(f"results/{name}-predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["state"], iso_day(row["date"])) for row in rows]
    assert len(keys) == len(set(keys)) and set(keys) == truth.keys()
    cutoff = summary["xgboost_cutoff"]
    for key, row in zip(keys, rows, strict=True):
        current, peak = truth[key]
        check_value(current, float(row[OCCUPANCY]))
        check_value(peak, float(row["peak_next7"]))
        assert int(row["breach_next7"]) == int(peak >= 0.90)
        assert int(row["persistence_alert"]) == int(current >= 0.90)
        expected_alert = "" if cutoff is None else str(int(float(row["xgboost_score"]) >= cutoff))
        assert row["xgboost_alert"] == expected_alert
    for method, score, alert in [("xgboost", "xgboost_score", "xgboost_alert"),
                                 ("persistence", OCCUPANCY, "persistence_alert")]:
        public = summary[name][method]
        ap, auc, candidate = ranking_and_cutoff(rows, score, calibrate=(method == "xgboost" and name == "calibration"))
        check_value(ap, public["average_precision"])
        check_value(auc, public["roc_auc"])
        if method == "xgboost":
            if name == "calibration":
                check_value(candidate, cutoff)
            if cutoff is None:
                assert public["operating_point"] is None
                continue
        counts = Counter((int(row["breach_next7"]), int(row[alert])) for row in rows)
        tp, fp, fn, tn = (counts[key] for key in [(1, 1), (0, 1), (1, 0), (0, 0)])
        op = public["operating_point"]
        assert (tp, fp, fn, tn, tp + fp) == tuple(op[k] for k in (
            "true_positives", "false_positives", "false_negatives", "true_negatives", "alerts"))
        check_value(tp / (tp + fp) if tp + fp else None, op["precision"])
        check_value(tp / (tp + fn) if tp + fn else None, op["recall"])
    return rows


def main():
    summary = json.loads(Path("results/evaluation.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("data/sources.json").read_text(encoding="utf-8"))
    for source, splits in [("development", ("training", "early_stopping", "calibration")),
                           ("holdout", ("test",))]:
        occupancy = observed_occupancy(manifest[source])
        if source == "development":
            highest = max(occupancy["LA", date(2022, 7, day)] for day in range(8, 15))
            check_value(highest, summary["legacy_label_audit"]["louisiana_2022_07_07"]["same_state_peak"])
        for name in splits:
            truth = complete_weeks(occupancy, summary["date_windows"][name])
            check_summary(summary[name], truth)
            if name in ("calibration", "test"):
                rows = check_scores(name, summary, truth)
                if name == "test":
                    early = [r for r in rows if r["breach_next7"] == "1" and float(r[OCCUPANCY]) < 0.90]
                    assert len(early) == summary["below_threshold_test"]["positive_state_days"]
                    correct = sum(r["xgboost_alert"] == "1" for r in early) if summary["xgboost_cutoff"] is not None else None
                    assert correct == summary["below_threshold_test"]["correct_xgboost_alerts"]
            print(f"{name}: all {len(truth):,} eligible state-days verified against source")
    print("Verified both CSVs, the calibration cutoff, alert counts, precision, recall, average precision and ROC AUC.")


if __name__ == "__main__":
    main()
