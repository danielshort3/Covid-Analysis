"""Checks for the exploratory early-warning comparison."""
from datetime import date
import json
from pathlib import Path
import unittest

from event_review import audit
from trend_review import DAY, budget_cutoff, crossings, evaluate, review, trend_score


class TrendReviewTests(unittest.TestCase):
    def test_only_trailing_dates_in_same_jurisdiction_affect_score(self):
        today = date(2023, 7, 14)
        readings = {("AK", today - i * DAY): 0.84 - i * 0.01 for i in range(7)}
        self.assertAlmostEqual(trend_score(readings, "AK", today), 0.91)
        readings["AK", today + DAY] = 0.0
        readings["AK", today - 7 * DAY] = 1.0
        readings["HI", today] = 0.0
        self.assertAlmostEqual(trend_score(readings, "AK", today), 0.91)
        del readings["AK", today - 2 * DAY]
        with self.assertRaises(ValueError):
            trend_score(readings, "AK", today)

    def test_budget_keeps_score_ties_together(self):
        scores = [0.1, 0.5, 0.5, 0.7]
        self.assertEqual(budget_cutoff(scores, 2), 0.7)
        self.assertEqual(budget_cutoff(scores, 3), 0.5)
        self.assertIsNone(budget_cutoff(scores, 0))
        self.assertIsNone(budget_cutoff([], 0))

    def test_repeated_alerts_count_once_for_advance_warning(self):
        anchor = date(2023, 9, 1)
        days = [("ME", anchor + i * DAY) for i in range(12)]
        truth = {k: (0.80, 0.90) for k in days}
        truth[days[7]] = (0.90, 0.91)
        truth[days[10]] = (0.91, 0.82)  # Within seven days of the prior crossing.
        truth[days[11]] = (0.81, 0.85)
        # Include an alert before a repeat high reading, plus a false alert.
        alerts = {days[0], days[6], days[9], days[11]}
        events = crossings(truth)
        self.assertEqual(list(events), [days[7]])
        report = evaluate(truth, events, alerts)
        self.assertEqual(report["first_leads_in_days"], [7])
        self.assertEqual(report["event_recall"], 1)
        self.assertEqual(report["alerts_before_qualifying_crossings"], 2)
        self.assertEqual(report["other_alerts_followed_by_high_occupancy"], 1)
        self.assertEqual(report["false_alerts"], 1)
        self.assertEqual(report["false_alerts_per_30_day_jurisdiction_month"], 2.5)
        del truth[days[0]]
        self.assertFalse(crossings(truth))
        self.assertIsNone(evaluate(truth, {}, set())["median_first_lead_days"])

    def test_snapshot_reproduces_results_and_prior_event_counts(self):
        actual = review()
        saved = json.loads(Path("results/trend-review.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, saved)
        calibration = actual["calibration"]
        self.assertEqual(calibration["xgboost"]["alerts"], calibration["trend"]["alerts"])
        original = audit()
        later = actual["test"]
        self.assertEqual(later["qualifying_crossings"], original["events"])
        self.assertEqual(later["xgboost"]["crossings_warned"], original["warned"])
        self.assertEqual(later["xgboost"]["median_first_lead_days"], original["median_lead_days"])
        self.assertEqual(later["trend"]["false_alerts"], 25)
        self.assertEqual(later["trend"]["event_recall"], 0)
        self.assertIsNone(later["trend"]["median_first_lead_days"])


if __name__ == "__main__":
    unittest.main()
