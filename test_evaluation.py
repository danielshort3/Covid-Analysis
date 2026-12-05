import unittest

import numpy as np
import pandas as pd

from icu_evaluation import OCCUPANCY, REPORTED, apply_cutoff, choose_cutoff, metrics, state_days


class StateCalendarTests(unittest.TestCase):
    def test_shuffled_states_and_missing_day_keep_calendar_alignment(self):
        rows = []
        for state, base in [("AA", 0.4), ("BB", 0.72)]:
            for day, date in enumerate(pd.date_range("2023-01-01", periods=32)):
                if state == "AA" and day == 9:
                    continue
                ratio = 0.90 if (state, day) == ("BB", 18) else base + day / 1000
                rows.append({"state": state, "date": date, **dict.fromkeys(REPORTED, ratio)})
        raw = pd.DataFrame(rows).sample(frac=1, random_state=4)
        panel = state_days(raw).set_index(["state", "date"])
        get = lambda state, day: panel.loc[(state, pd.Timestamp(day))]
        self.assertNotIn(("AA", pd.Timestamp("2023-01-08")), panel.index)
        self.assertNotIn(("AA", pd.Timestamp("2023-01-10")), panel.index)
        self.assertNotIn(("BB", pd.Timestamp("2023-01-26")), panel.index)
        self.assertTrue(np.isnan(get("AA", "2023-01-11")[f"{OCCUPANCY}_lag1"]))
        self.assertAlmostEqual(get("AA", "2023-01-11")[f"{OCCUPANCY}_lag3"], 0.407)
        self.assertAlmostEqual(get("BB", "2023-01-12")["peak_next7"], 0.90)
        self.assertEqual(get("BB", "2023-01-12")["breach_next7"], 1)
        self.assertEqual(get("AA", "2023-01-12")["breach_next7"], 0)
        self.assertEqual(get("BB", "2023-01-19")["breach_next7"], 0)

    def test_later_changes_cannot_modify_earlier_features(self):
        raw = pd.DataFrame({
            "state": "AA", "date": pd.date_range("2023-01-01", periods=32),
            **dict.fromkeys(REPORTED, np.arange(32) / 100),
        })
        modified = raw.copy()
        modified.loc[modified["date"] > "2023-01-18", REPORTED] = 0.99
        original = state_days(raw).set_index("date").loc["2023-01-18"]
        changed = state_days(modified).set_index("date").loc["2023-01-18"]
        pd.testing.assert_series_equal(
            original.drop(["peak_next7", "breach_next7"]), changed.drop(["peak_next7", "breach_next7"])
        )
        self.assertNotEqual(original["breach_next7"], changed["breach_next7"])


class AlertTests(unittest.TestCase):
    def test_no_qualifying_real_cutoff_or_no_issued_alert(self):
        self.assertIsNone(choose_cutoff([0, 1, 0], [0.9, 0.8, 0.7]))
        sample = pd.DataFrame({"breach_next7": [0, 1, 0], "xgboost_score": [0.9, 0.8, 0.7]})
        no_rule = metrics(apply_cutoff(sample, None), "xgboost_score", "xgboost_alert")
        self.assertIsNone(no_rule["operating_point"])
        no_alert = metrics(apply_cutoff(sample, 0.99), "xgboost_score", "xgboost_alert")["operating_point"]
        self.assertIsNone(no_alert["precision"])
        self.assertEqual((no_alert["alerts"], no_alert["false_negatives"], no_alert["recall"]), (0, 1, 0.0))

    def test_ties_and_equal_cutoff_follow_frozen_rule(self):
        cutoff = choose_cutoff([1, 1, 0, 1, 0], [0.95, 0.9, 0.8, 0.7, 0.65])
        self.assertEqual(cutoff, 0.7)
        self.assertEqual(
            apply_cutoff(pd.DataFrame({"xgboost_score": [0.7, 0.7, 0.69]}), cutoff)["xgboost_alert"].tolist(),
            [1, 1, 0],
        )
        self.assertEqual(choose_cutoff([1, 1, 1, 0], [0.95, 0.9, 0.8, 0.7]), 0.8)


if __name__ == "__main__":
    unittest.main()
