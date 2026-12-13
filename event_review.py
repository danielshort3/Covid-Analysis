"""Descriptive episode-level analysis of the frozen test predictions."""
import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median

SOURCE = Path(__file__).parent / "results/test-predictions.csv"


def audit(path=SOURCE):
    series = defaultdict(dict)
    with path.open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            when = date.fromisoformat(row["date"])
            series[row["state"]][when] = (float(row["adult_icu_bed_utilization"]),
                                          bool(int(row["xgboost_alert"])))
    events, alerts, hits, leads = 0, 0, 0, []
    for days in series.values():
        alerts += sum(count < .9 and flag for count, flag in days.values())
        for when, (count, _) in days.items():
            if count < .9:
                continue
            prior = [days.get(when - timedelta(days=n)) for n in range(1, 8)]
            if any(point is None or point[0] >= .9 for point in prior):
                continue
            events += 1
            advance = [lead for lead, point in enumerate(prior, start=1) if point[1]]
            if advance:
                leads.append(max(advance))
                hits += len(advance)
    return {"events": events, "warned": len(leads), "early_alerts": alerts,
            "matched_alerts": hits, "median_lead_days": median(leads) if leads else None}


if __name__ == "__main__":
    print(audit())
