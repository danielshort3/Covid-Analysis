"""Data preparation and evaluation for the seven-day state ICU occupancy notebook."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


OCCUPANCY = "adult_icu_bed_utilization"
RATIOS = [
    OCCUPANCY, "inpatient_beds_utilization", "percent_of_inpatients_with_covid",
    "adult_icu_bed_covid_utilization",
]
REPORTED = [
    ratio + suffix
    for ratio in RATIOS
    for suffix in ("", "_numerator", "_denominator", "_coverage")
]
DERIVED = [
    f"{ratio}_{suffix}"
    for ratio in RATIOS
    for suffix in ("d1", "ma7", "ma14", "trend", "lag1", "lag3", "lag7", "lag14")
]
NUMERIC = REPORTED + DERIVED
PERIODS = {
    "training": ("2020-01-01", "2022-06-23"),
    "early_stopping": ("2022-07-01", "2022-12-24"),
    "calibration": ("2023-01-01", "2023-06-10"),
    "test": ("2023-07-01", "2024-04-20"),
}


def load_source(name):
    source = json.loads(Path("data/sources.json").read_text(encoding="utf-8"))[name]
    path = Path(source["path"])
    digest = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"Unexpected source checksum for {path.name}")
    raw = pd.read_csv(path, usecols=["state", "date", *REPORTED])
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")
    if raw[["state", "date"]].isna().any().any() or raw.duplicated(["state", "date"]).any():
        raise ValueError("Every source row must have a unique state and calendar date")
    if not raw["date"].eq(raw["date"].dt.normalize()).all():
        raise ValueError("Expected daily observations at midnight")
    raw[REPORTED] = raw[REPORTED].mask(raw[REPORTED] < 0)
    return raw


def state_days(raw):
    """Build calendar-based history and complete future outcomes before filtering rows."""
    frames = []
    for state, source_rows in raw.groupby("state", sort=True):
        frame = source_rows.set_index("date")[REPORTED].sort_index().asfreq("D").copy()
        for ratio in RATIOS:
            values = frame[ratio]
            frame[f"{ratio}_d1"] = values.diff()
            frame[f"{ratio}_ma7"] = values.rolling(7, min_periods=1).mean()
            frame[f"{ratio}_ma14"] = values.rolling(14, min_periods=1).mean()
            frame[f"{ratio}_trend"] = frame[f"{ratio}_ma7"] - frame[f"{ratio}_ma14"]
            for lag in (1, 3, 7, 14):
                frame[f"{ratio}_lag{lag}"] = values.shift(lag)

        future = pd.concat([frame[OCCUPANCY].shift(-day) for day in range(1, 8)], axis=1)
        frame["peak_next7"] = future.max(axis=1, skipna=False)
        eligible = frame.dropna(subset=[OCCUPANCY, "peak_next7"]).copy()
        eligible["breach_next7"] = eligible["peak_next7"].ge(0.90).astype(int)
        eligible.insert(0, "state", state)
        frames.append(eligible.reset_index())
    return pd.concat(frames, ignore_index=True)


def period(frame, name):
    start, end = PERIODS[name]
    return frame.loc[frame["date"].between(start, end)].reset_index(drop=True)


def fit_model(training, validation):
    encoder = ColumnTransformer(
        [("reported_and_lagged", "passthrough", NUMERIC),
         ("state", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["state"])]
    )
    train_x = encoder.fit_transform(training)
    val_x = encoder.transform(validation)
    positives = int(training["breach_next7"].sum())
    weight = (len(training) - positives) / positives
    model = XGBClassifier(
        n_estimators=1200, max_depth=6, learning_rate=0.02, subsample=0.8,
        colsample_bytree=0.8, objective="binary:logistic", eval_metric="auc",
        early_stopping_rounds=50, scale_pos_weight=weight, tree_method="hist",
        device="cpu", random_state=42, n_jobs=1,
    )
    model.fit(train_x, training["breach_next7"],
              eval_set=[(val_x, validation["breach_next7"])], verbose=False)
    return encoder, model


def choose_cutoff(labels, scores):
    """The last precision-recall point issues no alerts and has no cutoff."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    options = [
        (rec, prec, cutoff)
        for rec, prec, cutoff in zip(recall[:-1], precision[:-1], thresholds, strict=True)
        if prec >= 0.75
    ]
    return float(max(options)[2]) if options else None


def score_rows(rows, encoder, model):
    result = rows[["state", "date", OCCUPANCY, "peak_next7", "breach_next7"]].copy()
    # Keep enough digits to reapply the exact cutoff to the downloadable CSV.
    result["xgboost_score"] = model.predict_proba(encoder.transform(rows))[:, 1].astype("float64")
    result["persistence_alert"] = result[OCCUPANCY].ge(0.90).astype(int)
    return result


def apply_cutoff(scored, cutoff):
    result = scored.copy()
    if cutoff is None:
        result["xgboost_alert"] = pd.array([pd.NA] * len(result), dtype="Int64")
    else:
        result["xgboost_alert"] = result["xgboost_score"].ge(cutoff).astype(int)
    return result


def population(rows):
    return {
        "first_date": rows["date"].min().date().isoformat(),
        "last_date": rows["date"].max().date().isoformat(),
        "jurisdictions": int(rows["state"].nunique()), "rows": len(rows),
        "positives": int(rows["breach_next7"].sum()),
        "prevalence": float(rows["breach_next7"].mean()),
    }


def metrics(scored, score_column, alert_column):
    labels = scored["breach_next7"]
    scores = scored[score_column]
    both_classes = labels.nunique() == 2
    ranking = {
        "average_precision": float(average_precision_score(labels, scores)) if labels.any() else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
    }
    if scored[alert_column].isna().all():
        return {**ranking, "operating_point": None}
    predicted = scored[alert_column].eq(1)
    positive = labels.eq(1)
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())
    return {
        **ranking,
        "operating_point": {
            "alerts": tp + fp, "true_positives": tp, "false_positives": fp,
            "false_negatives": fn, "true_negatives": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        },
    }


def compare(scored):
    return {
        **population(scored),
        "xgboost": metrics(scored, "xgboost_score", "xgboost_alert"),
        "persistence": metrics(scored, OCCUPANCY, "persistence_alert"),
    }


def write_results(summary, calibration, test):
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    for name, scored in (("calibration", calibration), ("test", test)):
        scored.to_csv(folder / f"{name}-predictions.csv", index=False, lineterminator="\n")
    (folder / "evaluation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
