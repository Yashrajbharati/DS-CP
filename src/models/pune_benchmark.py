"""Chronological duration benchmark for the two Pune prototype courts."""
import json
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]
CUTOFF = pd.Timestamp("2017-01-01")
KEY = ["court_no", "type_name"]


def evaluate():
    columns = KEY + ["ddl_case_id", "date_of_filing", "date_of_decision", "duration_months"]
    filters = [("state_code", "=", 1), ("dist_code", "=", 25), ("court_no", "in", [1, 2]),
               ("is_resolved", "=", True)]
    cases = pd.concat([pd.read_parquet(p, columns=columns, filters=filters) for p in
                       sorted((ROOT / "data/processed").glob("cases_*.parquet"))], ignore_index=True)
    cases = cases.dropna().drop_duplicates("ddl_case_id")
    for col in ["date_of_filing", "date_of_decision"]:
        cases[col] = pd.to_datetime(cases[col])
    cases = cases[cases.date_of_decision >= cases.date_of_filing]
    rows = []
    for month, filings in cases.groupby(cases.date_of_filing.dt.to_period("M")):
        # Freeze history at the start of each filing month for both estimators.
        history = cases[cases.date_of_decision < month.start_time]
        stats = history.groupby(KEY).duration_months.agg(["median", "mean", "count"])
        batch = filings.join(stats, on=KEY, how="inner")
        if len(batch):
            batch["court_median"] = batch.court_no.map(history.groupby("court_no").duration_months.median())
            rows.append(batch)
    data = pd.concat(rows)
    data["month"] = data.date_of_filing.dt.month
    data["weekday"] = data.date_of_filing.dt.weekday
    data["year"] = data.date_of_filing.dt.year
    train = data[data.date_of_decision < CUTOFF]
    test = data[data.date_of_filing.between(CUTOFF, "2018-12-31")]
    features = KEY + ["median", "mean", "count", "court_median", "month", "weekday", "year"]
    model = LGBMRegressor(objective="quantile", alpha=.5, n_estimators=200, num_leaves=31,
                          random_state=42, n_jobs=4, verbosity=-1)
    model.fit(train[features], train.duration_months)
    pred = model.predict(test[features]).clip(min=0)
    report = dict(training_cases=len(train), test_cases=len(test),
                  eligible_resolved_test=int(cases.date_of_filing.between(CUTOFF, "2018-12-31").sum()),
                  baseline_mae_months=mean_absolute_error(test.duration_months, test["median"]),
                  lightgbm_mae_months=mean_absolute_error(test.duration_months, pred))
    (ROOT / "reports/pune_chronological_benchmark.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    evaluate()

