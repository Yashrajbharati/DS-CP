"""
JUSTICE-RX: Shared Prediction Module
=====================================
Reusable forecast function for both manual and uploaded cases.
Loads models once, builds feature vectors matching training schema,
and returns structured results with honest labeling.
"""

import json
import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass, asdict
from datetime import date, datetime
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_COLS = [
    'state_code', 'dist_code', 'court_no', 'type_name',
    'filing_year', 'filing_month', 'filing_quarter', 'filing_day_of_week',
    'month_sin', 'month_cos', 'dow_sin', 'dow_cos', 'is_peak_season',
    'court_monthly_filings', 'court_pending_load', 'court_clearance_ratio',
    'court_total_cases', 'court_median_duration', 'court_mean_duration',
    'cat_median_duration', 'cat_mean_duration', 'cat_std_duration'
]

MODEL_VERSION = "lgbm-v1-2010-2018-supported-types"

# ── Leakage documentation ──────────────────────────────────
LEAKAGE_NOTE = (
    "Historical prototype estimate based on 2010–2018 patterns. "
    "Court and category duration aggregates (court_mean_duration, "
    "cat_mean_duration, etc.) are precomputed from the full historical "
    "dataset and may include outcomes that were unavailable at the actual "
    "filing date. These features may overstate model accuracy. "
    "Treat forecasts as indicative, not predictive of actual disposal time."
)


@dataclass
class ForecastResult:
    """Structured forecast output for a single case."""
    available: bool = False
    delay_probability: float | None = None
    delay_class: str | None = None       # "DELAYED" or "ON TIME"
    median_months: float | None = None
    lower_months: float | None = None     # 5th percentile
    upper_months: float | None = None     # 95th percentile
    q25_months: float | None = None
    q75_months: float | None = None
    model_version: str = MODEL_VERSION
    generated_at: str | None = None
    leakage_note: str = LEAKAGE_NOTE
    unavailable_reason: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "ForecastResult":
        return cls(**json.loads(s))


def _load_model(path):
    return joblib.load(path) if path.exists() else None


def _load_court_stats() -> pd.DataFrame:
    p = PROCESSED_DIR / "court_stats.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _load_court_type_stats() -> pd.DataFrame:
    p = PROCESSED_DIR / "court_type_stats.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def build_feature_vector(
    state_code: int,
    dist_code: int,
    court_no: int,
    type_code: float,
    filing_date: date,
) -> pd.DataFrame | None:
    """
    Build a single-row feature DataFrame matching FEATURE_COLS.
    Returns None if court stats are unavailable.
    """
    cs = _load_court_stats()
    if cs.empty:
        return None

    # Look up court-level stats
    mask = (
        (cs["state_code"] == state_code) &
        (cs["dist_code"] == dist_code) &
        (cs["court_no"] == int(court_no))
    )
    court_row = cs[mask]
    if court_row.empty:
        return None

    court_row = court_row.iloc[0]

    # Look up case-type stats for this court
    cts = _load_court_type_stats()
    if cts.empty:
        return None
    type_row = cts[
        (cts["state_code"] == state_code) &
        (cts["dist_code"] == dist_code) &
        (cts["court_no"] == int(court_no)) &
        (cts["type_name"] == type_code)
    ]
    if type_row.empty or type_row.iloc[0]["resolved_count"] < 1:
        return None
    cat_med = type_row["median_duration_months"].iloc[0]
    cat_mean = type_row["avg_duration_months"].iloc[0]
    if not np.isfinite([cat_med, cat_mean]).all():
        return None
    # Approximate dispersion when the published aggregates omit it.
    cat_std = cat_mean * 0.8

    # Temporal features
    fy = filing_date.year
    fm = filing_date.month
    fq = (fm - 1) // 3 + 1
    fdow = filing_date.weekday()
    month_sin = np.sin(2 * np.pi * fm / 12)
    month_cos = np.cos(2 * np.pi * fm / 12)
    dow_sin = np.sin(2 * np.pi * fdow / 7)
    dow_cos = np.cos(2 * np.pi * fdow / 7)
    is_peak = 1 if fm in [1, 3, 7, 10] else 0

    row = {
        'state_code': state_code,
        'dist_code': dist_code,
        'court_no': int(court_no),
        'type_name': type_code,
        'filing_year': fy,
        'filing_month': fm,
        'filing_quarter': fq,
        'filing_day_of_week': fdow,
        'month_sin': month_sin,
        'month_cos': month_cos,
        'dow_sin': dow_sin,
        'dow_cos': dow_cos,
        'is_peak_season': is_peak,
        'court_monthly_filings': court_row.get('avg_monthly_filings', 50),
        'court_pending_load': court_row.get('pending_load', 0.5),
        'court_clearance_ratio': court_row.get('clearance_ratio', 0.8),
        'court_total_cases': court_row.get('total_cases', 1000),
        'court_median_duration': court_row.get('court_median_duration', 12),
        'court_mean_duration': court_row.get('court_mean_duration', 15),
        'cat_median_duration': cat_med,
        'cat_mean_duration': cat_mean,
        'cat_std_duration': cat_std,
    }

    return pd.DataFrame([row], columns=FEATURE_COLS).astype(np.float32)


def predict_case(
    state_code: int,
    dist_code: int,
    court_no: int,
    type_code: str,
    filing_date: date,
) -> ForecastResult:
    """
    Run the full prediction pipeline for a single case.
    Returns a ForecastResult with honest labeling.
    """
    result = ForecastResult(generated_at=datetime.now().isoformat())

    # Load classifier
    clf = _load_model(MODELS_DIR / "lightgbm_delay_classifier.pkl")
    if clf is None:
        result.unavailable_reason = "Delay classifier model not found."
        return result

    # Convert type_code to float for feature vector
    try:
        tc = float(type_code)
    except (ValueError, TypeError):
        result.unavailable_reason = f"Case type '{type_code}' cannot be mapped to model features."
        return result

    # Build features
    features = build_feature_vector(state_code, dist_code, court_no, tc, filing_date)
    if features is None:
        result.unavailable_reason = (
            "Insufficient historical data for this court and case type. "
            "Forecast requires precomputed court data from the 2010–2018 dataset."
        )
        return result

    # Classification
    try:
        risk_prob = float(clf.predict_proba(features)[0][1])
        risk_class = int(clf.predict(features)[0])
    except Exception as e:
        result.unavailable_reason = f"Model prediction failed: {e}"
        return result

    result.available = True
    result.delay_probability = risk_prob
    result.delay_class = "DELAYED" if risk_class == 1 else "ON TIME"

    # Quantile regression for duration range
    q_preds = {}
    for alpha in [0.05, 0.25, 0.50, 0.75, 0.95]:
        qm = _load_model(MODELS_DIR / f"quantile_q{alpha:.2f}.pkl")
        if qm is not None:
            try:
                q_preds[alpha] = float(qm.predict(features)[0])
            except Exception:
                pass

    if len(q_preds) == 5 and np.isfinite(list(q_preds.values())).all():
        lower, q25, median, q75, upper = sorted(
            round(max(0, value), 1) for value in q_preds.values()
        )
        result.median_months = median
        result.lower_months = lower
        result.upper_months = upper
        result.q25_months = q25
        result.q75_months = q75

    return result

def explain_delay(state, district, court, type_code, filed, expected_probability):
    """Native LightGBM TreeSHAP values, checked against the filing's saved score."""
    clf = _load_model(MODELS_DIR / "lightgbm_delay_classifier.pkl")
    x = build_feature_vector(state, district, court, float(type_code), filed)
    if clf is None or x is None:
        return []
    contribution = clf.booster_.predict(x, pred_contrib=True)[0]
    margin = contribution.sum()
    if not np.isclose(1 / (1 + np.exp(-margin)), expected_probability, atol=1e-7, rtol=0):
        return []
    labels = {"cat_median_duration": "Historical duration feature for this case type",
              "cat_mean_duration": "Average historical duration for this case type",
              "cat_std_duration": "Estimated variation in case-type duration",
              "court_pending_load": "Court pending caseload", "court_clearance_ratio": "Court clearance ratio",
              "court_monthly_filings": "Court filing volume", "type_name": "Case-type code",
              "court_no": "Court identifier", "dist_code": "District identifier"}
    ranked = np.argsort(-np.abs(contribution[:-1]))[:3]
    return [{"Factor": labels.get(FEATURE_COLS[i], FEATURE_COLS[i].replace("_", " ").capitalize()),
             "Influence": "Raised risk" if contribution[i] > 0 else "Lowered risk",
             "Log-odds contribution": round(float(contribution[i]), 3)} for i in ranked if contribution[i]]
