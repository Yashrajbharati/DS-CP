"""
JUSTICE-RX: Quantile Regression & Conformal Prediction Module
==============================================================
Predicts a realistic RANGE for case duration instead of a single number.

Instead of "this case will take 20 months" (often wrong),
we say "18–25 months, with 90% confidence" (honest and actionable).

Phase 7 of the project roadmap.
DS Concepts: Quantile regression, conformal prediction, prediction intervals,
             uncertainty quantification
"""

import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def train_quantile_lightgbm(X_train, y_train, X_val, y_val,
                              quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
                              params=None):
    """
    Train LightGBM quantile regression models.
    
    Trains one model per quantile to produce prediction intervals.
    
    DS Concept: Quantile loss function
    For quantile α, the loss is:
      L(y, ŷ) = α * max(y - ŷ, 0) + (1-α) * max(ŷ - y, 0)
    This encourages the model to predict the α-th percentile of the
    conditional distribution.
    
    Args:
        quantiles: Tuple of quantile levels to train for.
                   (0.05, 0.95) → 90% prediction interval
                   (0.25, 0.75) → 50% prediction interval (IQR)
                   0.50 → median prediction
    
    Returns:
        dict mapping quantile → trained model
    """
    import lightgbm as lgb
    
    models = {}
    
    for alpha in quantiles:
        logger.info(f"Training quantile model: α = {alpha:.2f}")
        
        default_params = {
            'objective': 'quantile',
            'alpha': alpha,
            'metric': 'quantile',
            'learning_rate': 0.05,
            'num_leaves': 127,
            'max_depth': -1,
            'min_child_samples': 100,
            'n_estimators': 1500,
            'seed': 42,
            'verbose': -1,
        }
        
        if params:
            default_params.update(params)
            default_params['alpha'] = alpha  # Override to ensure correct quantile
        
        model = lgb.LGBMRegressor(**default_params)
        
        callbacks = [
            lgb.early_stopping(50),
            lgb.log_evaluation(200),
        ]
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
        
        models[alpha] = model
        logger.info(f"  α={alpha:.2f} trained, best iteration: {model.best_iteration_}")
    
    return models


def predict_intervals(models, X, confidence=0.90):
    """
    Predict duration intervals using trained quantile models.
    
    Args:
        models: dict of quantile → model from train_quantile_lightgbm
        X: Features to predict on
        confidence: Confidence level for the interval (default 90%)
    
    Returns:
        DataFrame with columns: lower, median, upper
    """
    # Find the appropriate quantiles for the confidence level
    alpha_low = (1 - confidence) / 2      # e.g., 0.05 for 90% CI
    alpha_high = 1 - alpha_low             # e.g., 0.95 for 90% CI
    alpha_median = 0.50
    
    results = pd.DataFrame(index=range(len(X)))
    
    for alpha, model in sorted(models.items()):
        results[f'q_{alpha:.2f}'] = model.predict(X)
    
    # Enforce monotonicity (lower ≤ median ≤ upper)
    if alpha_low in models and alpha_median in models and alpha_high in models:
        results['lower'] = models[alpha_low].predict(X)
        results['median'] = models[alpha_median].predict(X)
        results['upper'] = models[alpha_high].predict(X)
        
        # Clip negative durations
        results['lower'] = results['lower'].clip(lower=0)
        results['median'] = results['median'].clip(lower=results['lower'])
        results['upper'] = results['upper'].clip(lower=results['median'])
        
        results['interval_width'] = results['upper'] - results['lower']
        results['confidence'] = confidence
    
    return results


def conformal_prediction(model, X_cal, y_cal, X_test, alpha=0.10):
    """
    Split conformal prediction for distribution-free coverage guarantee.
    
    DS Concept: Conformal prediction provides a mathematically guaranteed
    coverage rate: P(y ∈ C(x)) ≥ 1 - α, regardless of the underlying
    distribution. No distributional assumptions needed.
    
    Steps:
    1. Compute residuals (non-conformity scores) on calibration set
    2. Find the (1-α)(1 + 1/n) quantile of residuals
    3. Add this margin to point predictions for the test set
    
    Args:
        model: A point-prediction model (e.g., median quantile model)
        X_cal: Calibration features (held-out from training)
        y_cal: True durations for calibration set
        X_test: Test features to predict intervals for
        alpha: Miscoverage rate (0.10 → 90% coverage guarantee)
    
    Returns:
        DataFrame with lower, point_prediction, upper
    """
    # Step 1: Non-conformity scores on calibration set
    y_cal_pred = model.predict(X_cal)
    residuals = np.abs(y_cal - y_cal_pred)
    
    # Step 2: Quantile of residuals
    n_cal = len(residuals)
    q_level = np.ceil((1 - alpha) * (n_cal + 1)) / n_cal
    q_level = min(q_level, 1.0)
    margin = np.quantile(residuals, q_level)
    
    # Step 3: Construct intervals for test set
    y_test_pred = model.predict(X_test)
    
    results = pd.DataFrame({
        'point_prediction': y_test_pred,
        'lower': (y_test_pred - margin).clip(lower=0),
        'upper': y_test_pred + margin,
        'conformal_margin': margin,
        'coverage_guarantee': 1 - alpha,
    })
    
    results['interval_width'] = results['upper'] - results['lower']
    
    logger.info(f"Conformal prediction: margin = {margin:.2f} months, "
                f"coverage guarantee ≥ {(1-alpha)*100:.0f}%")
    
    return results


def evaluate_intervals(y_true, lower, upper, confidence=0.90):
    """
    Evaluate prediction interval quality.
    
    Metrics:
    - Coverage: % of true values falling within [lower, upper]
      Should be ≥ confidence level (e.g., ≥ 90%)
    - Average width: narrower is better (for same coverage)
    - MPIW: Mean Prediction Interval Width
    
    DS Concept: Interval evaluation metrics
    """
    covered = ((y_true >= lower) & (y_true <= upper))
    coverage = covered.mean()
    avg_width = (upper - lower).mean()
    median_width = (upper - lower).median()
    
    metrics = {
        'coverage': coverage,
        'target_coverage': confidence,
        'coverage_ok': coverage >= confidence,
        'avg_width_months': avg_width,
        'median_width_months': median_width,
    }
    
    logger.info(f"\nInterval Evaluation:")
    logger.info(f"  Coverage: {coverage*100:.1f}% (target: ≥{confidence*100:.0f}%)")
    logger.info(f"  {'✓ PASS' if metrics['coverage_ok'] else '✗ FAIL'}")
    logger.info(f"  Avg interval width: {avg_width:.1f} months")
    logger.info(f"  Median interval width: {median_width:.1f} months")
    
    return metrics


def save_quantile_models(models, prefix="quantile"):
    """Save all quantile models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for alpha, model in models.items():
        path = MODELS_DIR / f"{prefix}_q{alpha:.2f}.pkl"
        joblib.dump(model, path)
    logger.info(f"Saved {len(models)} quantile models to {MODELS_DIR}")


def load_quantile_models(prefix="quantile"):
    """Load all quantile models."""
    models = {}
    for path in MODELS_DIR.glob(f"{prefix}_q*.pkl"):
        alpha = float(path.stem.split('_q')[1])
        models[alpha] = joblib.load(path)
    logger.info(f"Loaded {len(models)} quantile models")
    return models

