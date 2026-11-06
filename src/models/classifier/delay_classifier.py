"""
JUSTICE-RX: Delay-Risk Classification Module
==============================================
Binary classification: will this case cross the long-delay threshold?

Uses CatBoost / LightGBM gradient boosting with:
- Native categorical feature support (CatBoost)
- GPU acceleration
- Cost-sensitive learning for class imbalance
- Probability calibration for trustworthy risk scores

Phase 6 of the project roadmap.
DS Concepts: Binary classification, gradient boosting, class imbalance,
             hyperparameter tuning, calibration
"""

import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_recall_curve,
    average_precision_score, classification_report,
    confusion_matrix
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def get_feature_columns(df: pd.DataFrame, 
                         exclude_cols: list = None) -> tuple:
    """
    Identify feature columns, separating categorical from numerical.
    
    Excludes target variables, IDs, and date columns.
    """
    if exclude_cols is None:
        exclude_cols = [
            'ddl_case_id', 'date_of_filing', 'date_of_decision',
            'is_resolved', 'is_pending', 'is_delayed',
            'duration_days', 'duration_months',
            'delay_threshold_months',
            'time_since_filing_days', 'time_since_filing_months'
        ]
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    cat_cols = [c for c in feature_cols 
                if df[c].dtype == 'object' or df[c].dtype.name == 'category']
    num_cols = [c for c in feature_cols if c not in cat_cols]
    
    logger.info(f"Features: {len(feature_cols)} total "
                f"({len(num_cols)} numeric, {len(cat_cols)} categorical)")
    return feature_cols, num_cols, cat_cols


def train_catboost(X_train, y_train, X_val, y_val, 
                    cat_features=None,
                    params=None,
                    use_gpu=True):
    """
    Train CatBoost classifier for delay-risk prediction.
    
    CatBoost advantages:
    - Handles categorical features natively (no encoding needed)
    - GPU support for fast training on large datasets
    - Ordered boosting reduces prediction shift
    
    DS Concepts: Gradient boosting, categorical handling, GPU acceleration
    """
    from catboost import CatBoostClassifier, Pool
    
    default_params = {
        'iterations': 2000,
        'learning_rate': 0.05,
        'depth': 8,
        'l2_leaf_reg': 5,
        'eval_metric': 'AUC',
        'auto_class_weights': 'Balanced',  # Handle class imbalance
        'task_type': 'GPU' if use_gpu else 'CPU',
        'random_seed': 42,
        'verbose': 100,
        'early_stopping_rounds': 100,
    }
    
    if params:
        default_params.update(params)
    
    # Identify categorical feature indices
    if cat_features is None:
        cat_features = []
    
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    val_pool = Pool(X_val, y_val, cat_features=cat_features)
    
    model = CatBoostClassifier(**default_params)
    
    logger.info("Training CatBoost classifier...")
    logger.info(f"  Train: {len(X_train):,} samples, Val: {len(X_val):,} samples")
    logger.info(f"  Class balance: {y_train.mean():.3f} delayed")
    logger.info(f"  GPU: {use_gpu}")
    
    model.fit(
        train_pool,
        eval_set=val_pool,
        use_best_model=True
    )
    
    logger.info(f"Best iteration: {model.get_best_iteration()}")
    return model


def train_lightgbm(X_train, y_train, X_val, y_val,
                    cat_features=None,
                    params=None,
                    use_gpu=True):
    """
    Train LightGBM classifier for delay-risk prediction.
    
    LightGBM advantages:
    - Extremely fast on large datasets (22M+ rows)
    - Leaf-wise tree growth (faster convergence)
    - GPU histogram binning
    
    DS Concepts: Gradient boosting, leaf-wise growth, histogram binning
    """
    import lightgbm as lgb
    
    # Compute scale_pos_weight for imbalance
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    
    default_params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.05,
        'num_leaves': 127,
        'max_depth': -1,
        'min_child_samples': 100,
        'scale_pos_weight': scale_pos_weight,
        'device': 'gpu' if use_gpu else 'cpu',
        'seed': 42,
        'verbose': -1,
        'n_estimators': 2000,
    }
    
    if params:
        default_params.update(params)
    
    if cat_features:
        for col in cat_features:
            if col in X_train.columns:
                X_train[col] = X_train[col].astype('category')
                X_val[col] = X_val[col].astype('category')
    
    model = lgb.LGBMClassifier(**default_params)
    
    logger.info("Training LightGBM classifier...")
    logger.info(f"  Train: {len(X_train):,} samples, Val: {len(X_val):,} samples")
    logger.info(f"  Class balance: {y_train.mean():.3f} delayed, scale_pos_weight: {scale_pos_weight:.2f}")
    
    callbacks = [
        lgb.early_stopping(100),
        lgb.log_evaluation(100),
    ]
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks,
    )
    
    logger.info(f"Best iteration: {model.best_iteration_}")
    return model


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Comprehensive model evaluation.
    
    DS Concepts: Classification metrics, ROC-AUC, PR-AUC, calibration
    
    Returns dict with all metrics.
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    metrics = {
        'model': model_name,
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'pr_auc': average_precision_score(y_test, y_prob),
        'accuracy': (y_pred == y_test).mean(),
    }
    
    # Calibration error (ECE)
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy='uniform')
    ece = np.mean(np.abs(prob_true - prob_pred))
    metrics['ece'] = ece
    
    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    metrics['precision_delayed'] = report['1']['precision']
    metrics['recall_delayed'] = report['1']['recall']
    
    # Log results
    logger.info(f"\n{'='*50}")
    logger.info(f"Evaluation Results: {model_name}")
    logger.info(f"{'='*50}")
    logger.info(f"  F1-Score:    {metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC:     {metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC:      {metrics['pr_auc']:.4f}")
    logger.info(f"  Accuracy:    {metrics['accuracy']:.4f}")
    logger.info(f"  ECE:         {metrics['ece']:.4f}")
    logger.info(f"  Precision:   {metrics['precision_delayed']:.4f}")
    logger.info(f"  Recall:      {metrics['recall_delayed']:.4f}")
    
    return metrics


def calibrate_model(model, X_cal, y_cal, method='isotonic'):
    """
    Calibrate model probabilities using isotonic regression or Platt scaling.
    
    DS Concept: Probability calibration — ensures that a predicted 80%
    risk truly means ~80% of such cases are delayed.
    
    Critical for court administrator trust in the system.
    """
    calibrated = CalibratedClassifierCV(model, method=method, cv='prefit')
    calibrated.fit(X_cal, y_cal)
    
    logger.info(f"Model calibrated with {method} regression")
    return calibrated


def save_model(model, name: str):
    """Save trained model to disk."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.pkl"
    joblib.dump(model, path)
    logger.info(f"Model saved: {path}")
    return path


def load_model(name: str):
    """Load trained model from disk."""
    path = MODELS_DIR / f"{name}.pkl"
    model = joblib.load(path)
    logger.info(f"Model loaded: {path}")
    return model


def train_and_evaluate_all(X_train, y_train, X_val, y_val, X_test, y_test,
                            cat_features=None, use_gpu=True):
    """
    Train both CatBoost and LightGBM, evaluate, and return results.
    
    Returns dict with both models and their metrics.
    """
    results = {}
    
    # Train CatBoost
    try:
        cb_model = train_catboost(X_train, y_train, X_val, y_val,
                                   cat_features=cat_features, use_gpu=use_gpu)
        cb_metrics = evaluate_model(cb_model, X_test, y_test, "CatBoost")
        save_model(cb_model, "catboost_delay_classifier")
        results['catboost'] = {'model': cb_model, 'metrics': cb_metrics}
    except Exception as e:
        logger.error(f"CatBoost training failed: {e}")
        # Retry without GPU
        try:
            cb_model = train_catboost(X_train, y_train, X_val, y_val,
                                       cat_features=cat_features, use_gpu=False)
            cb_metrics = evaluate_model(cb_model, X_test, y_test, "CatBoost (CPU)")
            save_model(cb_model, "catboost_delay_classifier")
            results['catboost'] = {'model': cb_model, 'metrics': cb_metrics}
        except Exception as e2:
            logger.error(f"CatBoost CPU also failed: {e2}")
    
    # Train LightGBM
    try:
        lgb_model = train_lightgbm(X_train.copy(), y_train, X_val.copy(), y_val,
                                    cat_features=cat_features, use_gpu=use_gpu)
        lgb_metrics = evaluate_model(lgb_model, X_test, y_test, "LightGBM")
        save_model(lgb_model, "lightgbm_delay_classifier")
        results['lightgbm'] = {'model': lgb_model, 'metrics': lgb_metrics}
    except Exception as e:
        logger.error(f"LightGBM GPU training failed: {e}")
        try:
            lgb_model = train_lightgbm(X_train.copy(), y_train, X_val.copy(), y_val,
                                        cat_features=cat_features, use_gpu=False)
            lgb_metrics = evaluate_model(lgb_model, X_test, y_test, "LightGBM (CPU)")
            save_model(lgb_model, "lightgbm_delay_classifier")
            results['lightgbm'] = {'model': lgb_model, 'metrics': lgb_metrics}
        except Exception as e2:
            logger.error(f"LightGBM CPU also failed: {e2}")
    
    # Compare results
    if results:
        logger.info("\n" + "=" * 60)
        logger.info("MODEL COMPARISON")
        logger.info("=" * 60)
        for name, res in results.items():
            m = res['metrics']
            logger.info(f"  {name:15s} | F1: {m['f1']:.4f} | AUC: {m['roc_auc']:.4f} | ECE: {m['ece']:.4f}")
    
    return results

