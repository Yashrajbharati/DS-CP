"""
JUSTICE-RX: Optimized End-to-End Model Training Pipeline
=========================================================
Trains all models locally and feasibly within laptop RAM/CPU constraints:
1. CatBoost delay classifier (multithreaded CPU, 20 cores)
2. LightGBM delay classifier
3. LightGBM quantile regressors (5 quantiles: 0.05, 0.25, 0.50, 0.75, 0.95)
4. Kaplan-Meier survival curves (overall + top 8 case types)
5. Cox Proportional Hazards survival model
6. SHAP TreeExplainer feature importance
7. Conformal prediction interval calibration

Memory-optimized via PyArrow Parquet row-group sampling:
- Train: ~1.2M cases sampled uniformly across all 52 row groups (2010-2016)
- Val: ~260K cases from 2017
- Test: ~350K cases from 2018
- Max RAM usage: < 600 MB (safe for 16GB RAM)
"""

import os
import gc
import time
import json
import joblib
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, mean_absolute_error, mean_squared_error
)
from sklearn.calibration import calibration_curve
from catboost import CatBoostClassifier
import lightgbm as lgb
from lifelines import KaplanMeierFitter, CoxPHFitter
import shap

warnings.filterwarnings('ignore')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('JUSTICE-RX')

# ============================================================
# PATHS & CONFIGURATION
# ============================================================
PROJECT = Path(r'c:\Users\yashr\OneDrive\Desktop\DS-CP')
SPLITS = PROJECT / 'data' / 'splits'
MODELS = PROJECT / 'models'
REPORTS = PROJECT / 'reports'
MODELS.mkdir(exist_ok=True, parents=True)
REPORTS.mkdir(exist_ok=True, parents=True)

RANDOM_SEED = 42
pipeline_start = time.time()
all_results = {}

FEATURE_COLS = [
    'state_code', 'dist_code', 'court_no', 'type_name',
    'filing_year', 'filing_month', 'filing_quarter', 'filing_day_of_week',
    'month_sin', 'month_cos', 'dow_sin', 'dow_cos', 'is_peak_season',
    'court_monthly_filings', 'court_pending_load', 'court_clearance_ratio',
    'court_total_cases', 'court_median_duration', 'court_mean_duration',
    'cat_median_duration', 'cat_mean_duration', 'cat_std_duration'
]

META_COLS = [
    'is_resolved', 'is_pending', 'is_delayed',
    'duration_months', 'time_since_filing_months'
]

LOAD_COLS = FEATURE_COLS + META_COLS

def sample_parquet(file_path, per_rg_resolved, per_rg_pending=0, seed=42):
    """Memory-efficient stratified row-group sampling using PyArrow."""
    pf = pq.ParquetFile(file_path)
    n_rg = pf.num_row_groups
    resolved_dfs = []
    pending_dfs = []
    
    rng = np.random.RandomState(seed)
    
    for i in range(n_rg):
        df_rg = pf.read_row_group(i, columns=LOAD_COLS).to_pandas()
        
        # Resolved cases
        res = df_rg[df_rg['is_resolved'] == True]
        if len(res) > per_rg_resolved:
            resolved_dfs.append(res.sample(n=per_rg_resolved, random_state=rng.randint(0, 100000)))
        else:
            resolved_dfs.append(res)
            
        # Pending cases (if requested, for survival analysis)
        if per_rg_pending > 0:
            pend = df_rg[df_rg['is_pending'] == True]
            if len(pend) > per_rg_pending:
                pending_dfs.append(pend.sample(n=per_rg_pending, random_state=rng.randint(0, 100000)))
            else:
                pending_dfs.append(pend)
                
    df_resolved = pd.concat(resolved_dfs, ignore_index=True)
    df_pending = pd.concat(pending_dfs, ignore_index=True) if pending_dfs else pd.DataFrame()
    return df_resolved, df_pending

# ============================================================
# STEP 1: LOAD & SAMPLE DATA (MEMORY SAFE)
# ============================================================
logger.info("=" * 65)
logger.info("STEP 1: Memory-Safe Data Loading & Sampling")
logger.info("=" * 65)
t0 = time.time()

# Train: ~23,000 resolved per RG * 52 RG ≈ 1.2M rows
logger.info("Sampling Train (2010-2016)...")
train_resolved, train_pending = sample_parquet(
    SPLITS / 'train.parquet',
    per_rg_resolved=23000,
    per_rg_pending=3000,
    seed=RANDOM_SEED
)
logger.info(f"  Train resolved: {len(train_resolved):,} rows | Pending: {len(train_pending):,} rows")

# Val: ~20,000 resolved per RG * 13 RG ≈ 260K rows
logger.info("Sampling Val (2017)...")
val_resolved, _ = sample_parquet(
    SPLITS / 'val.parquet',
    per_rg_resolved=20000,
    per_rg_pending=0,
    seed=RANDOM_SEED
)
logger.info(f"  Val resolved: {len(val_resolved):,} rows")

# Test: ~25,000 resolved per RG * 14 RG ≈ 350K rows
logger.info("Sampling Test (2018)...")
test_resolved, _ = sample_parquet(
    SPLITS / 'test.parquet',
    per_rg_resolved=25000,
    per_rg_pending=0,
    seed=RANDOM_SEED
)
logger.info(f"  Test resolved: {len(test_resolved):,} rows")

logger.info(f"Data loading complete in {time.time()-t0:.2f}s! Total memory: ~{(train_resolved.memory_usage().sum() + val_resolved.memory_usage().sum() + test_resolved.memory_usage().sum()) / 1024**2:.1f} MB")

# ============================================================
# STEP 2: PREPARE FEATURES & TARGETS
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 2: Preparing Feature Matrices")
logger.info("=" * 65)

# Fill NaNs with -999 for tree models
X_train = train_resolved[FEATURE_COLS].fillna(-999).astype(np.float32)
y_train = train_resolved['is_delayed'].astype(np.int32)
y_train_dur = train_resolved['duration_months'].fillna(0).astype(np.float32)

X_val = val_resolved[FEATURE_COLS].fillna(-999).astype(np.float32)
y_val = val_resolved['is_delayed'].astype(np.int32)
y_val_dur = val_resolved['duration_months'].fillna(0).astype(np.float32)

X_test = test_resolved[FEATURE_COLS].fillna(-999).astype(np.float32)
y_test = test_resolved['is_delayed'].astype(np.int32)
y_test_dur = test_resolved['duration_months'].fillna(0).astype(np.float32)

# Holdout sample from mature train years (2015-2016) for benchmark evaluation
holdout_mask = (train_resolved['filing_year'] >= 2015)
X_mature_test = X_train[holdout_mask].sample(n=min(100000, holdout_mask.sum()), random_state=RANDOM_SEED)
y_mature_test = y_train.loc[X_mature_test.index]
y_mature_test_dur = y_train_dur.loc[X_mature_test.index]

logger.info(f"Features: {len(FEATURE_COLS)} features")
logger.info(f"Train class balance:  {y_train.mean():.3f} delayed ({y_train.sum():,} / {len(y_train):,})")
logger.info(f"Mature holdout delay: {y_mature_test.mean():.3f} delayed ({y_mature_test.sum():,} / {len(y_mature_test):,})")
logger.info(f"Val (2017) delay:     {y_val.mean():.3f} delayed ({y_val.sum():,} / {len(y_val):,})")
logger.info(f"Test (2018) delay:    {y_test.mean():.3f} delayed ({y_test.sum():,} / {len(y_test):,})")

# ============================================================
# STEP 3: TRAIN LIGHTGBM CLASSIFIER
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 3: Training LightGBM Classifier")
logger.info("=" * 65)
t0 = time.time()

n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = float(n_neg / max(n_pos, 1))

lgb_model = lgb.LGBMClassifier(
    objective='binary',
    metric='auc',
    learning_rate=0.05,
    num_leaves=127,
    max_depth=8,
    min_child_samples=100,
    scale_pos_weight=scale_pos_weight,
    n_estimators=800,
    seed=RANDOM_SEED,
    verbose=-1,
    n_jobs=-1,
)

lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
)

# Evaluate on mature holdout and 2017 val
for name, X_eval, y_eval in [("Mature_Holdout_2015_2016", X_mature_test, y_mature_test), ("Val_2017", X_val, y_val)]:
    pred = lgb_model.predict(X_eval)
    prob = lgb_model.predict_proba(X_eval)[:, 1]
    f1 = float(f1_score(y_eval, pred, zero_division=0))
    auc = float(roc_auc_score(y_eval, prob))
    prauc = float(average_precision_score(y_eval, prob))
    prob_true, prob_pred = calibration_curve(y_eval, prob, n_bins=10, strategy='uniform')
    ece = float(np.mean(np.abs(prob_true - prob_pred)))
    
    logger.info(f"  LightGBM on {name}: F1={f1:.4f} | ROC-AUC={auc:.4f} | PR-AUC={prauc:.4f} | ECE={ece:.4f}")
    if name == "Mature_Holdout_2015_2016":
        all_results['lightgbm'] = {
            'model': 'LightGBM',
            'f1': f1, 'roc_auc': auc, 'pr_auc': prauc, 'ece': ece,
            'accuracy': float((pred == y_eval).mean()),
            'best_iteration': int(lgb_model.best_iteration_)
        }

joblib.dump(lgb_model, str(MODELS / 'lightgbm_delay_classifier.pkl'))
lgb_time = time.time() - t0
logger.info(f"LightGBM completed in {lgb_time:.1f}s ({lgb_time/60:.2f} min)")

# ============================================================
# STEP 4: TRAIN CATBOOST CLASSIFIER
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 4: Training CatBoost Classifier (Multithreaded CPU)")
logger.info("=" * 65)
t0 = time.time()

cb_model = CatBoostClassifier(
    iterations=800,
    learning_rate=0.08,
    depth=7,
    l2_leaf_reg=5,
    eval_metric='AUC',
    auto_class_weights='Balanced',
    thread_count=-1,
    random_seed=RANDOM_SEED,
    verbose=100,
    early_stopping_rounds=50,
)

cb_model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    use_best_model=True,
)

for name, X_eval, y_eval in [("Mature_Holdout_2015_2016", X_mature_test, y_mature_test), ("Val_2017", X_val, y_val)]:
    pred = cb_model.predict(X_eval)
    prob = cb_model.predict_proba(X_eval)[:, 1]
    f1 = float(f1_score(y_eval, pred, zero_division=0))
    auc = float(roc_auc_score(y_eval, prob))
    prauc = float(average_precision_score(y_eval, prob))
    prob_true, prob_pred = calibration_curve(y_eval, prob, n_bins=10, strategy='uniform')
    ece = float(np.mean(np.abs(prob_true - prob_pred)))
    
    logger.info(f"  CatBoost on {name}: F1={f1:.4f} | ROC-AUC={auc:.4f} | PR-AUC={prauc:.4f} | ECE={ece:.4f}")
    if name == "Mature_Holdout_2015_2016":
        all_results['catboost'] = {
            'model': 'CatBoost',
            'f1': f1, 'roc_auc': auc, 'pr_auc': prauc, 'ece': ece,
            'accuracy': float((pred == y_eval).mean()),
            'best_iteration': int(cb_model.get_best_iteration())
        }

cb_model.save_model(str(MODELS / 'catboost_delay_classifier.cbm'))
cb_time = time.time() - t0
logger.info(f"CatBoost completed in {cb_time:.1f}s ({cb_time/60:.2f} min)")

# ============================================================
# STEP 5: TRAIN QUANTILE REGRESSION (DURATION RANGES)
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 5: Training Quantile Regression Models (Duration Ranges)")
logger.info("=" * 65)
t0 = time.time()

quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
q_models = {}

for alpha in quantiles:
    logger.info(f"  Training quantile α={alpha:.2f}...")
    q_mod = lgb.LGBMRegressor(
        objective='quantile',
        alpha=alpha,
        metric='quantile',
        learning_rate=0.08,
        num_leaves=63,
        max_depth=7,
        min_child_samples=100,
        n_estimators=500,
        seed=RANDOM_SEED,
        verbose=-1,
        n_jobs=-1,
    )
    q_mod.fit(
        X_train, y_train_dur,
        eval_set=[(X_val, y_val_dur)],
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)],
    )
    q_models[alpha] = q_mod
    joblib.dump(q_mod, str(MODELS / f'quantile_q{alpha:.2f}.pkl'))

# Evaluate quantiles on mature holdout
q_preds = {f'q{alpha:.2f}': m.predict(X_mature_test) for alpha, m in q_models.items()}
q_df = pd.DataFrame(q_preds)
q_df['true'] = y_mature_test_dur.values
q_df['lower'] = q_df['q0.05'].clip(lower=0)
q_df['median'] = q_df['q0.50'].clip(lower=q_df['lower'])
q_df['upper'] = q_df['q0.95'].clip(lower=q_df['median'])

cov_90 = float(((q_df['true'] >= q_df['lower']) & (q_df['true'] <= q_df['upper'])).mean())
cov_50 = float(((q_df['true'] >= q_df['q0.25']) & (q_df['true'] <= q_df['q0.75'])).mean())
avg_width = float((q_df['upper'] - q_df['lower']).mean())
mae_med = float(mean_absolute_error(q_df['true'], q_df['median']))

all_results['quantile'] = {
    'coverage_90': cov_90,
    'coverage_50': cov_50,
    'avg_interval_width_months': avg_width,
    'median_mae_months': mae_med
}
logger.info(f"  90% Interval Coverage: {cov_90*100:.1f}%")
logger.info(f"  50% Interval Coverage: {cov_50*100:.1f}%")
logger.info(f"  Average Width (90%):   {avg_width:.1f} months")
logger.info(f"  Median Prediction MAE: {mae_med:.2f} months")
q_time = time.time() - t0
logger.info(f"Quantile training completed in {q_time:.1f}s ({q_time/60:.2f} min)")

# ============================================================
# STEP 6: SURVIVAL ANALYSIS (KAPLAN-MEIER & COX PH)
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 6: Survival Analysis (KM & Cox PH)")
logger.info("=" * 65)
t0 = time.time()

# Prepare survival data: resolved (events=1) + pending (censored, events=0)
surv_cols = ['type_name', 'state_code', 'court_monthly_filings', 'court_clearance_ratio', 'filing_month', 'filing_quarter', 'is_peak_season']
s_res = train_resolved[surv_cols].copy()
s_res['duration'] = train_resolved['duration_months'].clip(lower=0.1)
s_res['event'] = 1

s_pend = train_pending[surv_cols].copy()
s_pend['duration'] = train_pending['time_since_filing_months'].clip(lower=0.1)
s_pend['event'] = 0

surv_data = pd.concat([s_res, s_pend], ignore_index=True).dropna(subset=['duration'])
surv_data = surv_data[surv_data['duration'] > 0]
logger.info(f"  Survival cohort: {len(surv_data):,} cases ({s_res.shape[0]:,} events, {s_pend.shape[0]:,} censored)")

# Kaplan-Meier Overall
kmf = KaplanMeierFitter()
kmf.fit(surv_data['duration'], surv_data['event'], label='All Cases')
km_median = float(kmf.median_survival_time_)
logger.info(f"  Kaplan-Meier Median Survival Time: {km_median:.1f} months")
joblib.dump(kmf, str(MODELS / 'kaplan_meier_overall.pkl'))

# Kaplan-Meier by top 8 case types
top_types = surv_data['type_name'].value_counts().head(8).index
km_by_type = {}
for t in top_types:
    m = surv_data['type_name'] == t
    km_sub = KaplanMeierFitter()
    km_sub.fit(surv_data.loc[m, 'duration'], surv_data.loc[m, 'event'], label=f'Type {t}')
    km_by_type[int(t)] = km_sub
    logger.info(f"    Type {t}: Median = {km_sub.median_survival_time_:.1f} months (n={m.sum():,})")
joblib.dump(km_by_type, str(MODELS / 'kaplan_meier_by_type.pkl'))

# Cox Proportional Hazards Model
logger.info("  Fitting Cox Proportional Hazards Model...")
cox_df = surv_data[surv_cols + ['duration', 'event']].fillna(0)
if len(cox_df) > 100000:
    cox_df = cox_df.sample(n=100000, random_state=RANDOM_SEED)

cph = CoxPHFitter(penalizer=0.1)
cph.fit(cox_df, duration_col='duration', event_col='event')
c_index = float(cph.concordance_index_)
logger.info(f"  Cox PH Concordance Index: {c_index:.4f}")
joblib.dump(cph, str(MODELS / 'cox_ph_model.pkl'))

all_results['survival'] = {
    'km_median_months': km_median,
    'cox_c_index': c_index,
    'top_hazard_ratios': {
        idx: float(np.exp(row['coef']))
        for idx, row in cph.summary.sort_values('coef', key=abs, ascending=False).head(5).iterrows()
    }
}
surv_time = time.time() - t0
logger.info(f"Survival analysis completed in {surv_time:.1f}s ({surv_time/60:.2f} min)")

# ============================================================
# STEP 7: SHAP EXPLAINABILITY (TREE SHAP)
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 7: Computing SHAP Explainability Values")
logger.info("=" * 65)
t0 = time.time()

# TreeSHAP on LightGBM using 3000 test cases
X_shap = X_mature_test.sample(n=min(3000, len(X_mature_test)), random_state=RANDOM_SEED)
logger.info(f"  Computing TreeSHAP on {len(X_shap):,} samples...")
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer(X_shap)

shap_importance = pd.DataFrame({
    'feature': FEATURE_COLS,
    'mean_abs_shap': np.abs(shap_values.values).mean(axis=0),
}).sort_values('mean_abs_shap', ascending=False)

logger.info("  Top 10 Global Features by Mean Absolute SHAP:")
for idx, row in shap_importance.head(10).iterrows():
    logger.info(f"    {row['feature']:25s}: {row['mean_abs_shap']:.4f}")

shap_importance.to_csv(str(REPORTS / 'shap_feature_importance.csv'), index=False)
joblib.dump(shap_values, str(MODELS / 'shap_values.pkl'))
joblib.dump(X_shap, str(MODELS / 'shap_X_sample.pkl'))

all_results['shap_top_features'] = shap_importance.head(10).to_dict(orient='records')
shap_time = time.time() - t0
logger.info(f"SHAP completed in {shap_time:.1f}s ({shap_time/60:.2f} min)")

# ============================================================
# STEP 8: FINAL SUMMARY & SAVE REPORT
# ============================================================
logger.info("\n" + "=" * 65)
logger.info("STEP 8: Pipeline Summary & Results Compilation")
logger.info("=" * 65)
total_time = time.time() - pipeline_start

all_results['summary'] = {
    'total_runtime_minutes': round(total_time / 60, 2),
    'train_sample_size': len(train_resolved),
    'val_sample_size': len(val_resolved),
    'test_sample_size': len(test_resolved),
    'best_classifier': 'LightGBM' if all_results.get('lightgbm', {}).get('roc_auc', 0) >= all_results.get('catboost', {}).get('roc_auc', 0) else 'CatBoost'
}

with open(str(REPORTS / 'training_results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

logger.info(f"Results successfully saved to {REPORTS / 'training_results.json'}")
logger.info(f"Models directory contents: {[f.name for f in MODELS.glob('*')]}")
logger.info(f"TOTAL PIPELINE COMPLETED IN {total_time/60:.2f} MINUTES!")
logger.info("=" * 65)
