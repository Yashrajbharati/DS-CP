"""
JUSTICE-RX: Survival Analysis Module
======================================
Handles pending/unresolved cases using survival models.

The base paper threw away pending cases. We use them as
right-censored observations via survival analysis.

Phase 8 of the project roadmap.
DS Concepts: Survival analysis, right-censoring, Kaplan-Meier,
             Cox Proportional Hazards, Weibull AFT, hazard functions
"""

import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def prepare_survival_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare data for survival analysis.
    
    For survival models we need:
    - duration: time-to-event (resolution) or time-to-censoring
    - event: 1 if resolved (event observed), 0 if still pending (censored)
    
    DS Concept: Right-censoring
    A pending case is "right-censored" — we know it has lasted at least X months,
    but we don't know the final duration. Survival analysis correctly handles this.
    """
    df = df.copy()
    
    # Duration: for resolved cases = actual duration; for pending = time since filing
    df['survival_duration'] = np.where(
        df['is_resolved'],
        df['duration_months'],
        df['time_since_filing_months']
    )
    
    # Event indicator: 1 = resolved (event happened), 0 = pending (censored)
    df['event_observed'] = df['is_resolved'].astype(int)
    
    # Remove rows with invalid survival duration
    valid = df['survival_duration'].notna() & (df['survival_duration'] > 0)
    df = df[valid]
    
    resolved = df['event_observed'].sum()
    censored = (1 - df['event_observed']).sum()
    logger.info(f"Survival data: {len(df):,} observations "
                f"({resolved:,} events, {censored:,} censored)")
    
    return df


def fit_kaplan_meier(df: pd.DataFrame, group_col: str = None, 
                      max_groups: int = 10):
    """
    Fit Kaplan-Meier survival curves.
    
    DS Concept: Non-parametric survival estimation.
    KM estimator: Ŝ(t) = ∏ (1 - dᵢ/nᵢ) for all tᵢ ≤ t
    where dᵢ = events at time tᵢ, nᵢ = at-risk population at tᵢ.
    
    Shows: "What % of cases are still pending after N months?"
    
    Args:
        df: DataFrame with 'survival_duration' and 'event_observed'
        group_col: Column to stratify by (e.g., 'type_name' for case type)
    
    Returns:
        dict of group_name → KaplanMeierFitter
    """
    from lifelines import KaplanMeierFitter
    
    results = {}
    
    if group_col is None:
        # Overall KM curve
        kmf = KaplanMeierFitter()
        kmf.fit(df['survival_duration'], df['event_observed'],
                label='All Cases')
        results['all'] = kmf
        
        median = kmf.median_survival_time_
        logger.info(f"Overall median survival time: {median:.1f} months")
    else:
        # Stratified KM curves
        groups = df[group_col].value_counts().head(max_groups).index
        
        for group in groups:
            mask = df[group_col] == group
            group_df = df[mask]
            
            kmf = KaplanMeierFitter()
            kmf.fit(group_df['survival_duration'], group_df['event_observed'],
                    label=str(group))
            results[group] = kmf
            
            median = kmf.median_survival_time_
            logger.info(f"  {group}: median = {median:.1f} months, n = {len(group_df):,}")
    
    return results


def fit_cox_ph(df: pd.DataFrame, feature_cols: list, 
                penalizer: float = 0.01):
    """
    Fit Cox Proportional Hazards model.
    
    DS Concept: Semi-parametric survival regression.
    h(t|x) = h₀(t) · exp(β₁x₁ + β₂x₂ + ... + βₚxₚ)
    
    - h₀(t) is the baseline hazard (unspecified)
    - exp(βᵢ) = hazard ratio: how much feature xᵢ multiplies the
      probability of resolution at any time point
    
    Interpretation:
    - HR > 1: feature increases hazard (case resolves FASTER)
    - HR < 1: feature decreases hazard (case takes LONGER)
    
    Args:
        df: Survival-prepared DataFrame
        feature_cols: List of feature columns to include
        penalizer: L2 regularization (prevents overfitting)
    
    Returns:
        Fitted CoxPHFitter
    """
    from lifelines import CoxPHFitter
    
    # Prepare data for Cox PH
    cox_cols = feature_cols + ['survival_duration', 'event_observed']
    cox_df = df[cox_cols].dropna()
    
    # Cox PH requires numeric features only
    for col in feature_cols:
        if cox_df[col].dtype == 'object':
            cox_df[col] = cox_df[col].astype('category').cat.codes
    
    cph = CoxPHFitter(penalizer=penalizer)
    
    logger.info(f"Fitting Cox PH model with {len(feature_cols)} features "
                f"on {len(cox_df):,} observations...")
    
    cph.fit(cox_df, duration_col='survival_duration', 
            event_col='event_observed')
    
    # Log top hazard ratios
    summary = cph.summary
    summary['hazard_ratio'] = np.exp(summary['coef'])
    top_features = summary.sort_values('coef', key=abs, ascending=False).head(10)
    
    logger.info("\nTop 10 features by hazard ratio:")
    for idx, row in top_features.iterrows():
        hr = row['hazard_ratio']
        direction = "faster resolution" if hr > 1 else "slower resolution"
        logger.info(f"  {idx:30s} HR={hr:.3f} ({direction})")
    
    # Concordance index
    c_index = cph.concordance_index_
    logger.info(f"\nConcordance Index (C-index): {c_index:.4f}")
    
    return cph


def fit_weibull_aft(df: pd.DataFrame, feature_cols: list,
                     penalizer: float = 0.01):
    """
    Fit Weibull Accelerated Failure Time (AFT) model.
    
    DS Concept: Parametric survival regression.
    Assumes duration follows a Weibull distribution:
    S(t|x) = exp(-(t/λ(x))^ρ)
    
    Unlike Cox PH which models hazard ratios, Weibull AFT directly
    models the expected duration as a function of features.
    
    Returns:
        Fitted WeibullAFTFitter
    """
    from lifelines import WeibullAFTFitter
    
    # Prepare data
    aft_cols = feature_cols + ['survival_duration', 'event_observed']
    aft_df = df[aft_cols].dropna()
    
    for col in feature_cols:
        if aft_df[col].dtype == 'object':
            aft_df[col] = aft_df[col].astype('category').cat.codes
    
    aft = WeibullAFTFitter(penalizer=penalizer)
    
    logger.info(f"Fitting Weibull AFT model with {len(feature_cols)} features...")
    
    aft.fit(aft_df, duration_col='survival_duration',
            event_col='event_observed')
    
    c_index = aft.concordance_index_
    logger.info(f"Weibull AFT C-index: {c_index:.4f}")
    
    return aft


def predict_survival_times(model, X_new, percentiles=(0.25, 0.50, 0.75)):
    """
    Predict survival percentiles for new cases.
    
    E.g., "25% of similar cases resolve within X months,
           50% within Y months, 75% within Z months"
    """
    from lifelines import CoxPHFitter, WeibullAFTFitter
    
    results = {}
    
    for p in percentiles:
        if isinstance(model, CoxPHFitter):
            # Cox PH: predict percentile survival time
            surv = model.predict_percentile(X_new, p=p)
            results[f'p{int(p*100)}'] = surv
        elif isinstance(model, WeibullAFTFitter):
            surv = model.predict_percentile(X_new, p=p)
            results[f'p{int(p*100)}'] = surv
    
    return pd.DataFrame(results)


def save_survival_model(model, name: str):
    """Save survival model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"survival_{name}.pkl"
    joblib.dump(model, path)
    logger.info(f"Survival model saved: {path}")

