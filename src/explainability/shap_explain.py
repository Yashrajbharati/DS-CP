"""
JUSTICE-RX: Explainability Module (TreeSHAP)
=============================================
Generates human-readable explanations for every prediction.

Separates factors into actionable vs non-actionable so court
administrators know what they can actually change.

Phase 9 of the project roadmap.
DS Concepts: SHAP, TreeSHAP, feature attribution, local/global explanations
"""

import numpy as np
import pandas as pd
import shap
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


# Define which features are actionable vs non-actionable
ACTIONABLE_FEATURES = [
    'monthly_filing_count', 'monthly_disposal_count',
    'court_clearance_ratio', 'cum_filings',
    'relative_court_load', 'court_pending_load',
]

NON_ACTIONABLE_FEATURES = [
    'filing_year', 'filing_month', 'filing_quarter',
    'filing_day_of_week', 'type_name', 'court_no',
    'dist_code', 'state_code',
    'is_peak_filing_season',
]


def compute_shap_values(model, X, model_type='catboost', max_samples=5000):
    """
    Compute SHAP values using TreeSHAP.
    
    DS Concept: Shapley values from cooperative game theory.
    For each prediction, SHAP assigns each feature a contribution value:
    f(x) = E[f(X)] + Σᵢ φᵢ(x)
    where φᵢ is feature i's SHAP value (its marginal contribution).
    
    TreeSHAP is exact and fast for tree-based models (O(TLD²) instead of O(2^M)).
    
    Args:
        model: Trained tree-based model (CatBoost, LightGBM, XGBoost)
        X: Feature matrix
        model_type: 'catboost', 'lightgbm', or 'xgboost'
        max_samples: Max samples for SHAP computation (for speed)
    
    Returns:
        shap.Explanation object
    """
    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42)
        logger.info(f"Sampled {max_samples} rows for SHAP (from {len(X):,})")
    else:
        X_sample = X
    
    if model_type == 'catboost':
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.TreeExplainer(model)
    
    shap_values = explainer(X_sample)
    
    logger.info(f"SHAP values computed for {len(X_sample):,} samples, "
                f"{X_sample.shape[1]} features")
    
    return shap_values


def get_global_importance(shap_values):
    """
    Get global feature importance from SHAP values.
    
    DS Concept: Global explanations — which features matter most overall?
    Uses mean absolute SHAP value across all samples.
    
    Returns:
        DataFrame sorted by importance (descending)
    """
    importance = pd.DataFrame({
        'feature': shap_values.feature_names,
        'mean_abs_shap': np.abs(shap_values.values).mean(axis=0),
        'mean_shap': shap_values.values.mean(axis=0),
    }).sort_values('mean_abs_shap', ascending=False)
    
    # Classify as actionable or not
    importance['actionable'] = importance['feature'].isin(ACTIONABLE_FEATURES)
    
    logger.info("\nGlobal Feature Importance (Top 15):")
    for _, row in importance.head(15).iterrows():
        action_tag = " [ACTIONABLE]" if row['actionable'] else ""
        logger.info(f"  {row['feature']:35s} SHAP={row['mean_abs_shap']:.4f}{action_tag}")
    
    return importance


def explain_single_case(shap_values, case_idx: int, 
                         feature_names: list = None,
                         top_k: int = 8):
    """
    Generate plain-language explanation for a single case.
    
    DS Concept: Local explanations — why does THIS specific case
    have a high/low risk score?
    
    Returns a readable explanation dict.
    """
    case_shap = shap_values[case_idx]
    
    # Sort features by absolute SHAP value
    feature_contribs = pd.DataFrame({
        'feature': case_shap.feature_names if feature_names is None else feature_names,
        'shap_value': case_shap.values,
    }).sort_values('shap_value', key=abs, ascending=False)
    
    # Separate into positive (increasing risk) and negative (decreasing risk)
    risk_increasing = feature_contribs[feature_contribs['shap_value'] > 0].head(top_k)
    risk_decreasing = feature_contribs[feature_contribs['shap_value'] < 0].head(top_k)
    
    explanation = {
        'base_value': case_shap.base_values if hasattr(case_shap, 'base_values') else None,
        'predicted_value': case_shap.values.sum() + (case_shap.base_values if hasattr(case_shap, 'base_values') else 0),
        'top_risk_factors': [],
        'top_protective_factors': [],
        'actionable_recommendations': [],
    }
    
    for _, row in risk_increasing.iterrows():
        is_actionable = row['feature'] in ACTIONABLE_FEATURES
        explanation['top_risk_factors'].append({
            'feature': row['feature'],
            'contribution': row['shap_value'],
            'actionable': is_actionable,
        })
        if is_actionable:
            explanation['actionable_recommendations'].append(
                f"Reduce '{row['feature']}' to lower delay risk by {abs(row['shap_value']):.3f}"
            )
    
    for _, row in risk_decreasing.iterrows():
        explanation['top_protective_factors'].append({
            'feature': row['feature'],
            'contribution': row['shap_value'],
            'actionable': row['feature'] in ACTIONABLE_FEATURES,
        })
    
    return explanation


def format_explanation_text(explanation: dict, case_id: str = "Unknown",
                             risk_score: float = None) -> str:
    """
    Format explanation as a plain-language text block.
    
    Designed for court administrators — no ML jargon.
    """
    lines = []
    lines.append("=" * 55)
    lines.append(f"  JUSTICE-RX: CASE DELAY RISK EXPLANATION")
    lines.append("=" * 55)
    lines.append(f"  Case ID: {case_id}")
    if risk_score is not None:
        risk_label = "HIGH" if risk_score >= 0.7 else "MODERATE" if risk_score >= 0.4 else "LOW"
        lines.append(f"  Delay Risk Score: {risk_score*100:.1f}% ({risk_label})")
    lines.append("")
    
    lines.append("  TOP REASONS FOR DELAY RISK:")
    for i, factor in enumerate(explanation['top_risk_factors'][:5], 1):
        tag = " ⚡ ACTIONABLE" if factor['actionable'] else ""
        lines.append(f"    {i}. ↑ {factor['feature']} (+{factor['contribution']:.3f}){tag}")
    
    lines.append("")
    lines.append("  FACTORS REDUCING RISK:")
    for i, factor in enumerate(explanation['top_protective_factors'][:3], 1):
        lines.append(f"    {i}. ↓ {factor['feature']} ({factor['contribution']:.3f})")
    
    if explanation['actionable_recommendations']:
        lines.append("")
        lines.append("  RECOMMENDATIONS:")
        for rec in explanation['actionable_recommendations'][:3]:
            lines.append(f"    → {rec}")
    
    lines.append("=" * 55)
    return "\n".join(lines)


def generate_audit_brief(case_id, risk_score, duration_range, 
                          explanation, output_dir=None):
    """
    Generate a Markdown audit brief for a flagged case.
    
    This is the final deliverable that court vigilance committees use.
    """
    if output_dir is None:
        output_dir = REPORTS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    risk_label = "HIGH" if risk_score >= 0.7 else "MODERATE" if risk_score >= 0.4 else "LOW"
    
    md = f"""# JUSTICE-RX: Case Delay Risk Assessment

## Case: {case_id}

| Metric | Value |
|--------|-------|
| **Delay Risk Score** | {risk_score*100:.1f}% ({risk_label}) |
| **Predicted Duration** | {duration_range.get('lower', '?'):.0f} – {duration_range.get('upper', '?'):.0f} months |
| **Confidence Level** | {duration_range.get('confidence', 0.9)*100:.0f}% |
| **Median Estimate** | {duration_range.get('median', '?'):.0f} months |

## Top Delay Risk Factors

| # | Factor | Contribution | Actionable? |
|---|--------|-------------|-------------|
"""
    for i, f in enumerate(explanation['top_risk_factors'][:5], 1):
        action = "✅ Yes" if f['actionable'] else "❌ No"
        md += f"| {i} | {f['feature']} | +{f['contribution']:.3f} | {action} |\n"
    
    if explanation['actionable_recommendations']:
        md += "\n## Recommended Actions\n\n"
        for rec in explanation['actionable_recommendations']:
            md += f"- {rec}\n"
    
    md += f"\n---\n*Generated by JUSTICE-RX Decision Support System*\n"
    
    filepath = output_dir / f"audit_brief_{case_id}.md"
    with open(filepath, 'w') as f:
        f.write(md)
    
    logger.info(f"Audit brief saved: {filepath}")
    return filepath

