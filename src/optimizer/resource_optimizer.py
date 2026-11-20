"""
JUSTICE-RX: Resource Allocation Optimizer
==========================================
Distributes limited extra processing slots across case categories
to minimize total expected backlog.

This is the PRESCRIPTIVE component — the key innovation that no
existing paper has done in the judicial domain.

Phase 10 of the project roadmap.
DS Concepts: Constrained optimization (LP/IP), prescriptive analytics
"""

import numpy as np
import pandas as pd
import logging
from pulp import (
    LpProblem, LpMinimize, lpSum, value
)
try:
    from pulp import HiGHS
    import highspy  # noqa: F401 — verify backend is actually available
    _SOLVER = HiGHS(msg=0)
except Exception:
    _SOLVER = None  # falls back to PuLP default (CBC)

logger = logging.getLogger(__name__)


def compute_category_backlog(df: pd.DataFrame, 
                              case_type_col: str = 'type_name',
                              delay_threshold_months: float = 24.0):
    """
    Compute current backlog statistics per case category.
    
    For each category, calculates:
    - pending_count: number of currently pending cases
    - avg_monthly_disposals: historical average disposals per month
    - predicted_delayed_count: how many pending cases are predicted to exceed threshold
    - months_to_clear: estimated months to clear pending backlog at current rate
    
    Returns:
        DataFrame with per-category backlog stats
    """
    stats = []
    
    for cat, group in df.groupby(case_type_col):
        pending = group[group['is_pending'] == True]
        resolved = group[group['is_resolved'] == True]
        
        # Historical disposal rate
        if 'filing_year' in resolved.columns and len(resolved) > 0:
            years = resolved['filing_year'].nunique()
            avg_yearly_disposals = len(resolved) / max(years, 1)
            avg_monthly_disposals = avg_yearly_disposals / 12
        else:
            avg_monthly_disposals = max(len(resolved) / 12, 1)
        
        # Predicted delayed cases (if model predictions available)
        predicted_delayed = 0
        if 'predicted_risk' in pending.columns:
            predicted_delayed = (pending['predicted_risk'] >= 0.5).sum()
        elif 'is_delayed' in resolved.columns:
            delay_rate = resolved['is_delayed'].mean() if len(resolved) > 0 else 0.5
            predicted_delayed = int(len(pending) * delay_rate)
        
        stats.append({
            'category': cat,
            'pending_count': len(pending),
            'resolved_count': len(resolved),
            'avg_monthly_disposals': avg_monthly_disposals,
            'predicted_delayed': predicted_delayed,
            'months_to_clear': len(pending) / max(avg_monthly_disposals, 1),
        })
    
    stats_df = pd.DataFrame(stats).sort_values('pending_count', ascending=False)
    
    logger.info(f"\nCategory Backlog Summary:")
    logger.info(f"{'Category':25s} {'Pending':>10s} {'Pred Delayed':>13s} {'Mo. to Clear':>13s}")
    logger.info("-" * 65)
    for _, row in stats_df.head(10).iterrows():
        logger.info(f"{row['category']:25s} {row['pending_count']:>10,} "
                     f"{row['predicted_delayed']:>13,} {row['months_to_clear']:>13.1f}")
    
    return stats_df


def optimize_slot_allocation(backlog_stats: pd.DataFrame,
                               total_budget: int = 50,
                               slots_per_case_month: float = 0.5):
    """
    Optimize distribution of extra processing slots across case categories.
    
    DS Concept: Integer Linear Programming
    
    Decision variable: x_c = extra weekly slots allocated to category c
    
    Objective: Minimize total expected backlog after intervention
        min Σ_c max(pending_c - (disposal_rate_c + x_c * efficiency) * T, 0)
    
    Constraints:
        Σ_c x_c ≤ B  (total budget)
        x_c ≥ 0       (non-negativity)
        x_c ∈ Z        (integer slots)
    
    Args:
        backlog_stats: Per-category backlog statistics
        total_budget: Total extra weekly processing slots available
        slots_per_case_month: How many cases one extra slot processes per month
    
    Returns:
        DataFrame with optimal allocation and expected impact
    """
    categories = backlog_stats['category'].tolist()
    n_cats = len(categories)
    
    logger.info(f"\nOptimizing slot allocation:")
    logger.info(f"  Budget: {total_budget} extra weekly slots")
    logger.info(f"  Categories: {n_cats}")
    logger.info(f"  Efficiency: {slots_per_case_month} cases/slot/month")
    
    # Create optimization problem
    prob = LpProblem("JUSTICE_RX_Resource_Allocation", LpMinimize)
    
    # Decision variables: extra slots per category
    x = {cat: prob.add_variable(f"slots_{i}", lowBound=0, cat='Integer')
         for i, cat in enumerate(categories)}
    
    # Auxiliary variables for linearization of max(backlog - reduction, 0)
    residual = {cat: prob.add_variable(f"residual_{i}", lowBound=0, cat='Continuous')
                for i, cat in enumerate(categories)}
    
    # Objective: minimize total residual backlog
    prob += lpSum(residual[cat] for cat in categories)
    
    # Budget constraint
    prob += lpSum(x[cat] for cat in categories) <= total_budget
    
    # Backlog reduction constraints
    # For 12-month planning horizon
    planning_horizon = 12  # months
    
    for _, row in backlog_stats.iterrows():
        cat = row['category']
        current_pending = row['pending_count']
        base_disposal_rate = row['avg_monthly_disposals']
        
        # Extra cases resolved = extra_slots * efficiency * planning_horizon
        # Residual backlog ≥ pending - (base_disposals + extra_disposals) * horizon
        # But residual ≥ 0 (already enforced by lowBound=0)
        total_projected_disposals = (
            base_disposal_rate * planning_horizon + 
            x[cat] * slots_per_case_month * planning_horizon
        )
        prob += residual[cat] >= current_pending - total_projected_disposals
    
    # Solve
    if _SOLVER is not None:
        prob.solve(_SOLVER)
    else:
        prob.solve()
    
    # Extract results
    results = []
    for _, row in backlog_stats.iterrows():
        cat = row['category']
        allocated = int(value(x[cat]))
        extra_disposals = allocated * slots_per_case_month * planning_horizon
        
        new_backlog = max(0, row['pending_count'] - 
                          (row['avg_monthly_disposals'] * planning_horizon + extra_disposals))
        reduction = row['pending_count'] - new_backlog
        reduction_pct = reduction / max(row['pending_count'], 1) * 100
        
        results.append({
            'category': cat,
            'current_pending': row['pending_count'],
            'extra_slots_allocated': allocated,
            'extra_cases_processed': int(extra_disposals),
            'projected_backlog': int(new_backlog),
            'backlog_reduction': int(reduction),
            'reduction_pct': reduction_pct,
        })
    
    results_df = pd.DataFrame(results).sort_values('extra_slots_allocated', ascending=False)
    
    # Summary
    total_allocated = results_df['extra_slots_allocated'].sum()
    total_reduction = results_df['backlog_reduction'].sum()
    
    logger.info(f"\n{'='*70}")
    logger.info(f"RESOURCE ALLOCATION RECOMMENDATION (12-month horizon)")
    logger.info(f"{'='*70}")
    logger.info(f"{'Category':25s} {'Slots':>6s} {'Extra Cases':>12s} {'Reduction':>10s} {'%':>6s}")
    logger.info("-" * 70)
    for _, row in results_df[results_df['extra_slots_allocated'] > 0].iterrows():
        logger.info(f"{row['category']:25s} {row['extra_slots_allocated']:>6d} "
                     f"{row['extra_cases_processed']:>12,} "
                     f"{row['backlog_reduction']:>10,} "
                     f"{row['reduction_pct']:>5.1f}%")
    logger.info("-" * 70)
    logger.info(f"{'TOTAL':25s} {total_allocated:>6d} {'':>12s} {total_reduction:>10,}")
    logger.info(f"{'='*70}")
    
    return results_df


def sensitivity_analysis(backlog_stats: pd.DataFrame,
                          budget_range: list = None):
    """
    Run optimizer at multiple budget levels to show diminishing returns.
    
    DS Concept: Sensitivity analysis, marginal returns
    
    Returns:
        DataFrame showing total backlog reduction at each budget level
    """
    if budget_range is None:
        budget_range = [10, 20, 30, 50, 75, 100, 150, 200]
    
    results = []
    for budget in budget_range:
        allocation = optimize_slot_allocation(backlog_stats, total_budget=budget)
        total_reduction = allocation['backlog_reduction'].sum()
        results.append({
            'budget': budget,
            'total_reduction': total_reduction,
            'marginal_reduction': 0,  # filled below
        })
    
    results_df = pd.DataFrame(results)
    results_df['marginal_reduction'] = results_df['total_reduction'].diff()
    
    logger.info("\nSensitivity Analysis:")
    logger.info(f"{'Budget':>8s} {'Total Reduction':>16s} {'Marginal':>10s}")
    for _, row in results_df.iterrows():
        logger.info(f"{row['budget']:>8d} {row['total_reduction']:>16,} "
                     f"{row['marginal_reduction']:>10,.0f}")
    
    return results_df

