"""
JUSTICE-RX: What-If Backlog Simulator
=======================================
Simulates the impact of resource allocation changes on court backlog.

Shows "before vs after" so administrators can see expected improvement
BEFORE actually making the change.

Phase 10 of the project roadmap.
DS Concepts: Simulation, what-if analysis, scenario comparison
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def simulate_backlog(backlog_stats: pd.DataFrame,
                      allocation: pd.DataFrame,
                      months: int = 24,
                      slots_per_case_month: float = 0.5):
    """
    Simulate backlog trajectory over time with and without intervention.
    
    DS Concept: Discrete-time simulation
    
    At each month t:
    - New filings arrive (at historical rate)
    - Cases are disposed (at base rate + extra slots rate)
    - Backlog = pending(t-1) + new_filings(t) - disposals(t)
    
    Args:
        backlog_stats: Per-category backlog statistics
        allocation: Optimized slot allocation from resource_optimizer
        months: Simulation horizon
        slots_per_case_month: Cases processed per extra slot per month
    
    Returns:
        Dict with 'baseline' and 'intervention' simulation DataFrames
    """
    # Merge allocation with backlog stats
    merged = backlog_stats.merge(
        allocation[['category', 'extra_slots_allocated']], 
        on='category', how='left'
    )
    merged['extra_slots_allocated'] = merged['extra_slots_allocated'].fillna(0)
    
    # Simulate both scenarios
    scenarios = {}
    
    for scenario in ['baseline', 'intervention']:
        monthly_data = []
        
        for _, row in merged.iterrows():
            cat = row['category']
            pending = row['pending_count']
            base_disposal_rate = row['avg_monthly_disposals']
            
            # Estimate monthly filing rate from resolved count
            filing_rate = base_disposal_rate * 1.05  # Slightly more filings than disposals (backlog growing)
            
            extra_slots = row['extra_slots_allocated'] if scenario == 'intervention' else 0
            extra_disposal_rate = extra_slots * slots_per_case_month
            
            current_pending = pending
            
            for month in range(1, months + 1):
                new_filings = int(filing_rate)
                disposals = int(min(current_pending + new_filings, 
                                     base_disposal_rate + extra_disposal_rate))
                current_pending = max(0, current_pending + new_filings - disposals)
                
                monthly_data.append({
                    'category': cat,
                    'month': month,
                    'scenario': scenario,
                    'pending': current_pending,
                    'new_filings': new_filings,
                    'disposals': disposals,
                })
        
        scenarios[scenario] = pd.DataFrame(monthly_data)
    
    # Aggregate across categories
    for scenario_name in list(scenarios.keys()):
        df = scenarios[scenario_name]
        total = df.groupby('month').agg({
            'pending': 'sum',
            'new_filings': 'sum', 
            'disposals': 'sum'
        }).reset_index()
        total['scenario'] = scenario_name
        scenarios[f'{scenario_name}_total'] = total
    
    # Log comparison
    baseline_final = scenarios['baseline_total'].iloc[-1]['pending']
    intervention_final = scenarios['intervention_total'].iloc[-1]['pending']
    reduction = baseline_final - intervention_final
    
    logger.info(f"\n{'='*55}")
    logger.info(f"SIMULATION RESULTS ({months}-month horizon)")
    logger.info(f"{'='*55}")
    logger.info(f"  Baseline final backlog:      {baseline_final:>12,.0f}")
    logger.info(f"  With intervention:           {intervention_final:>12,.0f}")
    logger.info(f"  Backlog reduction:           {reduction:>12,.0f}")
    logger.info(f"  Reduction percentage:        {reduction/max(baseline_final,1)*100:>11.1f}%")
    logger.info(f"{'='*55}")
    
    return scenarios


def compare_scenarios(scenarios: dict):
    """
    Generate a comparison summary of baseline vs intervention.
    
    Returns a summary DataFrame for dashboard display.
    """
    baseline = scenarios['baseline_total']
    intervention = scenarios['intervention_total']
    
    comparison = baseline[['month', 'pending']].rename(columns={'pending': 'baseline_pending'})
    comparison = comparison.merge(
        intervention[['month', 'pending']].rename(columns={'pending': 'intervention_pending'}),
        on='month'
    )
    comparison['reduction'] = comparison['baseline_pending'] - comparison['intervention_pending']
    comparison['reduction_pct'] = (comparison['reduction'] / 
                                    comparison['baseline_pending'].clip(lower=1) * 100)
    
    return comparison

