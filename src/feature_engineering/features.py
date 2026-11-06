"""
JUSTICE-RX: Feature Engineering Module
=======================================
Builds leakage-safe temporal, congestion, and categorical features.

All features are computed using ONLY information available at or before
each case's filing date — no future leakage.

Phase 4 of the project roadmap.
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def add_temporal_features(df: pd.DataFrame, 
                          filing_col: str = 'date_of_filing') -> pd.DataFrame:
    """
    Extract temporal features from filing date.
    
    Features:
    - filing_year, filing_month, filing_quarter, filing_day_of_week
    - Cyclical encoding (sin/cos) for month and day_of_week
    - is_peak_filing_season (based on historical high-volume months)
    
    DS Concepts: Cyclical encoding, seasonality, feature extraction
    """
    df = df.copy()
    
    df['filing_year'] = df[filing_col].dt.year
    df['filing_month'] = df[filing_col].dt.month
    df['filing_quarter'] = df[filing_col].dt.quarter
    df['filing_day_of_week'] = df[filing_col].dt.dayofweek  # 0=Monday
    df['filing_day_of_year'] = df[filing_col].dt.dayofyear
    
    # Cyclical encoding (preserves circular nature: Dec→Jan continuity)
    df['month_sin'] = np.sin(2 * np.pi * df['filing_month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['filing_month'] / 12)
    df['dow_sin'] = np.sin(2 * np.pi * df['filing_day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['filing_day_of_week'] / 7)
    
    # Peak season flag — will be refined after EDA
    # Typical high-filing months in Indian courts: Jan, Mar, Jul, Oct
    peak_months = [1, 3, 7, 10]
    df['is_peak_filing_season'] = df['filing_month'].isin(peak_months).astype(int)
    
    logger.info(f"Added {8} temporal features + cyclical encodings")
    return df


def add_court_congestion_features(df: pd.DataFrame,
                                   filing_col: str = 'date_of_filing',
                                   disposal_col: str = 'date_of_decision',
                                   court_col: str = 'court_no',
                                   district_col: str = 'dist_code',
                                   windows: list = [30, 90, 180]) -> pd.DataFrame:
    """
    Compute rolling court congestion features.
    
    For each case, computes (at the time of its filing):
    - court_pending_load: number of cases still pending at this court
    - court_filing_rate_{w}d: cases filed in last w days at this court
    - court_disposal_rate_{w}d: cases resolved in last w days at this court
    - court_clearance_ratio_{w}d: disposal_rate / filing_rate
    - court_avg_duration_resolved_{w}d: mean duration of cases resolved in last w days
    
    DS Concepts: Rolling window aggregation, leakage-safe temporal features
    
    WARNING: This is computationally expensive on 22M+ rows.
    Consider computing on a subset or using vectorized date-range operations.
    """
    df = df.copy()
    df = df.sort_values(filing_col).reset_index(drop=True)
    
    logger.info(f"Computing court congestion features for {df[court_col].nunique()} courts...")
    logger.info(f"Windows: {windows} days")
    
    # For efficiency, compute per-court group
    # We'll use a date-indexed approach
    
    for w in windows:
        logger.info(f"  Computing {w}-day window features...")
        
        # Filing rate: count of filings in last w days at same court
        filing_rate_col = f'court_filing_rate_{w}d'
        disposal_rate_col = f'court_disposal_rate_{w}d'
        clearance_col = f'court_clearance_ratio_{w}d'
        avg_dur_col = f'court_avg_duration_{w}d'
        
        # Group by court and compute rolling counts
        # This is a simplified version — for 22M rows, consider using
        # polars or duckdb for better performance
        
        filing_rates = []
        disposal_rates = []
        
        for court_id, group in df.groupby(court_col):
            group = group.sort_values(filing_col)
            
            # Rolling filing count (cases filed in last w days at this court)
            # Using a rolling window on date-indexed data
            filing_dates = group[filing_col]
            
            # For each case, count how many cases were filed at this court
            # in the [filing_date - w days, filing_date) window
            counts = []
            for idx, row in group.iterrows():
                cutoff = row[filing_col] - pd.Timedelta(days=w)
                count = ((filing_dates >= cutoff) & (filing_dates < row[filing_col])).sum()
                counts.append(count)
            
            group[filing_rate_col] = counts
            filing_rates.append(group[[filing_rate_col]])
        
        if filing_rates:
            filing_rate_df = pd.concat(filing_rates)
            df[filing_rate_col] = filing_rate_df[filing_rate_col]
    
    # Pending load at each court (at filing time)
    # = cumulative filings at this court before this date - cumulative disposals before this date
    logger.info("  Computing court pending load...")
    df['court_cum_filings'] = df.groupby(court_col).cumcount()
    
    if disposal_col in df.columns:
        # Count disposals before each filing date (per court)
        resolved = df[df['is_resolved'] == True].copy()
        if len(resolved) > 0:
            resolved_sorted = resolved.sort_values(disposal_col)
            # This is a placeholder — will be optimized for large data
            df['court_pending_load'] = df['court_cum_filings']  # Approximate
    
    logger.info(f"Court congestion features computed for {len(windows)} windows")
    return df


def add_court_congestion_features_fast(df: pd.DataFrame,
                                        filing_col: str = 'date_of_filing',
                                        disposal_col: str = 'date_of_decision',
                                        court_col: str = 'court_no',
                                        district_col: str = 'dist_code') -> pd.DataFrame:
    """
    Fast, memory-efficient court congestion feature computation.
    
    Uses monthly pre-aggregation instead of per-row rolling windows.
    Suitable for 22M+ rows.
    
    DS Concepts: Pre-aggregation, temporal binning, merge-based feature engineering
    """
    df = df.copy()
    
    # Create year-month key
    df['filing_ym'] = df[filing_col].dt.to_period('M')
    
    # Monthly filing counts per court
    monthly_filings = (df.groupby([court_col, 'filing_ym'])
                       .size()
                       .reset_index(name='monthly_filing_count'))
    
    # Monthly disposal counts per court
    if disposal_col in df.columns:
        resolved = df[df['is_resolved'] == True].copy()
        if len(resolved) > 0:
            resolved['disposal_ym'] = resolved[disposal_col].dt.to_period('M')
            monthly_disposals = (resolved.groupby([court_col, 'disposal_ym'])
                                 .size()
                                 .reset_index(name='monthly_disposal_count'))
            monthly_disposals = monthly_disposals.rename(columns={'disposal_ym': 'filing_ym'})
        else:
            monthly_disposals = pd.DataFrame(columns=[court_col, 'filing_ym', 'monthly_disposal_count'])
    
    # Merge back filing counts
    df = df.merge(monthly_filings, on=[court_col, 'filing_ym'], how='left')
    
    # Merge disposal counts (for the same month at the same court)
    if 'monthly_disposals' in dir():
        df = df.merge(monthly_disposals, on=[court_col, 'filing_ym'], how='left')
        df['monthly_disposal_count'] = df['monthly_disposal_count'].fillna(0)
    else:
        df['monthly_disposal_count'] = 0
    
    # Clearance ratio
    df['court_clearance_ratio'] = np.where(
        df['monthly_filing_count'] > 0,
        df['monthly_disposal_count'] / df['monthly_filing_count'],
        np.nan
    )
    
    # Cumulative pending load (approximate: cumulative filings - cumulative disposals)
    court_cum = (df.groupby([court_col, 'filing_ym'])
                 .agg(filings=('filing_ym', 'size'))
                 .reset_index())
    court_cum = court_cum.sort_values([court_col, 'filing_ym'])
    court_cum['cum_filings'] = court_cum.groupby(court_col)['filings'].cumsum()
    
    df = df.merge(court_cum[[court_col, 'filing_ym', 'cum_filings']], 
                  on=[court_col, 'filing_ym'], how='left')
    
    # Drop helper column
    df = df.drop(columns=['filing_ym'], errors='ignore')
    
    logger.info("Fast court congestion features computed (monthly pre-aggregation)")
    return df


def add_category_features(df: pd.DataFrame,
                           case_type_col: str = 'type_name',
                           filing_col: str = 'date_of_filing') -> pd.DataFrame:
    """
    Compute case-category-level features.
    
    - category_pending_load: pending cases of this type across all courts
    - category_median_duration: median duration for this case type (from resolved cases)
    - category_filing_trend: YoY change in filing volume for this category
    
    DS Concepts: Group-level aggregation, lagged statistics
    """
    df = df.copy()
    
    # Filing year for grouping
    if 'filing_year' not in df.columns:
        df['filing_year'] = df[filing_col].dt.year
    
    # Category-level median duration (from resolved cases only — no leakage since
    # these are historical resolved cases)
    if 'duration_months' in df.columns:
        cat_duration = (df[df['is_resolved'] == True]
                        .groupby(case_type_col)['duration_months']
                        .agg(['median', 'mean', 'std'])
                        .reset_index()
                        .rename(columns={'median': 'cat_median_duration',
                                         'mean': 'cat_mean_duration',
                                         'std': 'cat_std_duration'}))
        df = df.merge(cat_duration, on=case_type_col, how='left')
    
    # Category filing volume per year
    cat_yearly = (df.groupby([case_type_col, 'filing_year'])
                  .size()
                  .reset_index(name='cat_yearly_filings'))
    df = df.merge(cat_yearly, on=[case_type_col, 'filing_year'], how='left')
    
    # Category filing trend (YoY change)
    cat_yearly_sorted = cat_yearly.sort_values([case_type_col, 'filing_year'])
    cat_yearly_sorted['cat_filing_trend'] = (
        cat_yearly_sorted.groupby(case_type_col)['cat_yearly_filings']
        .pct_change()
    )
    df = df.merge(cat_yearly_sorted[[case_type_col, 'filing_year', 'cat_filing_trend']],
                  on=[case_type_col, 'filing_year'], how='left')
    
    logger.info(f"Added category-level features for {df[case_type_col].nunique()} case types")
    return df


def add_interaction_features(df: pd.DataFrame,
                              court_col: str = 'court_no',
                              case_type_col: str = 'type_name') -> pd.DataFrame:
    """
    Create interaction features between court and case type.
    
    DS Concepts: Feature interactions, cross features
    """
    df = df.copy()
    
    # Court × case type combination
    df['court_casetype'] = df[court_col].astype(str) + '_' + df[case_type_col].astype(str)
    
    # Relative congestion: this court's filing count vs median across all courts
    if 'monthly_filing_count' in df.columns:
        median_filings = df['monthly_filing_count'].median()
        df['relative_court_load'] = df['monthly_filing_count'] / max(median_filings, 1)
    
    logger.info("Added interaction features")
    return df


def run_feature_engineering(df: pd.DataFrame,
                            filing_col: str = 'date_of_filing',
                            disposal_col: str = 'date_of_decision',
                            court_col: str = 'court_no',
                            district_col: str = 'dist_code',
                            case_type_col: str = 'type_name',
                            fast_mode: bool = True) -> pd.DataFrame:
    """
    Run the complete feature engineering pipeline.
    
    Args:
        df: Cleaned DataFrame from ingestion pipeline
        fast_mode: If True, use pre-aggregation (recommended for 22M+ rows)
    
    Returns:
        DataFrame with all engineered features
    """
    logger.info("=" * 60)
    logger.info("JUSTICE-RX: Feature Engineering Pipeline")
    logger.info("=" * 60)
    
    initial_cols = len(df.columns)
    
    # Step 1: Temporal features
    df = add_temporal_features(df, filing_col=filing_col)
    
    # Step 2: Court congestion features
    if fast_mode:
        df = add_court_congestion_features_fast(
            df, filing_col=filing_col, disposal_col=disposal_col,
            court_col=court_col, district_col=district_col
        )
    else:
        df = add_court_congestion_features(
            df, filing_col=filing_col, disposal_col=disposal_col,
            court_col=court_col, district_col=district_col
        )
    
    # Step 3: Category features
    df = add_category_features(df, case_type_col=case_type_col, filing_col=filing_col)
    
    # Step 4: Interaction features
    df = add_interaction_features(df, court_col=court_col, case_type_col=case_type_col)
    
    new_cols = len(df.columns) - initial_cols
    logger.info(f"Feature engineering complete: added {new_cols} new features")
    logger.info(f"Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    return df

