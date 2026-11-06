"""
JUSTICE-RX: Complete Data Processing Pipeline
==============================================
Phase 2-5: Load, clean, engineer features, split.

Strategy for 80M+ rows:
1. Load all year files, count rows per year
2. Process one year at a time (memory efficient)
3. Build features using pre-aggregation (fast mode)
4. Chronological split: train (2010-2016), val (2017), test (2018)
"""

import pandas as pd
import numpy as np
import os
import gc
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\raw\csv'
CASES_DIR = os.path.join(BASE_DIR, 'cases')
KEYS_DIR = os.path.join(BASE_DIR, 'keys')
PROCESSED_DIR = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\processed'
SPLITS_DIR = r'c:\Users\yashr\OneDrive\Desktop\DS-CP\data\splits'

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(SPLITS_DIR, exist_ok=True)

# ============================================================
# STEP 1: Load key/lookup tables
# ============================================================
def load_keys():
    """Load all lookup/key tables."""
    logger.info("Loading key tables...")
    keys = {}

    # Type name (case category)
    keys['type_name'] = pd.read_csv(os.path.join(KEYS_DIR, 'type_name_key.csv'))
    logger.info(f"  type_name_key: {len(keys['type_name']):,} entries, "
                f"{keys['type_name']['type_name'].nunique()} unique types")

    # State
    keys['state'] = pd.read_csv(os.path.join(KEYS_DIR, 'cases_state_key.csv'))
    logger.info(f"  state_key: {len(keys['state']):,} entries")

    # District
    keys['district'] = pd.read_csv(os.path.join(KEYS_DIR, 'cases_district_key.csv'))
    logger.info(f"  district_key: {len(keys['district']):,} entries")

    # Court
    keys['court'] = pd.read_csv(os.path.join(KEYS_DIR, 'cases_court_key.csv'))
    logger.info(f"  court_key: {len(keys['court']):,} entries")

    # Disposition name (outcome)
    keys['disp'] = pd.read_csv(os.path.join(KEYS_DIR, 'disp_name_key.csv'))
    logger.info(f"  disp_key: {len(keys['disp']):,} entries")

    return keys


# ============================================================
# STEP 2: Load and clean cases for one year
# ============================================================
def load_and_clean_year(year, keys):
    """Load cases_YYYY.csv, merge key tables, clean."""
    filepath = os.path.join(CASES_DIR, f'cases_{year}.csv')
    logger.info(f"\n{'='*50}")
    logger.info(f"Loading cases_{year}.csv...")

    # Load with appropriate dtypes
    df = pd.read_csv(filepath, low_memory=False)
    logger.info(f"  Raw: {len(df):,} rows × {len(df.columns)} columns")

    # Parse dates
    for date_col in ['date_of_filing', 'date_of_decision', 'date_first_list', 'date_last_list', 'date_next_list']:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

    # Case status
    df['is_resolved'] = df['date_of_decision'].notna()
    df['is_pending'] = df['date_of_decision'].isna()

    # Duration (months) for resolved cases
    df['duration_days'] = (df['date_of_decision'] - df['date_of_filing']).dt.days
    df['duration_months'] = df['duration_days'] / 30.44

    # Remove invalid durations
    invalid = (df['duration_days'] < 0) | (df['duration_days'] > 365 * 30)
    df.loc[invalid, ['duration_days', 'duration_months']] = np.nan
    logger.info(f"  Invalid durations removed: {invalid.sum():,}")

    # Time since filing for pending cases
    census_date = pd.Timestamp(f'{year}-12-31')
    df['time_since_filing_months'] = (census_date - df['date_of_filing']).dt.days / 30.44

    # Merge type_name string
    type_key = keys['type_name'][keys['type_name']['year'] == year][['type_name', 'type_name_s']].drop_duplicates('type_name')
    df = df.merge(type_key, on='type_name', how='left')

    # Merge state name
    state_key = keys['state'][keys['state']['year'] == year][['state_code', 'state_name']].drop_duplicates('state_code')
    df = df.merge(state_key, on='state_code', how='left')

    # Merge disposition name
    disp_key = keys['disp'][keys['disp']['year'] == year][['disp_name', 'disp_name_s']].drop_duplicates('disp_name')
    df = df.merge(disp_key, on='disp_name', how='left')

    # Drop rows with missing filing date
    before = len(df)
    df = df.dropna(subset=['date_of_filing'])
    logger.info(f"  After dropping missing filing dates: {len(df):,} (-{before-len(df):,})")

    # Filing year/month
    df['filing_year'] = df['date_of_filing'].dt.year
    df['filing_month'] = df['date_of_filing'].dt.month
    df['filing_quarter'] = df['date_of_filing'].dt.quarter
    df['filing_day_of_week'] = df['date_of_filing'].dt.dayofweek

    # Delay target (24-month threshold)
    df['is_delayed'] = np.where(
        df['is_resolved'],
        (df['duration_months'] > 24).astype(float),
        np.nan
    )

    # Log stats
    resolved = df['is_resolved'].sum()
    pending = df['is_pending'].sum()
    logger.info(f"  Resolved: {resolved:,} ({resolved/len(df)*100:.1f}%)")
    logger.info(f"  Pending: {pending:,} ({pending/len(df)*100:.1f}%)")
    if resolved > 0:
        delay_rate = df.loc[df['is_resolved'], 'is_delayed'].mean()
        median_dur = df.loc[df['is_resolved'], 'duration_months'].median()
        logger.info(f"  Delay rate (>24 mo): {delay_rate*100:.1f}%")
        logger.info(f"  Median duration: {median_dur:.1f} months")

    return df


# ============================================================
# STEP 3: Feature Engineering (fast, per-year pre-aggregation)
# ============================================================
def engineer_features(df):
    """Add engineered features. Fast mode using pre-aggregation."""
    # Cyclical encoding for month
    df['month_sin'] = np.sin(2 * np.pi * df['filing_month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['filing_month'] / 12)
    df['dow_sin'] = np.sin(2 * np.pi * df['filing_day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['filing_day_of_week'] / 7)

    # Peak season flag
    df['is_peak_season'] = df['filing_month'].isin([1, 3, 7, 10]).astype(int)

    # Monthly filing counts per court
    filing_ym = df['date_of_filing'].dt.to_period('M')
    monthly_filings = df.groupby(['court_no', 'dist_code', 'state_code', filing_ym]).size().reset_index(name='court_monthly_filings')
    monthly_filings.columns = ['court_no', 'dist_code', 'state_code', 'filing_period', 'court_monthly_filings']

    df['filing_period'] = filing_ym
    df = df.merge(monthly_filings, on=['court_no', 'dist_code', 'state_code', 'filing_period'], how='left')
    df = df.drop(columns=['filing_period'])

    # Category-level stats (from resolved cases in this year)
    resolved = df[df['is_resolved'] == True]
    if len(resolved) > 0:
        cat_stats = resolved.groupby('type_name')['duration_months'].agg(
            cat_median_duration='median',
            cat_mean_duration='mean',
            cat_std_duration='std'
        ).reset_index()
        df = df.merge(cat_stats, on='type_name', how='left')

    # Court-level stats (from resolved cases)
    if len(resolved) > 0:
        court_stats = resolved.groupby(['court_no', 'dist_code', 'state_code'])['duration_months'].agg(
            court_median_duration='median',
            court_mean_duration='mean'
        ).reset_index()
        df = df.merge(court_stats, on=['court_no', 'dist_code', 'state_code'], how='left')

    # Court pending load (approximate: total cases - resolved for this year)
    court_total = df.groupby(['court_no', 'dist_code', 'state_code']).size().reset_index(name='court_total_cases')
    court_resolved = resolved.groupby(['court_no', 'dist_code', 'state_code']).size().reset_index(name='court_resolved_cases')
    court_load = court_total.merge(court_resolved, on=['court_no', 'dist_code', 'state_code'], how='left')
    court_load['court_resolved_cases'] = court_load['court_resolved_cases'].fillna(0)
    court_load['court_pending_load'] = court_load['court_total_cases'] - court_load['court_resolved_cases']
    court_load['court_clearance_ratio'] = court_load['court_resolved_cases'] / court_load['court_total_cases'].clip(lower=1)

    df = df.merge(court_load[['court_no', 'dist_code', 'state_code',
                               'court_pending_load', 'court_clearance_ratio', 'court_total_cases']],
                  on=['court_no', 'dist_code', 'state_code'], how='left')

    return df


# ============================================================
# STEP 4: Select final columns
# ============================================================
def select_columns(df):
    """Select columns needed for modeling."""
    keep_cols = [
        # ID
        'ddl_case_id', 'year',
        # Geographic
        'state_code', 'dist_code', 'court_no',
        # Case metadata
        'type_name', 'type_name_s', 'disp_name', 'disp_name_s', 'state_name',
        # Dates
        'date_of_filing', 'date_of_decision',
        # Status & target
        'is_resolved', 'is_pending', 'is_delayed',
        'duration_days', 'duration_months',
        'time_since_filing_months',
        # Temporal features
        'filing_year', 'filing_month', 'filing_quarter', 'filing_day_of_week',
        'month_sin', 'month_cos', 'dow_sin', 'dow_cos', 'is_peak_season',
        # Court features
        'court_monthly_filings', 'court_pending_load',
        'court_clearance_ratio', 'court_total_cases',
        'court_median_duration', 'court_mean_duration',
        # Category features
        'cat_median_duration', 'cat_mean_duration', 'cat_std_duration',
    ]
    available = [c for c in keep_cols if c in df.columns]
    return df[available]


# ============================================================
# MAIN PIPELINE
# ============================================================
if __name__ == '__main__':
    start_time = time.time()

    keys = load_keys()

    all_years = []
    for year in range(2010, 2019):
        try:
            df_year = load_and_clean_year(year, keys)
            df_year = engineer_features(df_year)
            df_year = select_columns(df_year)

            # Save individual year (parquet for space efficiency)
            year_path = os.path.join(PROCESSED_DIR, f'cases_{year}.parquet')
            df_year.to_parquet(year_path, index=False)
            logger.info(f"  Saved: {year_path} ({len(df_year):,} rows)")

            all_years.append(len(df_year))

            # Free memory
            del df_year
            gc.collect()

        except Exception as e:
            logger.error(f"  ERROR processing {year}: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    total_cases = sum(all_years)
    elapsed = time.time() - start_time

    logger.info(f"\n{'='*60}")
    logger.info(f"PIPELINE COMPLETE")
    logger.info(f"{'='*60}")
    for i, (year, count) in enumerate(zip(range(2010, 2019), all_years)):
        logger.info(f"  {year}: {count:>12,} cases")
    logger.info(f"  {'TOTAL':>4s}: {total_cases:>12,} cases")
    logger.info(f"  Time: {elapsed/60:.1f} minutes")
    logger.info(f"  Processed files in: {PROCESSED_DIR}")

    # Chronological split
    logger.info(f"\n{'='*60}")
    logger.info(f"CHRONOLOGICAL SPLIT")
    logger.info(f"{'='*60}")
    logger.info(f"  Train: 2010-2016")
    logger.info(f"  Val:   2017")
    logger.info(f"  Test:  2018")

    # Concatenate train years
    train_files = [os.path.join(PROCESSED_DIR, f'cases_{y}.parquet') for y in range(2010, 2017)]
    train_dfs = [pd.read_parquet(f) for f in train_files if os.path.exists(f)]
    if train_dfs:
        train_df = pd.concat(train_dfs, ignore_index=True)
        train_df.to_parquet(os.path.join(SPLITS_DIR, 'train.parquet'), index=False)
        logger.info(f"  Train saved: {len(train_df):,} rows")
        del train_df, train_dfs
        gc.collect()

    # Val = 2017
    val_path = os.path.join(PROCESSED_DIR, 'cases_2017.parquet')
    if os.path.exists(val_path):
        val_df = pd.read_parquet(val_path)
        val_df.to_parquet(os.path.join(SPLITS_DIR, 'val.parquet'), index=False)
        logger.info(f"  Val saved: {len(val_df):,} rows")
        del val_df

    # Test = 2018
    test_path = os.path.join(PROCESSED_DIR, 'cases_2018.parquet')
    if os.path.exists(test_path):
        test_df = pd.read_parquet(test_path)
        test_df.to_parquet(os.path.join(SPLITS_DIR, 'test.parquet'), index=False)
        logger.info(f"  Test saved: {len(test_df):,} rows")
        del test_df

    total_elapsed = time.time() - start_time
    logger.info(f"\nTotal pipeline time: {total_elapsed/60:.1f} minutes")
    logger.info("DONE!")

