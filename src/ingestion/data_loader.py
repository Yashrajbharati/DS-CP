"""
JUSTICE-RX: Data Ingestion & Cleaning Module
=============================================
Handles loading, cleaning, and standardizing the DevDataLab eCourts
judicial dataset (~81 million district court cases, 2010-2018).

Phase 2 of the project roadmap.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_SPLITS = PROJECT_ROOT / "data" / "splits"


def load_raw_data(file_path: str = None, sample_frac: float = None, nrows: int = None) -> pd.DataFrame:
    """
    Load the raw eCourts judicial dataset.
    
    Supports CSV, Stata (.dta), and Parquet formats.
    Use sample_frac or nrows for development/testing on smaller subsets.
    
    Args:
        file_path: Path to the raw data file. If None, auto-detects in data/raw/.
        sample_frac: Fraction of data to sample (0.0-1.0). For development.
        nrows: Number of rows to load. For quick testing.
    
    Returns:
        pd.DataFrame with raw case records.
    """
    if file_path is None:
        # Auto-detect data files in data/raw/
        raw_files = list(DATA_RAW.glob("*cases*"))
        if not raw_files:
            raw_files = list(DATA_RAW.glob("*.csv")) + list(DATA_RAW.glob("*.dta")) + list(DATA_RAW.glob("*.parquet"))
        if not raw_files:
            raise FileNotFoundError(
                f"No data files found in {DATA_RAW}. "
                f"Download the dataset from: https://www.dropbox.com/sh/hkcde3z2l1h9mq1/AADRe-BuBQ92ozAJiG7YERdCa?dl=0"
            )
        file_path = raw_files[0]
        logger.info(f"Auto-detected data file: {file_path}")
    
    file_path = Path(file_path)
    logger.info(f"Loading data from: {file_path}")
    
    if file_path.suffix == '.csv':
        df = pd.read_csv(file_path, nrows=nrows, low_memory=False)
    elif file_path.suffix == '.dta':
        df = pd.read_stata(file_path)
        if nrows:
            df = df.head(nrows)
    elif file_path.suffix in ['.parquet', '.pq']:
        df = pd.read_parquet(file_path)
        if nrows:
            df = df.head(nrows)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    if sample_frac and sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)
        logger.info(f"Sampled {sample_frac*100:.1f}% → {len(df):,} rows")
    
    logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def profile_data(df: pd.DataFrame) -> dict:
    """
    Generate a data quality profile report.
    
    Returns a dictionary with profiling statistics:
    - row_count, column_count
    - missing_rates per column
    - dtypes
    - unique_counts for categorical columns
    - resolved vs pending case breakdown
    """
    profile = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_rates": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
    }
    
    # Unique value counts for likely categorical columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    profile["unique_counts"] = {col: df[col].nunique() for col in cat_cols}
    
    logger.info(f"Data Profile: {profile['row_count']:,} rows, {profile['column_count']} columns")
    logger.info(f"Missing rates:\n{pd.Series(profile['missing_rates']).to_string()}")
    
    return profile


def clean_dates(df: pd.DataFrame, 
                filing_col: str = 'date_of_filing',
                disposal_col: str = 'date_of_decision') -> pd.DataFrame:
    """
    Parse and validate date columns. Compute case duration.
    
    Args:
        df: Raw dataframe
        filing_col: Name of the filing date column
        disposal_col: Name of the disposal/decision date column
    
    Returns:
        DataFrame with parsed dates and computed duration columns.
    """
    df = df.copy()
    
    # Parse dates
    for col in [filing_col, disposal_col]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            invalid_count = df[col].isna().sum()
            logger.info(f"Parsed '{col}': {invalid_count:,} unparseable values set to NaT")
    
    # Determine case status
    if disposal_col in df.columns:
        df['is_resolved'] = df[disposal_col].notna()
        df['is_pending'] = df[disposal_col].isna()
        resolved_count = df['is_resolved'].sum()
        pending_count = df['is_pending'].sum()
        logger.info(f"Case status: {resolved_count:,} resolved ({resolved_count/len(df)*100:.1f}%), "
                     f"{pending_count:,} pending ({pending_count/len(df)*100:.1f}%)")
    
    # Compute duration in months (for resolved cases)
    if filing_col in df.columns and disposal_col in df.columns:
        df['duration_days'] = (df[disposal_col] - df[filing_col]).dt.days
        df['duration_months'] = df['duration_days'] / 30.44  # avg days per month
        
        # Flag invalid durations
        invalid_duration = (df['duration_days'] < 0) | (df['duration_days'] > 365 * 30)
        if invalid_duration.any():
            logger.warning(f"Found {invalid_duration.sum():,} cases with invalid duration (negative or >30 years). Setting to NaN.")
            df.loc[invalid_duration, ['duration_days', 'duration_months']] = np.nan
    
    # Compute time-since-filing for pending cases (censored observation)
    if filing_col in df.columns:
        census_date = df[filing_col].max()  # Use latest filing date as census
        df['time_since_filing_days'] = (census_date - df[filing_col]).dt.days
        df['time_since_filing_months'] = df['time_since_filing_days'] / 30.44
    
    return df


def clean_categoricals(df: pd.DataFrame,
                       case_type_col: str = 'type_name',
                       court_col: str = 'court_no',
                       district_col: str = 'dist_code',
                       state_col: str = 'state_code') -> pd.DataFrame:
    """
    Standardize categorical columns.
    
    - Strip whitespace and standardize case
    - Map codes to readable names where possible
    """
    df = df.copy()
    
    # Clean string columns
    str_cols = df.select_dtypes(include='object').columns
    for col in str_cols:
        df[col] = df[col].str.strip().str.lower()
    
    logger.info(f"Cleaned {len(str_cols)} string columns")
    
    # Log unique counts for key categoricals
    for col in [case_type_col, court_col, district_col, state_col]:
        if col in df.columns:
            logger.info(f"  {col}: {df[col].nunique():,} unique values")
    
    return df


def filter_data(df: pd.DataFrame, 
                filing_col: str = 'date_of_filing',
                min_year: int = 2010, 
                max_year: int = 2018) -> pd.DataFrame:
    """
    Apply quality filters:
    - Remove rows with missing filing date
    - Filter to valid year range
    - Remove cases with clearly invalid data
    
    Returns filtered DataFrame and logs filtering statistics.
    """
    initial_count = len(df)
    df = df.copy()
    
    # Remove missing filing dates
    if filing_col in df.columns:
        df = df.dropna(subset=[filing_col])
        logger.info(f"After dropping missing {filing_col}: {len(df):,} rows (-{initial_count - len(df):,})")
    
    # Filter year range
    if filing_col in df.columns:
        df['filing_year'] = df[filing_col].dt.year
        df = df[(df['filing_year'] >= min_year) & (df['filing_year'] <= max_year)]
        logger.info(f"After filtering to {min_year}-{max_year}: {len(df):,} rows")
    
    # Remove invalid durations (if computed)
    if 'duration_days' in df.columns:
        before = len(df)
        df = df[df['duration_days'].isna() | (df['duration_days'] >= 0)]
        logger.info(f"After removing negative durations: {len(df):,} rows (-{before - len(df):,})")
    
    logger.info(f"Final: {len(df):,} rows retained from {initial_count:,} ({len(df)/initial_count*100:.1f}%)")
    return df


def create_delay_target(df: pd.DataFrame, 
                        threshold_months: float = 24.0) -> pd.DataFrame:
    """
    Create the binary classification target variable.
    
    is_delayed = 1 if case duration > threshold_months, else 0.
    Only defined for resolved cases (pending cases have NaN target).
    
    Args:
        df: DataFrame with 'duration_months' and 'is_resolved' columns
        threshold_months: Delay threshold in months (default: 24)
    
    Returns:
        DataFrame with 'is_delayed' column added.
    """
    df = df.copy()
    
    df['delay_threshold_months'] = threshold_months
    df['is_delayed'] = np.where(
        df['is_resolved'],
        (df['duration_months'] > threshold_months).astype(int),
        np.nan  # Unknown for pending cases
    )
    
    if df['is_resolved'].any():
        delayed = df.loc[df['is_resolved'], 'is_delayed']
        logger.info(f"Delay target (threshold={threshold_months} months): "
                     f"{delayed.sum():.0f} delayed ({delayed.mean()*100:.1f}%), "
                     f"{(1-delayed).sum():.0f} not delayed ({(1-delayed.mean())*100:.1f}%)")
    
    return df


def run_full_pipeline(file_path: str = None, 
                      sample_frac: float = None,
                      nrows: int = None,
                      delay_threshold: float = 24.0,
                      save: bool = True) -> pd.DataFrame:
    """
    Run the complete data ingestion and cleaning pipeline.
    
    Phase 2 end-to-end: Load → Profile → Clean dates → Clean categoricals 
    → Filter → Create target → Save.
    
    Args:
        file_path: Path to raw data file
        sample_frac: Sample fraction for development
        nrows: Number of rows for quick testing
        delay_threshold: Months threshold for delay classification
        save: Whether to save processed data to data/processed/
    
    Returns:
        Cleaned and processed DataFrame
    """
    logger.info("=" * 60)
    logger.info("JUSTICE-RX: Data Ingestion Pipeline")
    logger.info("=" * 60)
    
    # Step 1: Load
    df = load_raw_data(file_path, sample_frac=sample_frac, nrows=nrows)
    
    # Step 2: Profile
    profile = profile_data(df)
    
    # Step 3: Clean dates & compute duration
    df = clean_dates(df)
    
    # Step 4: Clean categoricals
    df = clean_categoricals(df)
    
    # Step 5: Filter
    df = filter_data(df)
    
    # Step 6: Create delay target
    df = create_delay_target(df, threshold_months=delay_threshold)
    
    # Step 7: Save
    if save:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        output_path = DATA_PROCESSED / "cases_cleaned.parquet"
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved processed data to: {output_path}")
    
    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info(f"Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    logger.info("=" * 60)
    
    return df


if __name__ == "__main__":
    # Run with a small sample for testing
    df = run_full_pipeline(sample_frac=0.01)
    print(df.head())
    print(df.info())

