"""
JUSTICE-RX: Chronological Data Splitting
=========================================
Implements time-based train/validation/test splitting.

KEY PRINCIPLE: Train on the past, test on the future.
Never randomly shuffle — that leaks future information into training.

Phase 5 of the project roadmap.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_SPLITS = PROJECT_ROOT / "data" / "splits"


def chronological_split(df: pd.DataFrame,
                         filing_col: str = 'date_of_filing',
                         train_end_year: int = None,
                         val_end_year: int = None,
                         test_start_year: int = None) -> tuple:
    """
    Split data chronologically: train on older years, test on recent.
    
    Default split (auto-detected from data):
    - Train: years 1 through (max_year - 2)
    - Validation: year (max_year - 1)
    - Test: year max_year
    
    DS Concepts: Temporal cross-validation, leakage prevention
    
    Args:
        df: DataFrame with filing date column
        train_end_year: Last year to include in training
        val_end_year: Last year for validation
        test_start_year: First year for test
    
    Returns:
        (train_df, val_df, test_df) tuple
    """
    if 'filing_year' not in df.columns:
        df['filing_year'] = df[filing_col].dt.year
    
    years = sorted(df['filing_year'].unique())
    min_year, max_year = years[0], years[-1]
    
    # Auto-detect split boundaries if not provided
    if train_end_year is None:
        train_end_year = max_year - 2
    if val_end_year is None:
        val_end_year = max_year - 1
    if test_start_year is None:
        test_start_year = max_year
    
    # Split
    train_df = df[df['filing_year'] <= train_end_year].copy()
    val_df = df[(df['filing_year'] > train_end_year) & (df['filing_year'] <= val_end_year)].copy()
    test_df = df[df['filing_year'] > val_end_year].copy()
    
    # Log split statistics
    logger.info("=" * 50)
    logger.info("Chronological Split")
    logger.info("=" * 50)
    logger.info(f"Data range: {min_year} - {max_year}")
    logger.info(f"Train : years ≤ {train_end_year} → {len(train_df):>12,} rows ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"Val   : years {train_end_year+1}-{val_end_year} → {len(val_df):>12,} rows ({len(val_df)/len(df)*100:.1f}%)")
    logger.info(f"Test  : years ≥ {test_start_year} → {len(test_df):>12,} rows ({len(test_df)/len(df)*100:.1f}%)")
    
    # Log class balance per split
    for name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        if 'is_delayed' in split_df.columns:
            resolved = split_df[split_df['is_resolved'] == True]
            if len(resolved) > 0:
                delay_rate = resolved['is_delayed'].mean()
                logger.info(f"  {name} delay rate: {delay_rate*100:.1f}% "
                            f"({resolved['is_delayed'].sum():.0f} delayed / {len(resolved):,} resolved)")
            
            pending = split_df[split_df['is_pending'] == True]
            logger.info(f"  {name} pending cases: {len(pending):,} "
                        f"(used as censored observations in survival analysis)")
    
    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame, 
                val_df: pd.DataFrame, 
                test_df: pd.DataFrame,
                output_dir: Path = None) -> None:
    """Save train/val/test splits to parquet files."""
    if output_dir is None:
        output_dir = DATA_SPLITS
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_parquet(output_dir / "train.parquet", index=False)
    val_df.to_parquet(output_dir / "val.parquet", index=False)
    test_df.to_parquet(output_dir / "test.parquet", index=False)
    
    logger.info(f"Splits saved to: {output_dir}")


def load_splits(input_dir: Path = None) -> tuple:
    """Load saved train/val/test splits."""
    if input_dir is None:
        input_dir = DATA_SPLITS
    
    train_df = pd.read_parquet(input_dir / "train.parquet")
    val_df = pd.read_parquet(input_dir / "val.parquet")
    test_df = pd.read_parquet(input_dir / "test.parquet")
    
    logger.info(f"Loaded splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")
    return train_df, val_df, test_df

