"""
JUSTICE-RX: Unit Tests
=======================
Tests for core pipeline components: data loading, feature engineering,
models, optimizer, simulator, and precomputed stats.
"""

import unittest
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


# ============================================================
# Test: Feature Engineering
# ============================================================
class TestFeatureEngineering(unittest.TestCase):
    """Test temporal and congestion feature computation."""

    def test_temporal_features(self):
        from src.feature_engineering.features import add_temporal_features
        df = pd.DataFrame({
            'date_of_filing': pd.to_datetime(['2015-03-15', '2017-07-20', '2018-01-01']),
        })
        result = add_temporal_features(df)
        self.assertIn('filing_year', result.columns)
        self.assertIn('filing_month', result.columns)
        self.assertIn('filing_quarter', result.columns)
        self.assertIn('month_sin', result.columns)
        self.assertIn('month_cos', result.columns)
        self.assertEqual(result.iloc[0]['filing_year'], 2015)
        self.assertEqual(result.iloc[0]['filing_month'], 3)
        self.assertEqual(result.iloc[0]['filing_quarter'], 1)

    def test_cyclical_encoding_range(self):
        from src.feature_engineering.features import add_temporal_features
        df = pd.DataFrame({
            'date_of_filing': pd.date_range('2015-01-01', periods=366, freq='D'),
        })
        result = add_temporal_features(df)
        self.assertTrue((result['month_sin'] >= -1).all() and (result['month_sin'] <= 1).all())
        self.assertTrue((result['month_cos'] >= -1).all() and (result['month_cos'] <= 1).all())

    def test_peak_season_flag(self):
        from src.feature_engineering.features import add_temporal_features
        df = pd.DataFrame({
            'date_of_filing': pd.to_datetime(['2015-01-15', '2015-03-15', '2015-05-15', '2015-07-15']),
        })
        result = add_temporal_features(df)
        # Jan(1), Mar(3), Jul(7) are peak; May(5) is not
        peak_col = 'is_peak_filing_season' if 'is_peak_filing_season' in result.columns else 'is_peak_season'
        self.assertEqual(result.iloc[0][peak_col], 1)  # Jan
        self.assertEqual(result.iloc[1][peak_col], 1)  # Mar
        self.assertEqual(result.iloc[2][peak_col], 0)  # May
        self.assertEqual(result.iloc[3][peak_col], 1)  # Jul


# ============================================================
# Test: Data Ingestion
# ============================================================
class TestDataIngestion(unittest.TestCase):
    """Test data loading and cleaning functions."""

    def test_clean_dates(self):
        from src.ingestion.data_loader import clean_dates
        df = pd.DataFrame({
            'date_of_filing': ['2015-01-10', '2016-06-20', None],
            'date_of_decision': ['2016-01-10', None, None],
        })
        result = clean_dates(df)
        self.assertIn('is_resolved', result.columns)
        self.assertIn('is_pending', result.columns)
        self.assertTrue(result.iloc[0]['is_resolved'])
        self.assertTrue(result.iloc[1]['is_pending'])
        self.assertIn('duration_months', result.columns)
        self.assertGreater(result.iloc[0]['duration_months'], 0)

    def test_create_delay_target(self):
        from src.ingestion.data_loader import create_delay_target
        df = pd.DataFrame({
            'is_resolved': [True, True, True, False],
            'duration_months': [30.0, 10.0, 25.0, None],
        })
        result = create_delay_target(df, threshold_months=24.0)
        self.assertIn('is_delayed', result.columns)
        self.assertEqual(result.iloc[0]['is_delayed'], 1)  # 30 > 24
        self.assertEqual(result.iloc[1]['is_delayed'], 0)  # 10 < 24
        self.assertEqual(result.iloc[2]['is_delayed'], 1)  # 25 > 24
        self.assertTrue(np.isnan(result.iloc[3]['is_delayed']))  # pending

    def test_filter_data(self):
        from src.ingestion.data_loader import filter_data
        df = pd.DataFrame({
            'date_of_filing': pd.to_datetime(['2008-01-01', '2012-06-15', '2020-01-01']),
        })
        result = filter_data(df, min_year=2010, max_year=2018)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]['filing_year'], 2012)


# ============================================================
# Test: Resource Optimizer
# ============================================================
class TestResourceOptimizer(unittest.TestCase):
    """Test LP/IP resource allocation optimizer."""

    def test_basic_allocation(self):
        from src.optimizer.resource_optimizer import optimize_slot_allocation
        backlog = pd.DataFrame([
            {'category': 'civil', 'pending_count': 5000, 'avg_monthly_disposals': 200,
             'predicted_delayed': 2000, 'resolved_count': 12000, 'months_to_clear': 25},
            {'category': 'criminal', 'pending_count': 3000, 'avg_monthly_disposals': 300,
             'predicted_delayed': 800, 'resolved_count': 15000, 'months_to_clear': 10},
        ])
        result = optimize_slot_allocation(backlog, total_budget=20, slots_per_case_month=0.5)
        self.assertIn('extra_slots_allocated', result.columns)
        self.assertIn('backlog_reduction', result.columns)
        total_allocated = result['extra_slots_allocated'].sum()
        self.assertLessEqual(total_allocated, 20)  # budget constraint
        self.assertTrue((result['extra_slots_allocated'] >= 0).all())  # non-negativity

    def test_zero_budget(self):
        from src.optimizer.resource_optimizer import optimize_slot_allocation
        backlog = pd.DataFrame([
            {'category': 'civil', 'pending_count': 5000, 'avg_monthly_disposals': 200,
             'predicted_delayed': 2000, 'resolved_count': 12000, 'months_to_clear': 25},
        ])
        result = optimize_slot_allocation(backlog, total_budget=0)
        self.assertEqual(result['extra_slots_allocated'].sum(), 0)


# ============================================================
# Test: Backlog Simulator
# ============================================================
class TestBacklogSimulator(unittest.TestCase):
    """Test what-if backlog simulation."""

    def test_simulation_runs(self):
        from src.simulator.backlog_simulator import simulate_backlog, compare_scenarios
        backlog = pd.DataFrame([
            {'category': 'civil', 'pending_count': 5000, 'avg_monthly_disposals': 200,
             'predicted_delayed': 2000, 'resolved_count': 12000, 'months_to_clear': 25},
        ])
        allocation = pd.DataFrame([
            {'category': 'civil', 'extra_slots_allocated': 10},
        ])
        scenarios = simulate_backlog(backlog, allocation, months=12, slots_per_case_month=0.5)
        self.assertIn('baseline', scenarios)
        self.assertIn('intervention', scenarios)
        comparison = compare_scenarios(scenarios)
        self.assertIn('baseline_pending', comparison.columns)
        self.assertIn('intervention_pending', comparison.columns)
        self.assertEqual(len(comparison), 12)

    def test_intervention_reduces_backlog(self):
        from src.simulator.backlog_simulator import simulate_backlog, compare_scenarios
        backlog = pd.DataFrame([
            {'category': 'civil', 'pending_count': 10000, 'avg_monthly_disposals': 100,
             'predicted_delayed': 5000, 'resolved_count': 10000, 'months_to_clear': 100},
        ])
        allocation = pd.DataFrame([
            {'category': 'civil', 'extra_slots_allocated': 50},
        ])
        scenarios = simulate_backlog(backlog, allocation, months=12, slots_per_case_month=1.0)
        comparison = compare_scenarios(scenarios)
        # Intervention should result in lower pending than baseline
        final = comparison.iloc[-1]
        self.assertLessEqual(final['intervention_pending'], final['baseline_pending'])


# ============================================================
# Test: Precomputed Court Stats
# ============================================================
class TestPrecomputedStats(unittest.TestCase):
    """Test that precomputed stats files exist and have valid structure."""

    def test_court_hierarchy_exists(self):
        path = PROCESSED_DIR / "court_hierarchy.json"
        self.assertTrue(path.exists(), "court_hierarchy.json not found")
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertIn('states', data)
        self.assertIn('districts', data)
        self.assertIn('courts', data)
        self.assertGreater(len(data['states']), 20)  # India has ~30 states in dataset

    def test_court_stats_parquet(self):
        path = PROCESSED_DIR / "court_stats.parquet"
        self.assertTrue(path.exists(), "court_stats.parquet not found")
        df = pd.read_parquet(path)
        required_cols = ['state_code', 'dist_code', 'court_no', 'total_cases',
                         'resolved_count', 'pending_count', 'delay_rate']
        for col in required_cols:
            self.assertIn(col, df.columns)
        self.assertGreater(len(df), 1000)
        self.assertTrue((df['delay_rate'] >= 0).all() and (df['delay_rate'] <= 1).all())

    def test_court_type_stats_parquet(self):
        path = PROCESSED_DIR / "court_type_stats.parquet"
        self.assertTrue(path.exists(), "court_type_stats.parquet not found")
        df = pd.read_parquet(path)
        self.assertIn('type_name_s', df.columns)
        self.assertIn('pending_count', df.columns)
        self.assertGreater(len(df), 10000)

    def test_court_yearly_stats_parquet(self):
        path = PROCESSED_DIR / "court_yearly_stats.parquet"
        self.assertTrue(path.exists(), "court_yearly_stats.parquet not found")
        df = pd.read_parquet(path)
        self.assertIn('filing_year', df.columns)
        self.assertTrue((df['filing_year'] >= 2010).all() and (df['filing_year'] <= 2018).all())

    def test_type_name_lookup(self):
        path = PROCESSED_DIR / "type_name_lookup.json"
        self.assertTrue(path.exists(), "type_name_lookup.json not found")
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertGreater(len(data), 100)


# ============================================================
# Test: Trained Models
# ============================================================
class TestTrainedModels(unittest.TestCase):
    """Test that trained models load and produce valid predictions."""

    def _make_sample_features(self):
        import joblib
        return pd.DataFrame([{
            'state_code': 1, 'dist_code': 1, 'court_no': 1, 'type_name': 929.0,
            'filing_year': 2017, 'filing_month': 6, 'filing_quarter': 2,
            'filing_day_of_week': 3, 'month_sin': 0.0, 'month_cos': -1.0,
            'dow_sin': 0.975, 'dow_cos': -0.223, 'is_peak_season': 0,
            'court_monthly_filings': 500, 'court_pending_load': 1.5,
            'court_clearance_ratio': 0.85, 'court_total_cases': 5000,
            'court_median_duration': 12.0, 'court_mean_duration': 15.0,
            'cat_median_duration': 10.0, 'cat_mean_duration': 14.0,
            'cat_std_duration': 12.0,
        }]).astype(np.float32)

    def test_lightgbm_loads_and_predicts(self):
        import joblib
        path = MODELS_DIR / 'lightgbm_delay_classifier.pkl'
        if not path.exists():
            self.skipTest("LightGBM model not found")
        model = joblib.load(path)
        X = self._make_sample_features()
        proba = model.predict_proba(X)
        self.assertEqual(proba.shape, (1, 2))
        self.assertTrue(0 <= proba[0][1] <= 1)

    def test_quantile_models_load(self):
        import joblib
        for alpha in [0.05, 0.25, 0.50, 0.75, 0.95]:
            path = MODELS_DIR / f'quantile_q{alpha:.2f}.pkl'
            if not path.exists():
                self.skipTest(f"Quantile model q{alpha:.2f} not found")
            model = joblib.load(path)
            X = self._make_sample_features()
            pred = model.predict(X)
            self.assertEqual(len(pred), 1)

    def test_training_results_valid(self):
        path = REPORTS_DIR / 'training_results.json'
        if not path.exists():
            self.skipTest("training_results.json not found")
        with open(path) as f:
            results = json.load(f)
        self.assertIn('lightgbm', results)
        self.assertIn('roc_auc', results['lightgbm'])
        self.assertGreater(results['lightgbm']['roc_auc'], 0.5)
        self.assertIn('quantile', results)
        self.assertIn('survival', results)


if __name__ == '__main__':
    unittest.main(verbosity=2)
