"""
JUSTICE-RX: EDA & Visualization Script
========================================
Generates all figures for the project report.
Saves plots to reports/figures/

Run: python notebooks/01_eda_figures.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pyarrow.parquet as pq
import joblib
import json
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='Set2', font_scale=1.1)

PROJECT = Path(r'c:\Users\yashr\OneDrive\Desktop\DS-CP')
SPLITS = PROJECT / 'data' / 'splits'
MODELS = PROJECT / 'models'
REPORTS = PROJECT / 'reports'
KEYS = PROJECT / 'data' / 'raw' / 'csv' / 'keys'
FIGS = REPORTS / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("JUSTICE-RX: EDA & Figure Generation")
print("=" * 60)

# ============================================================
# 1. Load sample data from all splits
# ============================================================
print("\n[1/10] Loading data samples...")

def sample_split(path, n_per_rg=5000, seed=42):
    pf = pq.ParquetFile(path)
    dfs = []
    for i in range(pf.num_row_groups):
        df = pf.read_row_group(i).to_pandas()
        if len(df) > n_per_rg:
            dfs.append(df.sample(n=n_per_rg, random_state=seed))
        else:
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

train = sample_split(SPLITS / 'train.parquet', n_per_rg=5000)
val = sample_split(SPLITS / 'val.parquet', n_per_rg=8000)
test = sample_split(SPLITS / 'test.parquet', n_per_rg=8000)

train['split'] = 'Train (2010-2016)'
val['split'] = 'Val (2017)'
test['split'] = 'Test (2018)'
all_data = pd.concat([train, val, test], ignore_index=True)

# Load key mappings
type_key = pd.read_csv(KEYS / 'type_name_key.csv')
type_map = type_key.drop_duplicates(subset='type_name').set_index('type_name')['type_name_s'].to_dict()

state_key = pd.read_csv(KEYS / 'cases_state_key.csv')
state_map = state_key.drop_duplicates(subset='state_code').set_index('state_code')['state_name'].to_dict()

all_data['type_label'] = all_data['type_name'].map(lambda x: type_map.get(float(x), f'Type {x}') if pd.notna(x) else 'Unknown')
all_data['state_name'] = all_data['state_code'].map(state_map)

print(f"  Total samples: {len(all_data):,} (Train: {len(train):,}, Val: {len(val):,}, Test: {len(test):,})")

# ============================================================
# 2. Cases Filed Per Year
# ============================================================
print("[2/10] Filing volume by year...")

# Use actual counts from the full dataset
yearly_counts = pd.DataFrame({
    'Year': list(range(2010, 2019)),
    'Cases (Millions)': [4.28, 5.21, 6.40, 7.56, 8.87, 10.48, 11.35, 13.07, 13.72]
})

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(yearly_counts['Year'], yearly_counts['Cases (Millions)'],
              color=sns.color_palette('Blues_d', 9), edgecolor='white', linewidth=0.5)
ax.set_xlabel('Year', fontsize=12)
ax.set_ylabel('Cases Filed (Millions)', fontsize=12)
ax.set_title('Cases Filed Per Year in Indian Lower Courts (2010-2018)', fontsize=14, fontweight='bold')
ax.set_xticks(yearly_counts['Year'])
for bar, val in zip(bars, yearly_counts['Cases (Millions)']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
            f'{val:.1f}M', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(FIGS / '01_filing_volume_by_year.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 01_filing_volume_by_year.png")

# ============================================================
# 3. Resolution Status Distribution
# ============================================================
print("[3/10] Resolution status...")

resolved_by_year = all_data.groupby('filing_year').agg(
    resolved=('is_resolved', 'sum'),
    pending=('is_pending', 'sum'),
    total=('is_resolved', 'count')
).reset_index()
resolved_by_year['resolved_pct'] = resolved_by_year['resolved'] / resolved_by_year['total'] * 100
resolved_by_year['pending_pct'] = resolved_by_year['pending'] / resolved_by_year['total'] * 100

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(resolved_by_year['filing_year'], resolved_by_year['resolved_pct'],
       label='Resolved', color='#27ae60', alpha=0.85)
ax.bar(resolved_by_year['filing_year'], resolved_by_year['pending_pct'],
       bottom=resolved_by_year['resolved_pct'],
       label='Pending', color='#e74c3c', alpha=0.85)
ax.set_xlabel('Filing Year')
ax.set_ylabel('Percentage (%)')
ax.set_title('Case Resolution Status by Filing Year', fontsize=14, fontweight='bold')
ax.legend()
ax.set_ylim(0, 105)
plt.tight_layout()
plt.savefig(FIGS / '02_resolution_status_by_year.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 02_resolution_status_by_year.png")

# ============================================================
# 4. Duration Distribution (resolved cases)
# ============================================================
print("[4/10] Duration distribution...")

resolved = all_data[(all_data['is_resolved'] == True) & (all_data['duration_months'].notna())].copy()
resolved['duration_months_clipped'] = resolved['duration_months'].clip(upper=120)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(resolved['duration_months_clipped'], bins=80, color='#3498db', alpha=0.7, edgecolor='white')
axes[0].axvline(resolved['duration_months'].median(), color='red', linestyle='--', label=f'Median: {resolved["duration_months"].median():.1f} mo')
axes[0].axvline(24, color='orange', linestyle='--', label='Delay Threshold (24 mo)')
axes[0].set_xlabel('Duration (months)')
axes[0].set_ylabel('Count')
axes[0].set_title('Distribution of Case Duration')
axes[0].legend(fontsize=9)

# Box plot by split
bp_data = resolved[resolved['duration_months'] <= 120]
axes[1].boxplot([bp_data[bp_data['split'] == s]['duration_months'].values
                 for s in ['Train (2010-2016)', 'Val (2017)', 'Test (2018)']],
                tick_labels=['Train\n(2010-2016)', 'Val\n(2017)', 'Test\n(2018)'],
                patch_artist=True,
                boxprops=dict(facecolor='#3498db', alpha=0.6))
axes[1].axhline(24, color='orange', linestyle='--', alpha=0.7, label='Delay Threshold')
axes[1].set_ylabel('Duration (months)')
axes[1].set_title('Duration Distribution by Split')
axes[1].legend(fontsize=9)

plt.suptitle('Case Duration Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGS / '03_duration_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 03_duration_distribution.png")

# ============================================================
# 5. Delay Rate by Year
# ============================================================
print("[5/10] Delay rate by year...")

delay_by_year = resolved.groupby('filing_year').agg(
    delay_rate=('is_delayed', 'mean'),
    count=('is_delayed', 'count')
).reset_index()

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()

bars = ax1.bar(delay_by_year['filing_year'], delay_by_year['delay_rate'] * 100,
               color='#e74c3c', alpha=0.7, label='Delay Rate (%)')
ax2.plot(delay_by_year['filing_year'], delay_by_year['count'], 'o-',
         color='#2c3e50', linewidth=2, label='Case Count')

ax1.set_xlabel('Filing Year')
ax1.set_ylabel('Delay Rate (%)', color='#e74c3c')
ax2.set_ylabel('Number of Resolved Cases', color='#2c3e50')
ax1.set_title('Delay Rate by Filing Year\n(Cases exceeding 24 months to resolution)',
              fontsize=14, fontweight='bold')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.tight_layout()
plt.savefig(FIGS / '04_delay_rate_by_year.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 04_delay_rate_by_year.png")

# ============================================================
# 6. Top Case Types
# ============================================================
print("[6/10] Top case types...")

type_stats = resolved.groupby('type_label').agg(
    count=('is_delayed', 'count'),
    delay_rate=('is_delayed', 'mean'),
    median_duration=('duration_months', 'median')
).reset_index()
type_stats = type_stats[type_stats['count'] >= 100].sort_values('count', ascending=False).head(15)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Count
axes[0].barh(type_stats['type_label'], type_stats['count'],
             color='#3498db', alpha=0.8)
axes[0].set_xlabel('Number of Cases (sampled)')
axes[0].set_title('Most Common Case Types')
axes[0].invert_yaxis()

# Delay rate
type_stats_sorted = type_stats.sort_values('delay_rate', ascending=True)
colors = ['#e74c3c' if dr > 0.3 else '#f39c12' if dr > 0.15 else '#27ae60'
          for dr in type_stats_sorted['delay_rate']]
axes[1].barh(type_stats_sorted['type_label'], type_stats_sorted['delay_rate'] * 100,
             color=colors, alpha=0.85)
axes[1].set_xlabel('Delay Rate (%)')
axes[1].set_title('Delay Rate by Case Type')
axes[1].axvline(24, color='gray', linestyle=':', alpha=0.5)

plt.suptitle('Case Type Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGS / '05_case_type_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 05_case_type_analysis.png")

# ============================================================
# 7. Seasonal Filing Patterns
# ============================================================
print("[7/10] Seasonal patterns...")

monthly = all_data.groupby(['filing_year', 'filing_month']).size().reset_index(name='count')
monthly_avg = monthly.groupby('filing_month')['count'].mean().reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(monthly_avg['filing_month'], monthly_avg['count'],
            color=sns.color_palette('coolwarm', 12), edgecolor='white')
axes[0].set_xlabel('Month')
axes[0].set_ylabel('Avg Cases Filed (sampled)')
axes[0].set_title('Monthly Filing Volume')
axes[0].set_xticks(range(1, 13))
axes[0].set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                          'Jul','Aug','Sep','Oct','Nov','Dec'], rotation=45)

# Day of week
dow_labels = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
dow_counts = all_data.groupby('filing_day_of_week').size().reset_index(name='count')
axes[1].bar(dow_counts['filing_day_of_week'], dow_counts['count'],
            color=sns.color_palette('viridis', 7))
axes[1].set_xlabel('Day of Week')
axes[1].set_ylabel('Cases Filed (sampled)')
axes[1].set_title('Filing Volume by Day of Week')
axes[1].set_xticks(range(7))
axes[1].set_xticklabels(dow_labels)

plt.suptitle('Temporal Filing Patterns', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGS / '06_seasonal_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 06_seasonal_patterns.png")

# ============================================================
# 8. Court Congestion Features
# ============================================================
print("[8/10] Court congestion features...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Court clearance ratio
resolved['cr_clipped'] = resolved['court_clearance_ratio'].clip(upper=3)
axes[0, 0].hist(resolved['cr_clipped'].dropna(), bins=50, color='#27ae60', alpha=0.7, edgecolor='white')
axes[0, 0].axvline(1.0, color='red', linestyle='--', label='Balanced (ratio=1)')
axes[0, 0].set_xlabel('Court Clearance Ratio')
axes[0, 0].set_ylabel('Count')
axes[0, 0].set_title('Court Clearance Ratio Distribution')
axes[0, 0].legend()

# Clearance ratio vs delay rate
cr_bins = pd.cut(resolved['court_clearance_ratio'].clip(upper=3), bins=10)
cr_delay = resolved.groupby(cr_bins, observed=True)['is_delayed'].mean()
axes[0, 1].bar(range(len(cr_delay)), cr_delay.values * 100,
               color='#e74c3c', alpha=0.7, edgecolor='white')
axes[0, 1].set_xlabel('Court Clearance Ratio (binned)')
axes[0, 1].set_ylabel('Delay Rate (%)')
axes[0, 1].set_title('Delay Rate vs Court Clearance Ratio')
axes[0, 1].set_xticks(range(len(cr_delay)))
axes[0, 1].set_xticklabels([f'{x.left:.1f}-{x.right:.1f}' for x in cr_delay.index], rotation=45, fontsize=8)

# Court pending load
resolved['cpl_clipped'] = resolved['court_pending_load'].clip(upper=5)
axes[1, 0].hist(resolved['cpl_clipped'].dropna(), bins=50, color='#f39c12', alpha=0.7, edgecolor='white')
axes[1, 0].set_xlabel('Court Pending Load')
axes[1, 0].set_ylabel('Count')
axes[1, 0].set_title('Court Pending Load Distribution')

# Monthly filings
resolved['cmf_clipped'] = resolved['court_monthly_filings'].clip(upper=2000)
axes[1, 1].hist(resolved['cmf_clipped'].dropna(), bins=50, color='#9b59b6', alpha=0.7, edgecolor='white')
axes[1, 1].set_xlabel('Court Monthly Filings')
axes[1, 1].set_ylabel('Count')
axes[1, 1].set_title('Court Monthly Filing Volume Distribution')

plt.suptitle('Court Congestion Feature Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGS / '07_court_congestion_features.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 07_court_congestion_features.png")

# ============================================================
# 9. SHAP Feature Importance
# ============================================================
print("[9/10] SHAP feature importance...")

shap_imp = pd.read_csv(REPORTS / 'shap_feature_importance.csv')

ACTIONABLE = {'court_monthly_filings', 'court_pending_load', 'court_clearance_ratio', 'court_total_cases'}
shap_imp['Category'] = shap_imp['feature'].apply(lambda f: '⚡ Actionable' if f in ACTIONABLE else '🔒 Non-Actionable')

fig, ax = plt.subplots(figsize=(10, 7))
top15 = shap_imp.head(15).sort_values('mean_abs_shap', ascending=True)
colors = ['#27ae60' if f in ACTIONABLE else '#3498db' for f in top15['feature']]
bars = ax.barh(top15['feature'], top15['mean_abs_shap'], color=colors, alpha=0.85, edgecolor='white')
ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
ax.set_title('Global Feature Importance (TreeSHAP)\nGreen = Actionable | Blue = Non-Actionable',
             fontsize=14, fontweight='bold')
for bar, val in zip(bars, top15['mean_abs_shap']):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(FIGS / '08_shap_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 08_shap_feature_importance.png")

# ============================================================
# 10. Kaplan-Meier Survival Curves
# ============================================================
print("[10/10] Kaplan-Meier survival curves...")

km_overall = joblib.load(MODELS / 'kaplan_meier_overall.pkl')
km_by_type = joblib.load(MODELS / 'kaplan_meier_by_type.pkl')

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Overall
sf = km_overall.survival_function_
axes[0].plot(sf.index, sf.iloc[:, 0], linewidth=2, color='#2c3e50')
ci = km_overall.confidence_interval_survival_function_
if ci.shape[1] >= 2:
    axes[0].fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.15, color='#2c3e50')
axes[0].axhline(0.5, color='red', linestyle='--', alpha=0.6)
axes[0].axvline(km_overall.median_survival_time_, color='red', linestyle=':', alpha=0.6,
               label=f'Median = {km_overall.median_survival_time_:.1f} months')
axes[0].set_xlabel('Months Since Filing')
axes[0].set_ylabel('Survival Probability (Still Pending)')
axes[0].set_title('Overall Kaplan-Meier Curve')
axes[0].set_xlim(0, 60)
axes[0].legend()

# By type
colors = sns.color_palette('Set2', len(km_by_type))
for i, (code, km) in enumerate(km_by_type.items()):
    sf = km.survival_function_
    label = type_map.get(float(code), f'Type {code}')
    if len(label) > 25:
        label = label[:25] + '...'
    med = km.median_survival_time_
    axes[1].plot(sf.index, sf.iloc[:, 0], linewidth=2, color=colors[i],
               label=f'{label} ({med:.0f}mo)')

axes[1].axhline(0.5, color='gray', linestyle='--', alpha=0.4)
axes[1].set_xlabel('Months Since Filing')
axes[1].set_ylabel('Survival Probability')
axes[1].set_title('KM Curves by Case Type (Top 8)')
axes[1].set_xlim(0, 60)
axes[1].legend(fontsize=7, loc='upper right')

plt.suptitle('Survival Analysis: Time to Case Resolution', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGS / '09_kaplan_meier_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 09_kaplan_meier_curves.png")

# ============================================================
# 11. Feature Correlation Heatmap
# ============================================================
print("[BONUS] Feature correlation heatmap...")

feature_cols = [
    'state_code', 'dist_code', 'court_no', 'type_name',
    'filing_year', 'filing_month', 'filing_quarter',
    'court_monthly_filings', 'court_pending_load', 'court_clearance_ratio',
    'court_total_cases', 'court_median_duration', 'court_mean_duration',
    'cat_median_duration', 'cat_mean_duration', 'cat_std_duration'
]
corr = resolved[feature_cols].corr()

fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax,
            annot_kws={'size': 7})
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGS / '10_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 10_correlation_heatmap.png")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print(f"ALL FIGURES SAVED TO: {FIGS}")
figures = sorted(FIGS.glob('*.png'))
for f in figures:
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name} ({size_kb:.0f} KB)")
print(f"\nTotal: {len(figures)} figures generated!")
print("=" * 60)

