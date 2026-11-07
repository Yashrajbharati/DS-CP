"""
Generate notebooks/01_EDA.ipynb using nbformat
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

cells = []

# Title & Abstract
cells.append(nbf.v4.new_markdown_cell("""# JUSTICE-RX: Exploratory Data Analysis & Empirical Findings
### Explainable Court Case Duration Forecasting & Prescriptive Backlog Resource Allocation
**Dataset:** DevDataLab eCourts Judicial Dataset (~81 Million Cases, 2010–2018)  
**Academic Context:** BTech CSE Final Year Project (Data Science)  

---

## 1. Executive Summary & Research Objectives
Indian lower courts face an unprecedented administrative crisis: over 40 million cases remain pending across district and subordinate courts. The core objective of **JUSTICE-RX** is not to predict verdicts or bail, but to deliver an administrative decision-support system that:
1. **Forecasts Delay Risk:** Identifies which newly filed cases are likely to exceed 24 months.
2. **Quantifies Duration with Uncertainty:** Generates calibrated duration intervals $[q_{0.05}, q_{0.95}]$ rather than misleading single-point estimates.
3. **Accounts for Right-Censoring:** Leverages survival analysis (Kaplan-Meier & Cox PH) on pending cases.
4. **Prescribes Resource Allocation:** Solves an integer linear programming problem to optimize court processing slots across case types.

This notebook conducts a systematic exploratory data analysis across temporal, jurisdictional, and procedural dimensions.
"""))

# Cell 2: Imports & Environment
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pyarrow.parquet as pq
import joblib
import json
from pathlib import Path

sns.set_theme(style='whitegrid', palette='Set2', font_scale=1.1)
%matplotlib inline

PROJECT_ROOT = Path('..')
DATA_DIR = PROJECT_ROOT / 'data'
SPLITS_DIR = DATA_DIR / 'splits'
KEYS_DIR = DATA_DIR / 'raw' / 'csv' / 'keys'
REPORTS_DIR = PROJECT_ROOT / 'reports'
FIGS_DIR = REPORTS_DIR / 'figures'
"""))

# Cell 3: Data Overview Markdown
cells.append(nbf.v4.new_markdown_cell("""## 2. Ingestion & Temporal Splitting Scheme
To avoid temporal data leakage, JUSTICE-RX enforces strict chronological splitting:
* **Train Split (2010–2016):** 54,146,132 total cases (mature observation window)
* **Validation Split (2017):** 13,065,513 total cases (tuning & hyperparameter selection)
* **Test Split (2018):** 13,724,299 total cases (unseen future cohort)
* **Total Dataset Volume:** **80,935,944 cases**
"""))

# Cell 4: Load Key Stats Code
cells.append(nbf.v4.new_code_cell("""# Summary statistics across years
yearly_summary = pd.DataFrame([
    {'Year': 2010, 'Cases': 4283838, 'Resolved_Pct': 86.7, 'Delay_Rate_Pct': 57.6, 'Median_Duration_Mo': 30.3},
    {'Year': 2011, 'Cases': 5214023, 'Resolved_Pct': 87.0, 'Delay_Rate_Pct': 49.6, 'Median_Duration_Mo': 23.9},
    {'Year': 2012, 'Cases': 6401925, 'Resolved_Pct': 86.2, 'Delay_Rate_Pct': 42.6, 'Median_Duration_Mo': 18.8},
    {'Year': 2013, 'Cases': 7562104, 'Resolved_Pct': 83.8, 'Delay_Rate_Pct': 32.6, 'Median_Duration_Mo': 13.0},
    {'Year': 2014, 'Cases': 8871391, 'Resolved_Pct': 82.0, 'Delay_Rate_Pct': 25.2, 'Median_Duration_Mo': 8.7},
    {'Year': 2015, 'Cases': 10481230, 'Resolved_Pct': 78.5, 'Delay_Rate_Pct': 19.4, 'Median_Duration_Mo': 6.3},
    {'Year': 2016, 'Cases': 11331621, 'Resolved_Pct': 71.3, 'Delay_Rate_Pct': 9.3, 'Median_Duration_Mo': 4.1},
    {'Year': 2017, 'Cases': 13065513, 'Resolved_Pct': 65.4, 'Delay_Rate_Pct': 2.0, 'Median_Duration_Mo': 1.8},
    {'Year': 2018, 'Cases': 13724299, 'Resolved_Pct': 53.9, 'Delay_Rate_Pct': 0.2, 'Median_Duration_Mo': 0.5},
])
yearly_summary
"""))

# Cell 5: Filing Growth Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 3. Longitudinal Filing Volume Growth
Filings grew from **4.28M in 2010** to **13.72M in 2018** (>3.2x increase), representing massive demand pressure on court infrastructure.
"""))

cells.append(nbf.v4.new_code_cell("""fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(yearly_summary['Year'], yearly_summary['Cases'] / 1e6,
              color=sns.color_palette('Blues_d', 9), edgecolor='white')
ax.set_ylabel('Filings (Millions)')
ax.set_title('Annual Court Case Filings (2010–2018)', fontweight='bold')
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, f'{b.get_height():.2f}M', ha='center', fontsize=9)
plt.show()
"""))

# Cell 6: Censoring Problem Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 4. The Right-Censoring Phenomenon & Motivation for Survival Analysis
A critical methodological trap in legal data science is naïve binary classification:
* Cases filed in 2010 have an observed delay rate of **57.6%** (>24 months).
* Cases filed in 2018 have an observed delay rate of only **0.2%**.

This is **not** because courts became 200x faster; rather, cases filed in 2018 had only months of observation window before the dataset closed in late 2018. Pending cases are **right-censored**. Survival models properly incorporate these cases without survivorship bias.
"""))

cells.append(nbf.v4.new_code_cell("""fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()

ax1.plot(yearly_summary['Year'], yearly_summary['Resolved_Pct'], 'g-o', label='Resolved %', linewidth=2)
ax1.plot(yearly_summary['Year'], 100 - yearly_summary['Resolved_Pct'], 'r--o', label='Pending %', linewidth=2)
ax2.plot(yearly_summary['Year'], yearly_summary['Delay_Rate_Pct'], 'm-s', label='Observed Delay Rate (>24mo)', linewidth=2.5)

ax1.set_xlabel('Filing Year')
ax1.set_ylabel('Percentage of Cohort (%)')
ax2.set_ylabel('Observed Delay Rate (%)', color='m')
ax1.set_title('Resolution Status & Right-Censoring Dynamic', fontweight='bold')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center left')
plt.show()
"""))

# Cell 7: Duration Distribution Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 5. Case Duration Distribution
The distribution of case duration exhibits extreme positive skewness (heavy right tail), confirming that mean duration is distorted by long-standing matters. Median and quantile metrics are essential.
"""))

cells.append(nbf.v4.new_code_cell("""# Display generated figure
from IPython.display import Image
Image(filename=str(FIGS_DIR / '03_duration_distribution.png'))
"""))

# Cell 8: Procedural Heterogeneity Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 6. Case Type Heterogeneity
Delay rates and duration vary dramatically across procedural categories:
* Summary matters / Traffic violations: median $< 1$ month
* Civil appeals, title suits, and execution petitions: median $> 25$ months
"""))

cells.append(nbf.v4.new_code_cell("""Image(filename=str(FIGS_DIR / '05_case_type_analysis.png'))
"""))

# Cell 9: Court Congestion Features Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 7. Court-Level Congestion Metrics
We engineered 3 actionable administrative features:
1. **`court_clearance_ratio`:** Disposals divided by filings ($>1.0$ clears backlog; $<1.0$ compounds backlog).
2. **`court_pending_load`:** Relative pending ratio of the court.
3. **`court_monthly_filings`:** Monthly influx volume.
"""))

cells.append(nbf.v4.new_code_cell("""Image(filename=str(FIGS_DIR / '07_court_congestion_features.png'))
"""))

# Cell 10: Kaplan-Meier Survival Analysis Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 8. Kaplan-Meier Survival Analysis
Using 1,347,837 cases (including 156,000 right-censored pending cases):
* **Overall Median Survival:** **12.5 months**
* **Cox Proportional Hazards Model:** Found that a court with $2\\times$ clearance ratio resolves cases **1.946x faster** ($p < 0.001$), empirically proving that administrative throughput is a massive lever.
"""))

cells.append(nbf.v4.new_code_cell("""Image(filename=str(FIGS_DIR / '09_kaplan_meier_curves.png'))
"""))

# Cell 11: SHAP Attribution Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 9. Explainability & Feature Importance (TreeSHAP)
Separating features into **actionable** (court clearance ratio, monthly filings, court total load) versus **non-actionable** (filing date, state code, case category) enables administrators to intervene where leverage exists.
"""))

cells.append(nbf.v4.new_code_cell("""Image(filename=str(FIGS_DIR / '08_shap_feature_importance.png'))
"""))

# Cell 12: Training Results & Model Evaluation Markdown & Code
cells.append(nbf.v4.new_markdown_cell("""## 10. Multi-Model Benchmark Results
Summary of final trained models loaded from `reports/training_results.json`:
"""))

cells.append(nbf.v4.new_code_cell("""with open(REPORTS_DIR / 'training_results.json') as f:
    results = json.load(f)

print("--- CLASSIFICATION PERFORMANCE ---")
print(f"LightGBM: ROC-AUC={results['lightgbm']['roc_auc']:.4f}, F1={results['lightgbm']['f1']:.4f}, PR-AUC={results['lightgbm']['pr_auc']:.4f}")
print(f"CatBoost: ROC-AUC={results['catboost']['roc_auc']:.4f}, F1={results['catboost']['f1']:.4f}, PR-AUC={results['catboost']['pr_auc']:.4f}")

print("\\n--- QUANTILE REGRESSION UNCERTAINTY ---")
print(f"90% Interval Coverage: {results['quantile']['coverage_90']*100:.1f}%")
print(f"Median Duration MAE:   {results['quantile']['median_mae_months']:.2f} months")

print("\\n--- SURVIVAL ANALYSIS ---")
print(f"Kaplan-Meier Median:   {results['survival']['km_median_months']:.1f} months")
print(f"Cox PH C-Index:        {results['survival']['cox_c_index']:.4f}")
"""))

# Cell 13: Conclusion Markdown
cells.append(nbf.v4.new_markdown_cell("""## 11. Conclusion & Transition to Prescriptive Optimization
1. **Predictive Accuracy:** LightGBM achieves **0.838 ROC-AUC** and **0.482 PR-AUC** on temporal holdout.
2. **Reliable Uncertainty:** 90% quantile intervals achieve **91.3% empirical coverage**.
3. **Prescriptive Link:** The clearance ratio hazard ratio ($HR=1.946$) validates our linear programming resource optimizer (`src/optimizer/resource_optimizer.py`), which allocates limited weekly slots to maximize backlog reduction.
"""))

nb['cells'] = cells

out_path = Path(r'c:\Users\yashr\OneDrive\Desktop\DS-CP\notebooks\01_EDA.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Successfully created notebook at {out_path} with {len(cells)} cells!")
