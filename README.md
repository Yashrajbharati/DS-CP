# ⚖️ JUSTICE-RX

> **Explainable Court Case Duration Forecasting & Prescriptive Backlog Resource Allocation**

A decision-support system for Indian court administrators that predicts case delay, explains why,
prescribes optimal resource allocation, and simulates the impact — all in one pipeline.

## 🧬 Pipeline

```
Case Filed → Predict Delay Risk + Duration Range → Explain Why → Prescribe Resource Allocation → Simulate Impact
```

## 📂 Project Structure

```
DS-CP/
├── data/
│   ├── raw/                  # Original DevDataLab downloads
│   │   └── csv/keys/         # Court, state, district, type name mappings
│   ├── processed/            # Cleaned & feature-engineered data
│   │   ├── court_hierarchy.json     # State→District→Court name lookup
│   │   ├── court_stats.parquet      # Per-court aggregate metrics (6,958 courts)
│   │   ├── court_type_stats.parquet # Per court×type metrics (548K rows)
│   │   ├── court_yearly_stats.parquet # Yearly trends per court (59K rows)
│   │   └── type_name_lookup.json    # Case type code→name mapping (7,556 types)
│   └── splits/               # Train/val/test chronological splits
├── notebooks/
│   └── 01_EDA.ipynb          # Exploratory Data Analysis (28 cells)
├── src/
│   ├── ingestion/            # Data loading & cleaning
│   ├── feature_engineering/  # Rolling stats, congestion, temporal features
│   ├── models/
│   │   ├── classifier/       # Delay-risk classification (CatBoost/LightGBM)
│   │   ├── quantile/         # Quantile regression / conformal prediction
│   │   └── survival/         # Cox PH / Weibull survival models
│   ├── explainability/       # SHAP explanations
│   ├── optimizer/            # Resource allocation LP/IP solver (HiGHS)
│   ├── simulator/            # What-if backlog simulation
│   ├── dashboard/            # Streamlit app (8-page dashboard)
│   └── precompute_court_stats.py  # Aggregates 80M+ rows into dashboard data
├── models/                   # Saved trained models (.pkl, .cbm)
├── reports/                  # Generated analysis reports & figures
├── tests/                    # Unit tests (18 tests across 6 test classes)
├── requirements.txt
└── README.md
```

## 🔧 Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## 📦 Dataset

**DevDataLab India Judicial Data** (~80.9 million case records across 32 states)
- Source: India's official eCourts platform via DevDataLab
- Download: https://www.devdatalab.org/judicial
- Coverage: 2010–2018, 32 states, 632 districts, 6,958 courts

## 🚀 Running the Pipeline

### Step 1: Data Ingestion & Feature Engineering
```bash
python src/ingestion/run_pipeline.py
```

### Step 2: Model Training
```bash
python src/models/train_all.py
```

### Step 3: Precompute Dashboard Data
```bash
python src/precompute_court_stats.py
```
This scans all 80M+ rows and generates lightweight aggregated files for instant dashboard loading.

### Step 4: Launch Dashboard
```bash
python -m streamlit run src/dashboard/app.py
```
Then open **http://localhost:8501** in your browser.

### Run Tests
```bash
python -m unittest tests.test_pipeline -v
```

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | Model performance summary, classifier comparison |
| 🏛️ Court Health | Select any of 6,958 courts → backlog metrics, case type breakdown, yearly trends, state comparison |
| 🎯 Case Prediction | Select court + case type → auto-populated features → delay risk + duration range + SHAP explanation |
| 💊 Resource Optimizer | Auto-populated from real court data → LP solver → optimal slot allocation + before/after simulation |
| 📊 Batch Analysis | Upload CSV or use sample data for bulk risk scoring |
| 📈 Survival Curves | Kaplan-Meier curves (overall + by type) + Cox PH hazard ratios |
| 🔍 Explainability | SHAP feature importance, beeswarm plot, individual case waterfall |
| 📋 Court Comparison | Radar chart + metrics table for 2–4 courts side by side |

## 🧠 Data Science Concepts Used

| Concept | Application |
|---------|-------------|
| Classification (CatBoost/LightGBM) | Delay risk prediction (ROC-AUC: 0.838) |
| Quantile Regression / Conformal Prediction | Duration range estimation (91.3% coverage) |
| Survival Analysis (Cox/KM) | Handling pending (censored) cases (C-index: 0.587) |
| Feature Engineering (rolling windows) | Court congestion, clearance ratios |
| Explainable AI (TreeSHAP) | Per-case prediction explanations |
| Constrained Optimization (LP/IP) | Resource allocation via HiGHS solver |
| Simulation / What-if Analysis | Before vs after backlog comparison |
| Streaming Aggregation | Processing 80M+ rows for dashboard precomputation |

## 📈 Model Results

| Model | Metric | Value |
|-------|--------|-------|
| LightGBM | ROC-AUC | 0.8376 |
| LightGBM | F1-Score | 0.4644 |
| LightGBM | Accuracy | 84.1% |
| CatBoost | ROC-AUC | 0.8330 |
| Quantile Regression | 90% Coverage | 91.3% |
| Quantile Regression | Median MAE | 6.3 months |
| Kaplan-Meier | Median Survival | 12.5 months |
| Cox PH | C-Index | 0.587 |

## 📄 Base Paper

Bhatnagar & Huchhanavar (2026), "Hybrid Machine Learning Modelling with Explainability for
Predicting Case Delays and Durations in Indian Lower Courts", Journal of Big Data.

## 👥 Team

Four-member BTech CSE final year project team.
