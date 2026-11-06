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
│   ├── processed/            # Cleaned & feature-engineered data
│   └── splits/               # Train/val/test chronological splits
├── notebooks/                # EDA & experiment notebooks
├── src/
│   ├── ingestion/            # Data loading & cleaning
│   ├── feature_engineering/  # Rolling stats, congestion, temporal features
│   ├── models/
│   │   ├── classifier/       # Delay-risk classification (CatBoost/LightGBM)
│   │   ├── quantile/         # Quantile regression / conformal prediction
│   │   └── survival/         # Cox PH / Weibull survival models
│   ├── explainability/       # SHAP explanations
│   ├── optimizer/            # Resource allocation LP/IP solver
│   ├── simulator/            # What-if backlog simulation
│   └── dashboard/            # Streamlit app
├── models/                   # Saved trained models (.pkl, .cbm)
├── reports/                  # Generated analysis reports
├── tests/                    # Unit tests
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

**DevDataLab India Judicial Data** (~22.4 million case records)
- Source: India's official eCourts platform via Zenodo
- Download: https://www.devdatalab.org/judicial

## 🧠 Data Science Concepts Used

| Concept | Application |
|---------|-------------|
| Classification (CatBoost/LightGBM) | Delay risk prediction |
| Quantile Regression / Conformal Prediction | Duration range estimation |
| Survival Analysis (Cox/Weibull) | Handling pending (censored) cases |
| Feature Engineering (rolling windows) | Court congestion, clearance ratios |
| Explainable AI (TreeSHAP) | Per-case prediction explanations |
| Constrained Optimization (LP/IP) | Resource allocation |
| Simulation / What-if Analysis | Before vs after backlog comparison |

## 📄 Base Paper

Bhatnagar & Huchhanavar (2026), "Hybrid Machine Learning Modelling with Explainability for
Predicting Case Delays and Durations in Indian Lower Courts", Journal of Big Data.

## 👥 Team

Four-member BTech CSE final year project team.

