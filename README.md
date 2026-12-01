# ⚖️ JUSTICE-RX

> **Explainable Court Case Duration Forecasting & Prescriptive Backlog Resource Allocation**

A decision-support system for Indian court administrators that predicts case delay, explains why,
prescribes optimal resource allocation, and simulates the impact — all in one pipeline.

## 🧬 Pipeline

```
Case Filed → Upload PDF / Manual Entry → Predict Delay Risk + Duration Range
→ Explain Why → Configure Resources → Approve Allocation → Track Calendar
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
│   ├── local/                # Runtime databases (not in Git)
│   │   └── justice_rx.sqlite3       # Case filings, resources, bookings
│   └── splits/               # Train/val/test chronological splits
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
│   ├── dashboard/            # Streamlit app (operational + technical views)
│   ├── case_store.py         # SQLite-backed case registration & retrieval
│   ├── pdf_extractor.py      # PDF text extraction & field parsing
│   ├── prediction.py         # Shared prediction function (classifier + quantile)
│   ├── resource_store.py     # Court resources, availability, bookings
│   ├── case_planner.py       # Case-level scheduling & allocation
│   └── precompute_court_stats.py  # Aggregates 80M+ rows into dashboard data
├── models/                   # Saved trained models (.pkl, .cbm)
├── reports/                  # Generated analysis reports & figures
├── tests/                    # Unit tests (46 tests across 11 test classes)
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

> **Note**: The historical dataset covers courts active during 2010–2018. It does not
> represent every currently operating Indian court. Courts not in this directory can
> still be used for intake and scheduling, but will not have historical forecasts.

## 🚀 Running

### Full Pipeline (requires raw data download)
```bash
python src/ingestion/run_pipeline.py          # Step 1: Data ingestion
python src/models/train_all.py                # Step 2: Model training
python src/precompute_court_stats.py          # Step 3: Precompute dashboard data
```

### Launch Dashboard (after precomputed data exists)
```bash
python -m streamlit run src/dashboard/app.py
```
Then open **http://localhost:8501** in your browser.

### Run Tests
```bash
python -m pytest tests/ -v
```
Runs 46 tests covering the pipeline, models, PDF extraction, case store,
resource store, prediction, and case planner.

## 📊 Dashboard

### Operational Pages

| Page | Purpose |
|------|---------|
| 🏠 **Overview** | Today's focus: recent cases, weekly capacity, pending actions, quick "Upload New Case" button |
| 📋 **Cases** | Upload a PDF filing (text extraction + field review) or enter manually. View case list, open case detail with forecast |
| 🏗️ **Resources** | Add courtrooms, staff, hearing sessions. Set weekly availability, block periods, view bookings |
| 📅 **Plans** | Propose and approve specific resource allocations for each case. Tracks stage (registered → scrutinized → heard) |

### Technical Pages (in sidebar expander)

| Page | Description |
|------|-------------|
| 📈 Model Metrics | Model performance summary, classifier comparison |
| 🏛️ Court Health | Select any of 6,958 courts → backlog metrics, case type breakdown, yearly trends |
| 🎯 Case Prediction | Court + case type → auto-populated features → delay risk + duration + SHAP |
| 💊 Resource Optimizer | Aggregate LP/IP optimization → slot allocation + before/after simulation |
| 📊 Batch Analysis | Bulk CSV scoring or validation-set sample |
| 📈 Survival Curves | Kaplan-Meier (overall + by type) + Cox PH hazard ratios |
| 🔍 Explainability | SHAP importance, beeswarm plot, individual waterfall |
| 📋 Court Comparison | Radar chart + metrics for 2–4 courts side by side |

## 📤 PDF Upload Behavior

- Accepts PDF files up to 20 MB, up to 200 pages.
- Extracts embedded text page by page using **pypdf**.
- Identifies pages needing OCR (< 30 characters extracted).
- The uploader tries English Tesseract OCR on scanned pages when available. On Windows it can also use the built-in OCR engine with an installed recognition language.
- If OCR is unavailable, the UI explains this and allows manual field completion.
- Parses: CNR, filing reference, filing date, case type, court name from text.
- Shows extracted fields alongside source excerpts for review.
- Administrator corrects fields and confirms before saving — upload never auto-creates a case.
- Invalid, encrypted, empty, and excessively large PDFs are rejected with clear messages.

## 🏗️ Resource & Scheduling Setup

1. Select Civil Court Pune or District and Sessions Court Pune.
2. In Resources, set the available clerks, courtrooms and hearing sessions. Review their weekly hours.
3. In Cases, upload a filing PDF, verify the extracted fields and register the case.
4. Read the forecast and the comparison with resolved historical filings at the same court and with the same type code.
5. Review the proposed next task under the forecast or open Plans for the whole queue. Clerks handle 30-minute scrutiny slots. A 60-minute hearing requires both a courtroom and a hearing session.
6. Change capacity while bookings are proposed to compare old and revised task times. Confirm a booking to reserve resources.
7. Use **Complete task** after the scheduled task ends. Use **Mark case as completed** to record disposal and release unused reservations. **Solved Cases** contains the original forecast, elapsed days and booking history.

The planner considers ready cases in queue-entry order over the next 30 days. Schedule changes quantify waiting time for the next task. The disposal estimate comes from the historical forecasting model.


## ⚠️ Historical Feature Leakage Notice

Court and case-type duration aggregates (e.g., `court_mean_duration`, `cat_mean_duration`)
are precomputed from the full 2010–2018 dataset and may include outcomes that were unavailable
at the actual filing date. The trained models use these features. All forecasts are labeled
as **"Historical prototype estimates based on 2010–2018 patterns"** and should be treated as
indicative, not predictive of actual disposal time.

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

## 🚧 Remaining for Live Deployment

- **Authentication & access control**: No login system; any user can view all courts.
- **Audit logging**: Case changes and approvals are timestamped but not fully audited.
- **Concurrent multi-user**: SQLite with WAL mode supports moderate concurrency; a
  production deployment should consider PostgreSQL.
- **Real-time eCourts integration**: Currently uses static 2010–2018 data. Live data
  would require an eCourts API feed or periodic data refresh.
- **Document storage**: Raw PDFs are not stored server-side. Only extracted fields are saved.
- **Tesseract OCR**: Optional. Install Tesseract separately and put it on PATH. The Python OCR dependencies are in requirements.txt.

## 📄 Base Paper

Bhatnagar & Huchhanavar (2026), "Hybrid Machine Learning Modelling with Explainability for
Predicting Case Delays and Durations in Indian Lower Courts", Journal of Big Data.

## 👥 Team

Four-member BTech CSE final year project team.

### React dashboard

Launch the dashboard from the project root with `python -m streamlit run src/dashboard/app.py`. The overview, allocation queue and forecast cards use the React build in `frontend/dist`. PDF intake, resource editing and booking actions use the same Python application and SQLite store.

To rebuild the frontend after editing its source, run `npm install` and `npm run build` in `frontend`.
