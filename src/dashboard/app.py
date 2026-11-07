"""
JUSTICE-RX: Streamlit Dashboard (Fully Wired)
================================================
Interactive decision-support portal for court administrators.

Connected to real trained models:
- LightGBM / CatBoost delay classifiers
- LightGBM quantile regressors (5 quantiles)
- Kaplan-Meier survival curves (overall + by case type)
- Cox PH survival model
- TreeSHAP explainability values
- PuLP resource optimizer
- Backlog simulator

Phase 11 of the project roadmap.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimizer.resource_optimizer import optimize_slot_allocation
from src.simulator.backlog_simulator import simulate_backlog, compare_scenarios

# ============================================================
# CONFIGURATION
# ============================================================
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
KEYS_DIR = PROJECT_ROOT / "data" / "raw" / "csv" / "keys"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

FEATURE_COLS = [
    'state_code', 'dist_code', 'court_no', 'type_name',
    'filing_year', 'filing_month', 'filing_quarter', 'filing_day_of_week',
    'month_sin', 'month_cos', 'dow_sin', 'dow_cos', 'is_peak_season',
    'court_monthly_filings', 'court_pending_load', 'court_clearance_ratio',
    'court_total_cases', 'court_median_duration', 'court_mean_duration',
    'cat_median_duration', 'cat_mean_duration', 'cat_std_duration'
]

ACTIONABLE_FEATURES = {
    'court_monthly_filings', 'court_pending_load', 'court_clearance_ratio',
    'court_total_cases',
}

# Page config
st.set_page_config(
    page_title="JUSTICE-RX",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A5F;
    }
    .risk-high { color: #e74c3c; font-weight: bold; font-size: 1.2em; }
    .risk-moderate { color: #f39c12; font-weight: bold; font-size: 1.2em; }
    .risk-low { color: #27ae60; font-weight: bold; font-size: 1.2em; }
    .stMetric > div {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL & DATA LOADING
# ============================================================
@st.cache_resource
def load_classifier():
    """Load the best delay classifier."""
    path = MODELS_DIR / 'lightgbm_delay_classifier.pkl'
    if path.exists():
        return joblib.load(path)
    return None

@st.cache_resource
def load_catboost():
    """Load CatBoost classifier."""
    from catboost import CatBoostClassifier
    path = MODELS_DIR / 'catboost_delay_classifier.cbm'
    if path.exists():
        model = CatBoostClassifier()
        model.load_model(str(path))
        return model
    return None

@st.cache_resource
def load_quantile_models():
    """Load all 5 quantile regression models."""
    models = {}
    for alpha in [0.05, 0.25, 0.50, 0.75, 0.95]:
        path = MODELS_DIR / f'quantile_q{alpha:.2f}.pkl'
        if path.exists():
            models[alpha] = joblib.load(path)
    return models if models else None

@st.cache_resource
def load_km_models():
    """Load Kaplan-Meier models."""
    overall = None
    by_type = None
    p1 = MODELS_DIR / 'kaplan_meier_overall.pkl'
    p2 = MODELS_DIR / 'kaplan_meier_by_type.pkl'
    if p1.exists():
        overall = joblib.load(p1)
    if p2.exists():
        by_type = joblib.load(p2)
    return overall, by_type

@st.cache_resource
def load_cox_model():
    """Load Cox PH model."""
    path = MODELS_DIR / 'cox_ph_model.pkl'
    if path.exists():
        return joblib.load(path)
    return None

@st.cache_resource
def load_shap_data():
    """Load precomputed SHAP values."""
    sv_path = MODELS_DIR / 'shap_values.pkl'
    xs_path = MODELS_DIR / 'shap_X_sample.pkl'
    if sv_path.exists() and xs_path.exists():
        return joblib.load(sv_path), joblib.load(xs_path)
    return None, None

@st.cache_data
def load_training_results():
    """Load training metrics JSON."""
    path = REPORTS_DIR / 'training_results.json'
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

@st.cache_data
def load_type_name_map():
    """Load type_name → type_name_s mapping."""
    path = KEYS_DIR / 'type_name_key.csv'
    if path.exists():
        df = pd.read_csv(path)
        return df.drop_duplicates(subset='type_name').set_index('type_name')['type_name_s'].to_dict()
    return {}

@st.cache_data
def load_state_map():
    """Load state_code → state_name mapping."""
    path = KEYS_DIR / 'cases_state_key.csv'
    if path.exists():
        df = pd.read_csv(path)
        return df.drop_duplicates(subset='state_code').set_index('state_code')['state_name'].to_dict()
    return {}

@st.cache_data
def load_shap_importance():
    """Load SHAP feature importance CSV."""
    path = REPORTS_DIR / 'shap_feature_importance.csv'
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_sample_data():
    """Load a small sample from validation split for demo purposes."""
    import pyarrow.parquet as pq
    path = SPLITS_DIR / 'val.parquet'
    if path.exists():
        pf = pq.ParquetFile(path)
        # Read just 1 row group (~1M rows) for demo
        return pf.read_row_group(0).to_pandas()
    return None


def risk_badge(score):
    """Return colored risk badge HTML."""
    if score >= 0.7:
        return f'<span class="risk-high">🔴 HIGH RISK ({score*100:.1f}%)</span>'
    elif score >= 0.4:
        return f'<span class="risk-moderate">🟡 MODERATE RISK ({score*100:.1f}%)</span>'
    else:
        return f'<span class="risk-low">🟢 LOW RISK ({score*100:.1f}%)</span>'


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.markdown("# ⚖️ JUSTICE-RX")
st.sidebar.markdown("*Explainable Court Case Delay Prediction &*")
st.sidebar.markdown("*Prescriptive Resource Allocation*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Overview",
     "🎯 Case Risk Scorer",
     "📊 Batch Analysis",
     "📈 Survival Curves",
     "💊 Resource Optimizer",
     "🔍 Explainability"]
)


# ============================================================
# PAGE: OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.markdown("# ⚖️ JUSTICE-RX Dashboard")
    st.markdown("### Explainable Court Case Duration Forecasting & Prescriptive Backlog Resource Allocation")
    st.markdown("---")

    results = load_training_results()

    if results:
        # Model performance cards
        st.markdown("## 📊 Model Performance Summary")
        col1, col2, col3, col4 = st.columns(4)

        lgb_r = results.get('lightgbm', {})
        cb_r = results.get('catboost', {})
        q_r = results.get('quantile', {})
        s_r = results.get('survival', {})

        with col1:
            st.metric("LightGBM ROC-AUC", f"{lgb_r.get('roc_auc', 0):.4f}")
            st.metric("LightGBM F1", f"{lgb_r.get('f1', 0):.4f}")
        with col2:
            st.metric("CatBoost ROC-AUC", f"{cb_r.get('roc_auc', 0):.4f}")
            st.metric("CatBoost F1", f"{cb_r.get('f1', 0):.4f}")
        with col3:
            st.metric("90% Coverage", f"{q_r.get('coverage_90', 0)*100:.1f}%")
            st.metric("Median MAE", f"{q_r.get('median_mae_months', 0):.2f} mo")
        with col4:
            st.metric("KM Median Survival", f"{s_r.get('km_median_months', 0):.1f} mo")
            st.metric("Cox C-Index", f"{s_r.get('cox_c_index', 0):.4f}")

        st.markdown("---")

        # Model comparison chart
        st.markdown("## 🏆 Classifier Comparison")
        comp_data = pd.DataFrame({
            'Metric': ['ROC-AUC', 'PR-AUC', 'F1-Score', 'Accuracy'],
            'LightGBM': [lgb_r.get('roc_auc',0), lgb_r.get('pr_auc',0),
                         lgb_r.get('f1',0), lgb_r.get('accuracy',0)],
            'CatBoost': [cb_r.get('roc_auc',0), cb_r.get('pr_auc',0),
                         cb_r.get('f1',0), cb_r.get('accuracy',0)],
        })

        fig = go.Figure()
        fig.add_trace(go.Bar(name='LightGBM', x=comp_data['Metric'],
                            y=comp_data['LightGBM'], marker_color='#3498db'))
        fig.add_trace(go.Bar(name='CatBoost', x=comp_data['Metric'],
                            y=comp_data['CatBoost'], marker_color='#e67e22'))
        fig.update_layout(barmode='group', yaxis_range=[0, 1],
                         title='Classifier Performance Comparison',
                         height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Pipeline metadata
        summary = results.get('summary', {})
        st.markdown("## ⚙️ Training Pipeline Metadata")
        meta_cols = st.columns(4)
        with meta_cols[0]:
            st.metric("Train Samples", f"{summary.get('train_sample_size', 0):,}")
        with meta_cols[1]:
            st.metric("Val Samples", f"{summary.get('val_sample_size', 0):,}")
        with meta_cols[2]:
            st.metric("Test Samples", f"{summary.get('test_sample_size', 0):,}")
        with meta_cols[3]:
            st.metric("Training Time", f"{summary.get('total_runtime_minutes', 0):.1f} min")

    else:
        st.warning("⚠️ Training results not found. Run `python src/models/train_all.py` first.")


# ============================================================
# PAGE: CASE RISK SCORER
# ============================================================
elif page == "🎯 Case Risk Scorer":
    st.markdown("# 🎯 Case Risk Scorer")
    st.markdown("Enter case details to get a delay risk assessment with uncertainty ranges.")
    st.markdown("---")

    clf = load_classifier()
    q_models = load_quantile_models()
    type_map = load_type_name_map()
    state_map = load_state_map()

    if clf is None:
        st.error("❌ Classifier model not loaded. Run training pipeline first.")
    else:
        col1, col2 = st.columns(2)

        # Build type name options
        top_type_codes = [929, 977, 981, 956, 915, 1892, 1896, 898, 5979, 1882,
                          853, 790, 856, 5943, 806, 762, 1920, 1820, 820, 5910]
        type_options = {f"{type_map.get(float(c), f'Type {c}')} ({c})": float(c) for c in top_type_codes}

        state_options = {v: k for k, v in state_map.items() if isinstance(v, str)}

        with col1:
            st.markdown("### 📋 Case Details")
            selected_type = st.selectbox("Case Type", list(type_options.keys()))
            type_code = type_options[selected_type]

            selected_state = st.selectbox("State", sorted(state_options.keys()))
            state_code = state_options[selected_state]

            dist_code = st.number_input("District Code", min_value=1, max_value=100, value=1)
            court_no = st.number_input("Court Number", min_value=1, max_value=200, value=1)

        with col2:
            st.markdown("### 📅 Filing & Court Info")
            filing_year = st.slider("Filing Year", 2010, 2025, 2024)
            filing_month = st.slider("Filing Month", 1, 12, 6)
            filing_quarter = (filing_month - 1) // 3 + 1

            st.markdown("### 🏛️ Court Congestion")
            court_monthly_filings = st.number_input("Monthly Filings in Court", 10, 10000, 500)
            court_pending_load = st.slider("Court Pending Load (ratio)", 0.0, 5.0, 1.5, 0.1)
            court_clearance_ratio = st.slider("Court Clearance Ratio", 0.0, 3.0, 0.85, 0.05)
            court_total_cases = st.number_input("Court Total Cases (historical)", 100, 100000, 5000)

        if st.button("🔍 Predict Delay Risk & Duration", type="primary"):
            # Compute derived features
            month_sin = np.sin(2 * np.pi * filing_month / 12)
            month_cos = np.cos(2 * np.pi * filing_month / 12)
            dow = 2  # default Wednesday
            dow_sin = np.sin(2 * np.pi * dow / 7)
            dow_cos = np.cos(2 * np.pi * dow / 7)
            is_peak = 1 if filing_month in [1, 3, 7, 10] else 0

            # Rough estimates for median/mean duration features
            court_median_dur = 12.0  # default estimate
            court_mean_dur = 15.0
            cat_median_dur = 10.0
            cat_mean_dur = 14.0
            cat_std_dur = 12.0

            features = pd.DataFrame([{
                'state_code': state_code,
                'dist_code': dist_code,
                'court_no': court_no,
                'type_name': type_code,
                'filing_year': filing_year,
                'filing_month': filing_month,
                'filing_quarter': filing_quarter,
                'filing_day_of_week': dow,
                'month_sin': month_sin,
                'month_cos': month_cos,
                'dow_sin': dow_sin,
                'dow_cos': dow_cos,
                'is_peak_season': is_peak,
                'court_monthly_filings': court_monthly_filings,
                'court_pending_load': court_pending_load,
                'court_clearance_ratio': court_clearance_ratio,
                'court_total_cases': court_total_cases,
                'court_median_duration': court_median_dur,
                'court_mean_duration': court_mean_dur,
                'cat_median_duration': cat_median_dur,
                'cat_mean_duration': cat_mean_dur,
                'cat_std_duration': cat_std_dur,
            }], columns=FEATURE_COLS).astype(np.float32)

            # Predict
            risk_prob = clf.predict_proba(features)[0][1]
            risk_class = clf.predict(features)[0]

            st.markdown("---")

            # Risk badge
            st.markdown(f"## {risk_badge(risk_prob)}", unsafe_allow_html=True)

            # Metrics row
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            with mcol1:
                st.metric("Delay Probability", f"{risk_prob*100:.1f}%")
            with mcol2:
                st.metric("Classification", "⚠️ DELAYED" if risk_class else "✅ ON TIME")

            # Duration range prediction
            if q_models:
                q_preds = {alpha: float(model.predict(features)[0])
                           for alpha, model in q_models.items()}

                lower = max(0, q_preds.get(0.05, 0))
                q25 = max(lower, q_preds.get(0.25, 0))
                median = max(q25, q_preds.get(0.50, 0))
                q75 = max(median, q_preds.get(0.75, 0))
                upper = max(q75, q_preds.get(0.95, 0))

                with mcol3:
                    st.metric("Median Duration", f"{median:.1f} months")
                with mcol4:
                    st.metric("90% Range", f"{lower:.1f} – {upper:.1f} mo")

                # Duration range visualization
                st.markdown("### 📊 Predicted Duration Range")
                fig = go.Figure()

                # 90% band
                fig.add_trace(go.Bar(
                    y=['Duration'], x=[upper - lower], base=[lower],
                    orientation='h', name='90% interval',
                    marker_color='rgba(52, 152, 219, 0.3)',
                    width=0.6
                ))
                # 50% band
                fig.add_trace(go.Bar(
                    y=['Duration'], x=[q75 - q25], base=[q25],
                    orientation='h', name='50% interval',
                    marker_color='rgba(52, 152, 219, 0.6)',
                    width=0.6
                ))
                # Median marker
                fig.add_trace(go.Scatter(
                    x=[median], y=['Duration'],
                    mode='markers', name='Median',
                    marker=dict(size=16, color='#e74c3c', symbol='diamond')
                ))

                fig.update_layout(
                    title='Predicted Case Duration (months)',
                    xaxis_title='Months',
                    height=200,
                    showlegend=True,
                    barmode='overlay'
                )
                st.plotly_chart(fig, use_container_width=True)

            # SHAP explanation for this case
            st.markdown("### 🔍 Why This Prediction?")
            import shap
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer(features)

            contributions = pd.DataFrame({
                'Feature': FEATURE_COLS,
                'SHAP Value': shap_vals.values[0],
                'Actionable': [f in ACTIONABLE_FEATURES for f in FEATURE_COLS]
            }).sort_values('SHAP Value', key=abs, ascending=False)

            # Top risk increasing / decreasing
            risk_up = contributions[contributions['SHAP Value'] > 0].head(5)
            risk_down = contributions[contributions['SHAP Value'] < 0].head(5)

            ecol1, ecol2 = st.columns(2)
            with ecol1:
                st.markdown("**⬆️ Factors Increasing Delay Risk:**")
                for _, r in risk_up.iterrows():
                    tag = " ⚡" if r['Actionable'] else ""
                    st.markdown(f"- `{r['Feature']}`: +{r['SHAP Value']:.3f}{tag}")
            with ecol2:
                st.markdown("**⬇️ Factors Reducing Delay Risk:**")
                for _, r in risk_down.iterrows():
                    tag = " ⚡" if r['Actionable'] else ""
                    st.markdown(f"- `{r['Feature']}`: {r['SHAP Value']:.3f}{tag}")

            if risk_up[risk_up['Actionable']].shape[0] > 0:
                st.info("⚡ Features marked with ⚡ are **actionable** — court administrators can influence these through resource reallocation.")


# ============================================================
# PAGE: BATCH ANALYSIS
# ============================================================
elif page == "📊 Batch Analysis":
    st.markdown("# 📊 Batch Case Analysis")
    st.markdown("Upload a CSV of cases or use sample data from the validation set.")

    clf = load_classifier()
    q_models = load_quantile_models()
    type_map = load_type_name_map()

    tab1, tab2 = st.tabs(["📁 Upload CSV", "📋 Sample from Dataset"])

    with tab2:
        if st.button("Load Sample (1000 cases from 2017 validation set)"):
            sample = load_sample_data()
            if sample is not None:
                sample = sample[sample['is_resolved'] == True].head(1000)

                if clf is not None:
                    X_batch = sample[FEATURE_COLS].fillna(-999).astype(np.float32)
                    sample['risk_prob'] = clf.predict_proba(X_batch)[:, 1]
                    sample['risk_class'] = clf.predict(X_batch)
                    sample['type_label'] = sample['type_name'].map(
                        lambda x: type_map.get(float(x), f'Type {x}') if pd.notna(x) else 'Unknown')

                    # Summary metrics
                    st.markdown("### Summary")
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    with mc1:
                        st.metric("Total Cases", f"{len(sample):,}")
                    with mc2:
                        st.metric("High Risk (>70%)", f"{(sample['risk_prob'] >= 0.7).sum():,}")
                    with mc3:
                        st.metric("Moderate Risk (40-70%)", f"{((sample['risk_prob'] >= 0.4) & (sample['risk_prob'] < 0.7)).sum():,}")
                    with mc4:
                        st.metric("Low Risk (<40%)", f"{(sample['risk_prob'] < 0.4).sum():,}")

                    # Risk distribution
                    fig = px.histogram(sample, x='risk_prob', nbins=50,
                                      title='Distribution of Delay Risk Scores',
                                      labels={'risk_prob': 'Delay Risk Probability'},
                                      color_discrete_sequence=['#3498db'])
                    fig.add_vline(x=0.5, line_dash='dash', line_color='red',
                                annotation_text='Decision Threshold')
                    st.plotly_chart(fig, use_container_width=True)

                    # Risk by case type
                    type_risk = sample.groupby('type_label')['risk_prob'].agg(['mean', 'count']).reset_index()
                    type_risk = type_risk.sort_values('mean', ascending=False).head(15)
                    fig2 = px.bar(type_risk, x='type_label', y='mean',
                                 title='Average Delay Risk by Case Type (Top 15)',
                                 labels={'type_label': 'Case Type', 'mean': 'Avg Risk Score'},
                                 color='mean', color_continuous_scale='RdYlGn_r')
                    fig2.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig2, use_container_width=True)

                    # Table
                    st.markdown("### Case-Level Results")
                    display_cols = ['type_label', 'risk_prob', 'risk_class',
                                   'duration_months', 'court_clearance_ratio', 'court_pending_load']
                    display_cols = [c for c in display_cols if c in sample.columns]
                    st.dataframe(sample[display_cols].sort_values('risk_prob', ascending=False).head(50),
                                use_container_width=True)

    with tab1:
        uploaded = st.file_uploader("Upload CSV with case data", type=['csv'])
        if uploaded:
            batch_df = pd.read_csv(uploaded)
            st.write(f"Loaded {len(batch_df):,} cases")
            st.dataframe(batch_df.head(20))

            missing = [c for c in FEATURE_COLS if c not in batch_df.columns]
            if missing:
                st.warning(f"Missing columns: {missing}")
            elif clf is not None:
                if st.button("Run Batch Risk Scoring"):
                    X = batch_df[FEATURE_COLS].fillna(-999).astype(np.float32)
                    batch_df['risk_prob'] = clf.predict_proba(X)[:, 1]
                    batch_df['risk_class'] = clf.predict(X)
                    st.success(f"✅ Scored {len(batch_df):,} cases!")
                    st.dataframe(batch_df.sort_values('risk_prob', ascending=False).head(50))


# ============================================================
# PAGE: SURVIVAL CURVES
# ============================================================
elif page == "📈 Survival Curves":
    st.markdown("# 📈 Survival Analysis")
    st.markdown("What percentage of cases remain pending after N months?")
    st.markdown("---")

    km_overall, km_by_type = load_km_models()
    cox = load_cox_model()
    type_map = load_type_name_map()

    if km_overall is not None:
        # Overall KM curve
        st.markdown("## Overall Kaplan-Meier Survival Curve")
        sf = km_overall.survival_function_
        ci = km_overall.confidence_interval_survival_function_

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sf.index, y=sf.iloc[:, 0],
            mode='lines', name='Survival Probability',
            line=dict(color='#2c3e50', width=2)
        ))
        if ci.shape[1] >= 2:
            fig.add_trace(go.Scatter(
                x=ci.index, y=ci.iloc[:, 0],
                mode='lines', name='95% CI Lower',
                line=dict(color='rgba(44,62,80,0.2)', width=0)
            ))
            fig.add_trace(go.Scatter(
                x=ci.index, y=ci.iloc[:, 1],
                mode='lines', name='95% CI Upper',
                fill='tonexty',
                line=dict(color='rgba(44,62,80,0.2)', width=0),
                fillcolor='rgba(44,62,80,0.15)'
            ))

        fig.add_hline(y=0.5, line_dash='dash', line_color='red',
                     annotation_text=f'Median = {km_overall.median_survival_time_:.1f} months')
        fig.update_layout(
            xaxis_title='Months Since Filing',
            yaxis_title='Probability of Still Being Pending',
            yaxis_range=[0, 1],
            height=450,
            title='Overall Case Survival (Time to Resolution)'
        )
        st.plotly_chart(fig, use_container_width=True)

        # KM by case type
        if km_by_type:
            st.markdown("## Survival Curves by Case Type")

            type_labels = {}
            for code, km in km_by_type.items():
                label = type_map.get(float(code), f'Type {code}')
                type_labels[code] = label

            selected_types = st.multiselect(
                "Select case types to compare:",
                options=list(km_by_type.keys()),
                default=list(km_by_type.keys())[:4],
                format_func=lambda x: type_labels.get(x, f'Type {x}')
            )

            if selected_types:
                fig2 = go.Figure()
                colors = px.colors.qualitative.Set2

                for i, code in enumerate(selected_types):
                    km = km_by_type[code]
                    sf = km.survival_function_
                    label = type_labels.get(code, f'Type {code}')
                    med = km.median_survival_time_

                    fig2.add_trace(go.Scatter(
                        x=sf.index, y=sf.iloc[:, 0],
                        mode='lines', name=f'{label} (med={med:.1f}mo)',
                        line=dict(color=colors[i % len(colors)], width=2)
                    ))

                fig2.update_layout(
                    xaxis_title='Months Since Filing',
                    yaxis_title='Probability of Still Being Pending',
                    yaxis_range=[0, 1],
                    height=500,
                    title='Case Survival Comparison by Type'
                )
                st.plotly_chart(fig2, use_container_width=True)

                # Median table
                st.markdown("### Median Time-to-Resolution by Type")
                med_data = []
                for code in selected_types:
                    km = km_by_type[code]
                    med_data.append({
                        'Case Type': type_labels.get(code, f'Type {code}'),
                        'Type Code': code,
                        'Median Survival (months)': round(km.median_survival_time_, 1),
                    })
                st.table(pd.DataFrame(med_data))

    # Cox PH Summary
    if cox is not None:
        st.markdown("## 🔬 Cox Proportional Hazards Model")
        st.metric("Concordance Index (C-Index)", f"{cox.concordance_index_:.4f}")

        summary = cox.summary.copy()
        summary['hazard_ratio'] = np.exp(summary['coef'])
        summary['interpretation'] = summary['hazard_ratio'].apply(
            lambda hr: f"{'Faster' if hr > 1 else 'Slower'} resolution by {abs(hr-1)*100:.1f}%"
        )

        st.markdown("### Hazard Ratios")
        st.markdown("HR > 1 means faster case resolution; HR < 1 means slower.")
        display = summary[['coef', 'exp(coef)', 'p', 'interpretation']].sort_values('coef', key=abs, ascending=False)
        st.dataframe(display, use_container_width=True)

    if km_overall is None:
        st.warning("⚠️ Survival models not found. Run training pipeline first.")


# ============================================================
# PAGE: RESOURCE OPTIMIZER
# ============================================================
elif page == "💊 Resource Optimizer":
    st.markdown("# 💊 Resource Allocation Optimizer")
    st.markdown("Distribute limited extra processing slots to minimize total court backlog.")
    st.markdown("---")

    st.markdown("### 📥 Input: Backlog by Case Category")
    st.markdown("Enter the current backlog for each case category your court handles.")

    type_map = load_type_name_map()

    # Default categories
    default_categories = [
        {"category": "civil suit", "pending_count": 5000, "avg_monthly_disposals": 200, "predicted_delayed": 2000, "resolved_count": 12000},
        {"category": "criminal case", "pending_count": 3500, "avg_monthly_disposals": 300, "predicted_delayed": 800, "resolved_count": 15000},
        {"category": "civil appeal", "pending_count": 2000, "avg_monthly_disposals": 80, "predicted_delayed": 1200, "resolved_count": 5000},
        {"category": "family dispute", "pending_count": 1500, "avg_monthly_disposals": 100, "predicted_delayed": 600, "resolved_count": 8000},
        {"category": "labour case", "pending_count": 800, "avg_monthly_disposals": 50, "predicted_delayed": 400, "resolved_count": 3000},
        {"category": "motor accident", "pending_count": 600, "avg_monthly_disposals": 60, "predicted_delayed": 200, "resolved_count": 4000},
    ]

    n_cats = st.number_input("Number of case categories", min_value=2, max_value=15, value=6)

    backlog_rows = []
    cols_header = st.columns([3, 2, 2])
    cols_header[0].markdown("**Category**")
    cols_header[1].markdown("**Pending Count**")
    cols_header[2].markdown("**Avg Monthly Disposals**")

    for i in range(n_cats):
        defaults = default_categories[i] if i < len(default_categories) else {
            "category": f"Category {i+1}", "pending_count": 1000,
            "avg_monthly_disposals": 50, "predicted_delayed": 300, "resolved_count": 5000
        }
        cols = st.columns([3, 2, 2])
        cat_name = cols[0].text_input(f"Cat {i+1}", value=defaults['category'], key=f"cat_{i}", label_visibility="collapsed")
        pending = cols[1].number_input(f"Pending {i+1}", value=defaults['pending_count'], key=f"pend_{i}", label_visibility="collapsed")
        disposals = cols[2].number_input(f"Disposals {i+1}", value=defaults['avg_monthly_disposals'], key=f"disp_{i}", label_visibility="collapsed")
        backlog_rows.append({
            'category': cat_name,
            'pending_count': pending,
            'avg_monthly_disposals': disposals,
            'predicted_delayed': int(pending * 0.4),
            'resolved_count': int(disposals * 60),
            'months_to_clear': pending / max(disposals, 1)
        })

    st.markdown("---")

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        total_budget = st.slider("Total Extra Weekly Processing Slots", 5, 200, 50, 5)
    with col_opt2:
        planning_horizon = st.slider("Planning Horizon (months)", 3, 36, 12)
    with col_opt3:
        efficiency = st.slider("Cases/Slot/Month", 0.1, 2.0, 0.5, 0.1)

    if st.button("🧮 Optimize Resource Allocation", type="primary"):
        backlog_df = pd.DataFrame(backlog_rows)

        with st.spinner("Running optimization..."):
            allocation = optimize_slot_allocation(backlog_df, total_budget=total_budget,
                                                  slots_per_case_month=efficiency)

        st.markdown("---")
        st.markdown("## ✅ Optimal Allocation")

        # Allocation chart
        alloc_nonzero = allocation[allocation['extra_slots_allocated'] > 0].sort_values('extra_slots_allocated', ascending=True)
        if not alloc_nonzero.empty:
            fig = px.bar(alloc_nonzero, y='category', x='extra_slots_allocated',
                        orientation='h', title='Recommended Extra Slots per Category',
                        labels={'extra_slots_allocated': 'Extra Slots', 'category': 'Case Category'},
                        color='reduction_pct', color_continuous_scale='Greens',
                        text='extra_slots_allocated')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Results table
        st.markdown("### Detailed Allocation & Impact")
        st.dataframe(allocation[['category', 'current_pending', 'extra_slots_allocated',
                                 'extra_cases_processed', 'projected_backlog',
                                 'backlog_reduction', 'reduction_pct']].style.format({
            'current_pending': '{:,}',
            'extra_cases_processed': '{:,}',
            'projected_backlog': '{:,}',
            'backlog_reduction': '{:,}',
            'reduction_pct': '{:.1f}%'
        }), use_container_width=True)

        # Summary
        total_reduction = allocation['backlog_reduction'].sum()
        total_pending = allocation['current_pending'].sum()
        st.success(f"**Total backlog reduction: {total_reduction:,} cases "
                  f"({total_reduction/max(total_pending,1)*100:.1f}% of total pending)**")

        # Simulation
        st.markdown("---")
        st.markdown("## 📈 Before vs After Simulation")

        scenarios = simulate_backlog(backlog_df, allocation, months=planning_horizon,
                                    slots_per_case_month=efficiency)
        comparison = compare_scenarios(scenarios)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=comparison['month'], y=comparison['baseline_pending'],
            name='Without Intervention', mode='lines+markers',
            line=dict(color='#e74c3c', width=2, dash='dash'),
            fill='tozeroy', fillcolor='rgba(231,76,60,0.1)'
        ))
        fig2.add_trace(go.Scatter(
            x=comparison['month'], y=comparison['intervention_pending'],
            name='With Intervention', mode='lines+markers',
            line=dict(color='#27ae60', width=3),
            fill='tozeroy', fillcolor='rgba(39,174,96,0.1)'
        ))
        fig2.update_layout(
            title=f'Projected Total Backlog Over {planning_horizon} Months',
            xaxis_title='Month',
            yaxis_title='Total Pending Cases',
            height=450
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Reduction over time
        fig3 = px.area(comparison, x='month', y='reduction',
                      title='Cumulative Backlog Reduction Over Time',
                      labels={'month': 'Month', 'reduction': 'Cases Reduced'},
                      color_discrete_sequence=['#2ecc71'])
        fig3.update_layout(height=350)
        st.plotly_chart(fig3, use_container_width=True)


# ============================================================
# PAGE: EXPLAINABILITY
# ============================================================
elif page == "🔍 Explainability":
    st.markdown("# 🔍 Prediction Explainability (SHAP)")
    st.markdown("Understand **why** the model predicts delays for specific cases.")
    st.markdown("---")

    shap_importance = load_shap_importance()
    shap_values, X_shap = load_shap_data()
    results = load_training_results()

    # Global Feature Importance
    st.markdown("## 📊 Global Feature Importance")

    if shap_importance is not None:
        imp = shap_importance.copy()
        imp['actionable'] = imp['feature'].isin(ACTIONABLE_FEATURES)
        imp['color'] = imp['actionable'].map({True: '⚡ Actionable', False: '🔒 Non-Actionable'})

        fig = px.bar(imp.head(15), y='feature', x='mean_abs_shap',
                    orientation='h', color='color',
                    color_discrete_map={'⚡ Actionable': '#27ae60', '🔒 Non-Actionable': '#3498db'},
                    title='Top 15 Features by Mean |SHAP| Value',
                    labels={'mean_abs_shap': 'Mean |SHAP Value|', 'feature': 'Feature'})
        fig.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

        # Actionable vs Non-Actionable table
        st.markdown("### Actionable vs Non-Actionable Breakdown")
        acol1, acol2 = st.columns(2)
        with acol1:
            st.markdown("#### ⚡ Actionable Factors")
            st.markdown("*Court administrators can influence these:*")
            actionable = imp[imp['actionable']].head(10)
            for _, r in actionable.iterrows():
                st.markdown(f"- **{r['feature']}**: SHAP = {r['mean_abs_shap']:.4f}")
        with acol2:
            st.markdown("#### 🔒 Non-Actionable Factors")
            st.markdown("*Inherent to the case — cannot be changed:*")
            non_act = imp[~imp['actionable']].head(10)
            for _, r in non_act.iterrows():
                st.markdown(f"- **{r['feature']}**: SHAP = {r['mean_abs_shap']:.4f}")

    # SHAP Beeswarm / Summary Plot
    if shap_values is not None and X_shap is not None:
        st.markdown("---")
        st.markdown("## 🐝 SHAP Summary (Beeswarm)")
        st.markdown("Each dot is one case. Red = high feature value, blue = low. "
                    "Position on x-axis shows the feature's impact on delay risk.")

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import shap as shap_lib

        fig_shap, ax = plt.subplots(figsize=(10, 8))
        shap_lib.summary_plot(shap_values.values, X_shap,
                             feature_names=FEATURE_COLS,
                             show=False, max_display=15)
        plt.tight_layout()
        st.pyplot(fig_shap)
        plt.close()

        # Individual case explanation
        st.markdown("---")
        st.markdown("## 🔬 Individual Case Waterfall Explanation")
        case_idx = st.slider("Select case index", 0, len(X_shap) - 1, 0)

        fig_wf, ax_wf = plt.subplots(figsize=(10, 6))
        shap_lib.waterfall_plot(shap_values[case_idx], max_display=12, show=False)
        plt.tight_layout()
        st.pyplot(fig_wf)
        plt.close()

    if shap_importance is None:
        st.warning("⚠️ SHAP data not found. Run training pipeline first.")


# ============================================================
# FOOTER
# ============================================================
st.sidebar.markdown("---")
st.sidebar.markdown("**JUSTICE-RX** v1.0")
st.sidebar.markdown("BTech CSE Data Science Project")
st.sidebar.caption("⚠️ For academic use only.")
st.sidebar.caption("Does not predict verdicts, guilt, or bail.")
st.sidebar.caption("Administrative delay analysis only.")
