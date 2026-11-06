"""
JUSTICE-RX: Streamlit Dashboard
=================================
Interactive decision-support portal for court administrators.

Features:
- Case risk scoring (single & batch)
- Duration range prediction
- SHAP explainability cards
- Survival curves
- Resource allocation optimizer
- Before vs after simulation

Phase 11 of the project roadmap.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
    }
    .risk-high { color: #e74c3c; font-weight: bold; }
    .risk-moderate { color: #f39c12; font-weight: bold; }
    .risk-low { color: #27ae60; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.markdown("# ⚖️ JUSTICE-RX")
st.sidebar.markdown("*Court Case Delay Prediction & Resource Optimization*")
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
# HELPER FUNCTIONS
# ============================================================
@st.cache_data
def load_data():
    """Load processed data."""
    data_path = PROJECT_ROOT / "data" / "processed" / "cases_cleaned.parquet"
    if data_path.exists():
        return pd.read_parquet(data_path)
    else:
        st.warning("⚠️ Processed data not found. Run the data pipeline first.")
        return None


@st.cache_resource
def load_models():
    """Load trained models."""
    models = {}
    models_dir = PROJECT_ROOT / "models"
    
    for model_file in models_dir.glob("*.pkl"):
        try:
            models[model_file.stem] = joblib.load(model_file)
        except Exception as e:
            st.warning(f"Could not load {model_file.name}: {e}")
    
    return models


def risk_badge(score):
    """Return colored risk badge HTML."""
    if score >= 0.7:
        return f'<span class="risk-high">🔴 HIGH ({score*100:.1f}%)</span>'
    elif score >= 0.4:
        return f'<span class="risk-moderate">🟡 MODERATE ({score*100:.1f}%)</span>'
    else:
        return f'<span class="risk-low">🟢 LOW ({score*100:.1f}%)</span>'


# ============================================================
# PAGE: OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.markdown("# ⚖️ JUSTICE-RX Dashboard")
    st.markdown("### Explainable Court Case Duration Forecasting & Prescriptive Backlog Resource Allocation")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    df = load_data()
    if df is not None:
        with col1:
            st.metric("Total Cases", f"{len(df):,}")
        with col2:
            resolved = df['is_resolved'].sum() if 'is_resolved' in df.columns else 0
            st.metric("Resolved", f"{resolved:,}")
        with col3:
            pending = df['is_pending'].sum() if 'is_pending' in df.columns else 0
            st.metric("Pending", f"{pending:,}")
        with col4:
            if 'is_delayed' in df.columns:
                delay_rate = df.loc[df['is_resolved'] == True, 'is_delayed'].mean()
                st.metric("Delay Rate", f"{delay_rate*100:.1f}%")
        
        st.markdown("---")
        
        # Filing trends
        if 'filing_year' in df.columns:
            yearly = df.groupby('filing_year').size().reset_index(name='count')
            fig = px.bar(yearly, x='filing_year', y='count', 
                        title='Cases Filed Per Year',
                        labels={'filing_year': 'Year', 'count': 'Number of Cases'})
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("📋 Welcome to JUSTICE-RX! Load data to see the overview.")
        st.markdown("""
        **Pipeline steps:**
        1. Download data → `data/raw/`
        2. Run ingestion pipeline → `data/processed/`
        3. Train models → `models/`
        4. Launch dashboard → `streamlit run src/dashboard/app.py`
        """)


# ============================================================
# PAGE: CASE RISK SCORER
# ============================================================
elif page == "🎯 Case Risk Scorer":
    st.markdown("# 🎯 Case Risk Scorer")
    st.markdown("Enter case details to get a delay risk assessment.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        case_type = st.selectbox("Case Type", 
            ["Civil Suit", "Criminal Case", "Family Dispute", 
             "Labour Case", "Revenue Case", "Motor Accident", "Other"])
        court = st.text_input("Court ID", "101")
        district = st.text_input("District Code", "01")
        state = st.text_input("State Code", "01")
    
    with col2:
        filing_month = st.slider("Filing Month", 1, 12, 6)
        filing_year = st.slider("Filing Year", 2010, 2025, 2024)
        pending_load = st.number_input("Court Pending Load", 0, 50000, 5000)
        clearance_ratio = st.slider("Court Clearance Ratio", 0.0, 2.0, 0.85)
    
    if st.button("🔍 Predict Risk", type="primary"):
        # Placeholder prediction (replace with actual model inference)
        risk_score = min(0.95, max(0.05, 
            0.3 + (pending_load / 50000) * 0.3 + 
            (1 - clearance_ratio) * 0.2 + 
            (0.1 if filing_month in [1, 3, 7, 10] else 0)))
        
        st.markdown("---")
        st.markdown(f"### Risk Assessment")
        st.markdown(risk_badge(risk_score), unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Delay Risk", f"{risk_score*100:.1f}%")
        with col2:
            duration_low = int(12 + risk_score * 20)
            duration_high = int(duration_low + 8 + risk_score * 10)
            st.metric("Duration Range", f"{duration_low}–{duration_high} months")
        with col3:
            st.metric("Confidence", "90%")


# ============================================================
# PAGE: BATCH ANALYSIS
# ============================================================
elif page == "📊 Batch Analysis":
    st.markdown("# 📊 Batch Case Analysis")
    
    uploaded = st.file_uploader("Upload CSV with case data", type=['csv'])
    
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.write(f"Loaded {len(batch_df):,} cases")
        st.dataframe(batch_df.head(20))
        
        if st.button("Run Batch Risk Scoring"):
            st.info("🔄 Running predictions... (uses trained models)")
    else:
        st.info("Upload a CSV file with case data to run batch analysis.")


# ============================================================
# PAGE: SURVIVAL CURVES
# ============================================================
elif page == "📈 Survival Curves":
    st.markdown("# 📈 Survival Curves")
    st.markdown("What percentage of cases are still pending after N months?")
    
    df = load_data()
    if df is not None and 'duration_months' in df.columns:
        # Create simple survival curve from resolved cases
        resolved = df[df['is_resolved'] == True].copy()
        if len(resolved) > 0:
            case_type_filter = st.multiselect(
                "Filter by Case Type", 
                resolved['type_name'].unique() if 'type_name' in resolved.columns else [],
                default=[]
            )
            
            st.info("📈 Kaplan-Meier curves will be displayed here after model training.")
    else:
        st.info("Load processed data to view survival curves.")


# ============================================================
# PAGE: RESOURCE OPTIMIZER
# ============================================================
elif page == "💊 Resource Optimizer":
    st.markdown("# 💊 Resource Allocation Optimizer")
    st.markdown("How should limited extra processing slots be distributed?")
    
    total_budget = st.slider(
        "Total Extra Weekly Processing Slots Available", 
        min_value=5, max_value=200, value=50, step=5
    )
    
    planning_horizon = st.slider(
        "Planning Horizon (months)", 
        min_value=3, max_value=36, value=12
    )
    
    if st.button("🧮 Optimize Allocation", type="primary"):
        st.markdown("---")
        st.markdown("### Recommended Allocation")
        
        # Placeholder results
        st.info("🔄 Run the optimizer after loading data and training models.")
        
        st.markdown("### Before vs After Simulation")
        
        # Placeholder chart
        months = list(range(1, planning_horizon + 1))
        baseline = [50000 + m * 200 for m in months]
        intervention = [50000 - m * 150 for m in months]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=months, y=baseline, name='Without Intervention',
                                  line=dict(color='red', dash='dash')))
        fig.add_trace(go.Scatter(x=months, y=intervention, name='With Intervention',
                                  line=dict(color='green')))
        fig.update_layout(title='Projected Backlog: Before vs After',
                          xaxis_title='Month', yaxis_title='Total Pending Cases')
        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: EXPLAINABILITY
# ============================================================
elif page == "🔍 Explainability":
    st.markdown("# 🔍 Prediction Explainability")
    st.markdown("Understand **why** the model made each prediction.")
    
    st.markdown("### Global Feature Importance")
    st.info("SHAP summary plots will be displayed here after model training.")
    
    st.markdown("### Actionable vs Non-Actionable Factors")
    st.markdown("""
    | Factor Type | Examples | What It Means |
    |------------|---------|---------------|
    | **⚡ Actionable** | Court pending load, clearance ratio | Can be influenced by resource allocation |
    | **🔒 Non-Actionable** | Case type, filing date, district | Cannot be changed — inherent to the case |
    """)


# ============================================================
# FOOTER
# ============================================================
st.sidebar.markdown("---")
st.sidebar.markdown("**JUSTICE-RX** v1.0")
st.sidebar.markdown("BTech CSE Data Science Project")
st.sidebar.caption("⚠️ For academic use only. Does not predict verdicts or guilt.")

