"""
JUSTICE-RX: Streamlit Dashboard v2.0
======================================
Interactive decision-support portal for court administrators.

Pages:
  1. Overview           – Model performance summary
  2. Court Health       – Court-level backlog & trends (NEW)
  3. Case Prediction    – Smart risk scorer with auto-populated court data
  4. Resource Optimizer – Auto-populated from real court data
  5. Batch Analysis     – Upload CSV or sample from dataset
  6. Survival Curves    – Kaplan-Meier & Cox PH
  7. Explainability     – SHAP feature importance & waterfall
  8. Court Comparison   – Side-by-side radar chart (NEW)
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
from datetime import date

# ── Project paths ───────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimizer.resource_optimizer import optimize_slot_allocation
from src.simulator.backlog_simulator import simulate_backlog, compare_scenarios

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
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

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="JUSTICE-RX",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {font-size:2.5rem; font-weight:bold; color:#1E3A5F;}
    .risk-high {color:#e74c3c; font-weight:bold; font-size:1.2em;}
    .risk-moderate {color:#f39c12; font-weight:bold; font-size:1.2em;}
    .risk-low {color:#27ae60; font-weight:bold; font-size:1.2em;}
    .stMetric > div {background:#f8f9fa; border-radius:8px; padding:8px;}
    .disclaimer {font-size:0.85em; color:#888; padding:16px 0 0;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA & MODEL LOADERS
# ============================================================
@st.cache_data
def load_court_hierarchy():
    p = PROCESSED_DIR / "court_hierarchy.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"states": {}, "districts": {}, "courts": {}}

@st.cache_data
def load_court_stats():
    p = PROCESSED_DIR / "court_stats.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_court_type_stats():
    p = PROCESSED_DIR / "court_type_stats.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_court_yearly_stats():
    p = PROCESSED_DIR / "court_yearly_stats.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_type_lookup():
    p = PROCESSED_DIR / "type_name_lookup.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_resource
def load_classifier():
    p = MODELS_DIR / 'lightgbm_delay_classifier.pkl'
    return joblib.load(p) if p.exists() else None

@st.cache_resource
def load_catboost():
    try:
        from catboost import CatBoostClassifier
        p = MODELS_DIR / 'catboost_delay_classifier.cbm'
        if p.exists():
            m = CatBoostClassifier()
            m.load_model(str(p))
            return m
    except Exception:
        pass
    return None

@st.cache_resource
def load_quantile_models():
    models = {}
    for a in [0.05, 0.25, 0.50, 0.75, 0.95]:
        p = MODELS_DIR / f'quantile_q{a:.2f}.pkl'
        if p.exists():
            models[a] = joblib.load(p)
    return models if models else None

@st.cache_resource
def load_km_models():
    o, bt = None, None
    p1 = MODELS_DIR / 'kaplan_meier_overall.pkl'
    p2 = MODELS_DIR / 'kaplan_meier_by_type.pkl'
    if p1.exists(): o = joblib.load(p1)
    if p2.exists(): bt = joblib.load(p2)
    return o, bt

@st.cache_resource
def load_cox_model():
    p = MODELS_DIR / 'cox_ph_model.pkl'
    return joblib.load(p) if p.exists() else None

@st.cache_resource
def load_shap_data():
    sv = MODELS_DIR / 'shap_values.pkl'
    xs = MODELS_DIR / 'shap_X_sample.pkl'
    if sv.exists() and xs.exists():
        return joblib.load(sv), joblib.load(xs)
    return None, None

@st.cache_data
def load_training_results():
    p = REPORTS_DIR / 'training_results.json'
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None

@st.cache_data
def load_shap_importance():
    p = REPORTS_DIR / 'shap_feature_importance.csv'
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_sample_data():
    import pyarrow.parquet as pq
    p = SPLITS_DIR / 'val.parquet'
    if p.exists():
        pf = pq.ParquetFile(p)
        return pf.read_row_group(0).to_pandas()
    return None


def risk_badge(score):
    if score >= 0.7:
        return f'<span class="risk-high">🔴 HIGH RISK ({score*100:.1f}%)</span>'
    elif score >= 0.4:
        return f'<span class="risk-moderate">🟡 MODERATE RISK ({score*100:.1f}%)</span>'
    else:
        return f'<span class="risk-low">🟢 LOW RISK ({score*100:.1f}%)</span>'


# ============================================================
# SHARED: COURT SELECTOR WIDGET
# ============================================================
def court_selector(key_prefix="cs", show_all_option=True):
    """Render State→District→Court cascading dropdowns. Returns (state_code, dist_code, court_no)."""
    hier = load_court_hierarchy()
    if not hier["states"]:
        st.warning("⚠️ Court hierarchy not found. Run `python src/precompute_court_stats.py` first.")
        return None, None, None

    states = hier["states"]
    state_options = {v: k for k, v in sorted(states.items(), key=lambda x: x[1])}
    selected_state_name = st.selectbox("🏛️ State", sorted(state_options.keys()), key=f"{key_prefix}_state")
    state_code = state_options[selected_state_name]

    dist_dict = hier["districts"].get(state_code, {})
    if not dist_dict:
        st.info("No districts found for this state.")
        return int(state_code), None, None
    dist_options = {v: k for k, v in sorted(dist_dict.items(), key=lambda x: x[1]) if v}
    if not dist_options:
        dist_options = {f"District {k}": k for k in dist_dict.keys()}
    selected_dist_name = st.selectbox("📍 District", sorted(dist_options.keys()), key=f"{key_prefix}_dist")
    dist_code = dist_options[selected_dist_name]

    court_dict = hier["courts"].get(state_code, {}).get(dist_code, {})
    if not court_dict:
        st.info("No courts found for this district.")
        return int(state_code), int(dist_code), None

    court_options = {}
    if show_all_option:
        court_options["📊 All Courts in District"] = "__ALL__"
    for k, v in sorted(court_dict.items(), key=lambda x: x[0]):
        label = f"{v} (Court #{k})" if v else f"Court #{k}"
        court_options[label] = k

    selected_court_label = st.selectbox("⚖️ Court", list(court_options.keys()), key=f"{key_prefix}_court")
    court_no = court_options[selected_court_label]

    return int(state_code), int(dist_code), court_no


def get_court_data(state_code, dist_code, court_no):
    """Get stats for selected court (or aggregate for district)."""
    cs = load_court_stats()
    if cs.empty:
        return None
    mask = (cs["state_code"] == state_code) & (cs["dist_code"] == dist_code)
    if court_no != "__ALL__":
        mask = mask & (cs["court_no"] == int(court_no))
    result = cs[mask]
    if result.empty:
        return None
    if court_no == "__ALL__":
        return pd.DataFrame([{
            "state_code": state_code, "dist_code": dist_code, "court_no": -1,
            "total_cases": result["total_cases"].sum(),
            "resolved_count": result["resolved_count"].sum(),
            "pending_count": result["pending_count"].sum(),
            "delayed_count": result["delayed_count"].sum(),
            "delay_rate": result["delayed_count"].sum() / max(result["resolved_count"].sum(), 1),
            "avg_duration_months": (result["avg_duration_months"] * result["resolved_count"]).sum() / max(result["resolved_count"].sum(), 1),
            "median_duration_months": result["median_duration_months"].median(),
            "avg_monthly_filings": result["avg_monthly_filings"].sum(),
            "clearance_ratio": result["clearance_ratio"].mean(),
            "pending_load": result["pending_load"].mean(),
            "court_mean_duration": (result["court_mean_duration"] * result["resolved_count"]).sum() / max(result["resolved_count"].sum(), 1),
            "court_median_duration": result["court_median_duration"].median(),
        }]).iloc[0]
    return result.iloc[0]


def get_court_type_data(state_code, dist_code, court_no):
    """Get per-type stats for selected court."""
    cts = load_court_type_stats()
    if cts.empty:
        return pd.DataFrame()
    mask = (cts["state_code"] == state_code) & (cts["dist_code"] == dist_code)
    if court_no != "__ALL__":
        mask = mask & (cts["court_no"] == int(court_no))
    result = cts[mask].copy()
    if court_no == "__ALL__" and not result.empty:
        result = result.groupby(["type_name", "type_name_s"]).agg({
            "total_cases": "sum", "resolved_count": "sum", "pending_count": "sum",
            "delayed_count": "sum", "avg_duration_months": "mean",
            "avg_monthly_disposals": "sum", "months_to_clear": "mean",
        }).reset_index()
        result["delay_rate"] = result["delayed_count"] / result["resolved_count"].clip(lower=1)
    return result.sort_values("pending_count", ascending=False)


def get_court_yearly_data(state_code, dist_code, court_no):
    """Get yearly trends for selected court."""
    cys = load_court_yearly_stats()
    if cys.empty:
        return pd.DataFrame()
    mask = (cys["state_code"] == state_code) & (cys["dist_code"] == dist_code)
    if court_no != "__ALL__":
        mask = mask & (cys["court_no"] == int(court_no))
    result = cys[mask].copy()
    if court_no == "__ALL__" and not result.empty:
        result = result.groupby("filing_year").agg({
            "filings_count": "sum", "resolved_count": "sum", "pending_count": "sum",
            "avg_duration_months": "mean",
        }).reset_index()
        result["clearance_ratio"] = result["resolved_count"] / result["filings_count"].clip(lower=1)
    return result.sort_values("filing_year")


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("# ⚖️ JUSTICE-RX")
st.sidebar.markdown("*Court Decision Support System*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Overview",
     "🏛️ Court Health",
     "🎯 Case Prediction",
     "💊 Resource Optimizer",
     "📊 Batch Analysis",
     "📈 Survival Curves",
     "🔍 Explainability",
     "📋 Court Comparison"]
)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.markdown("# ⚖️ JUSTICE-RX Dashboard")
    st.markdown("### Explainable Court Case Duration Forecasting & Prescriptive Backlog Resource Allocation")
    st.markdown("---")

    results = load_training_results()

    if results:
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

        st.markdown("## 🏆 Classifier Comparison")
        comp_data = pd.DataFrame({
            'Metric': ['ROC-AUC', 'PR-AUC', 'F1-Score', 'Accuracy'],
            'LightGBM': [lgb_r.get('roc_auc',0), lgb_r.get('pr_auc',0), lgb_r.get('f1',0), lgb_r.get('accuracy',0)],
            'CatBoost': [cb_r.get('roc_auc',0), cb_r.get('pr_auc',0), cb_r.get('f1',0), cb_r.get('accuracy',0)],
        })
        fig = go.Figure()
        fig.add_trace(go.Bar(name='LightGBM', x=comp_data['Metric'], y=comp_data['LightGBM'], marker_color='#3498db'))
        fig.add_trace(go.Bar(name='CatBoost', x=comp_data['Metric'], y=comp_data['CatBoost'], marker_color='#e67e22'))
        fig.update_layout(barmode='group', yaxis_range=[0, 1], title='Classifier Performance', height=400)
        st.plotly_chart(fig, use_container_width=True)

        summary = results.get('summary', {})
        st.markdown("## ⚙️ Training Pipeline Metadata")
        mc = st.columns(4)
        with mc[0]: st.metric("Train Samples", f"{summary.get('train_sample_size', 0):,}")
        with mc[1]: st.metric("Val Samples", f"{summary.get('val_sample_size', 0):,}")
        with mc[2]: st.metric("Test Samples", f"{summary.get('test_sample_size', 0):,}")
        with mc[3]: st.metric("Training Time", f"{summary.get('total_runtime_minutes', 0):.1f} min")
    else:
        st.warning("⚠️ Training results not found. Run `python src/models/train_all.py` first.")


# ============================================================
# PAGE 2: COURT HEALTH DASHBOARD (NEW)
# ============================================================
elif page == "🏛️ Court Health":
    st.markdown("# 🏛️ Court Health Dashboard")
    st.markdown("Select any court in India to view its backlog, case mix, and performance trends.")
    st.markdown("---")

    sel_col1, sel_col2, sel_col3 = st.columns(3)
    with sel_col1:
        hier = load_court_hierarchy()
        states = hier.get("states", {})
        state_options = {v: k for k, v in sorted(states.items(), key=lambda x: x[1])}
        selected_state_name = st.selectbox("🏛️ State", sorted(state_options.keys()), key="ch_state")
        state_code = int(state_options[selected_state_name])
    with sel_col2:
        dist_dict = hier.get("districts", {}).get(state_options[selected_state_name], {})
        dist_options = {}
        for k, v in sorted(dist_dict.items(), key=lambda x: x[1]):
            label = v if v else f"District {k}"
            dist_options[label] = k
        selected_dist_name = st.selectbox("📍 District", sorted(dist_options.keys()), key="ch_dist") if dist_options else None
        dist_code = int(dist_options[selected_dist_name]) if selected_dist_name else None
    with sel_col3:
        if dist_code is not None:
            sc_str = state_options[selected_state_name]
            dc_str = dist_options[selected_dist_name]
            court_dict = hier.get("courts", {}).get(sc_str, {}).get(dc_str, {})
            court_options = {"📊 All Courts in District": "__ALL__"}
            for k, v in sorted(court_dict.items()):
                court_options[f"{v} (#{k})" if v else f"Court #{k}"] = k
            selected_court_label = st.selectbox("⚖️ Court", list(court_options.keys()), key="ch_court")
            court_no = court_options[selected_court_label]
        else:
            court_no = None

    if dist_code is not None and court_no is not None:
        court_data = get_court_data(state_code, dist_code, court_no)
        type_data = get_court_type_data(state_code, dist_code, court_no)
        yearly_data = get_court_yearly_data(state_code, dist_code, court_no)

        if court_data is not None:
            # ── Headline Metrics ──
            st.markdown("---")
            st.markdown("### 📊 Key Metrics")
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1: st.metric("Total Cases", f"{int(court_data['total_cases']):,}")
            with m2: st.metric("Pending Cases", f"{int(court_data['pending_count']):,}")
            with m3: st.metric("Delay Rate", f"{court_data['delay_rate']*100:.1f}%")
            with m4: st.metric("Avg Duration", f"{court_data['avg_duration_months']:.1f} mo")
            with m5: st.metric("Clearance Ratio", f"{court_data['clearance_ratio']:.2f}")

            # ── Case Type Breakdown ──
            if not type_data.empty:
                st.markdown("---")
                st.markdown("### 📋 Case Type Breakdown")
                top_types = type_data.head(15)
                if len(top_types) > 0:
                    fig_types = px.bar(
                        top_types, y="type_name_s", x="pending_count",
                        orientation="h", color="delay_rate",
                        color_continuous_scale="RdYlGn_r",
                        labels={"type_name_s": "Case Type", "pending_count": "Pending Cases", "delay_rate": "Delay Rate"},
                        title="Pending Cases by Type (colored by delay rate)",
                        hover_data=["total_cases", "resolved_count", "avg_duration_months"]
                    )
                    fig_types.update_layout(height=max(300, len(top_types) * 30 + 100), yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig_types, use_container_width=True)

                    # Backlog alerts
                    critical = type_data[type_data["months_to_clear"] > 24]
                    if not critical.empty:
                        st.markdown("### 🚨 Backlog Alerts")
                        st.error(f"**{len(critical)} case type(s)** will take over 24 months to clear at current disposal rates:")
                        for _, row in critical.head(5).iterrows():
                            st.markdown(f"- 🔴 **{row['type_name_s']}**: {int(row['pending_count']):,} pending, "
                                        f"~{row['months_to_clear']:.0f} months to clear at {row['avg_monthly_disposals']:.1f} disposals/month")

                    st.markdown("#### Detailed Table")
                    display_cols = ["type_name_s", "total_cases", "pending_count", "resolved_count",
                                    "delay_rate", "avg_duration_months", "avg_monthly_disposals", "months_to_clear"]
                    display_cols = [c for c in display_cols if c in type_data.columns]
                    st.dataframe(type_data[display_cols].head(20).style.format({
                        "delay_rate": "{:.1%}", "avg_duration_months": "{:.1f}",
                        "avg_monthly_disposals": "{:.1f}", "months_to_clear": "{:.0f}",
                    }), use_container_width=True)

            # ── Yearly Trends ──
            if not yearly_data.empty and len(yearly_data) > 1:
                st.markdown("---")
                st.markdown("### 📈 Yearly Trends")
                tc1, tc2, tc3 = st.columns(3)
                with tc1:
                    fig_f = px.line(yearly_data, x="filing_year", y="filings_count",
                                   title="Filing Volume", markers=True,
                                   labels={"filing_year": "Year", "filings_count": "Cases Filed"})
                    fig_f.update_layout(height=300)
                    st.plotly_chart(fig_f, use_container_width=True)
                with tc2:
                    fig_cr = px.line(yearly_data, x="filing_year", y="clearance_ratio",
                                    title="Clearance Ratio", markers=True,
                                    labels={"filing_year": "Year", "clearance_ratio": "Ratio"})
                    fig_cr.add_hline(y=1.0, line_dash="dash", line_color="green", annotation_text="Target = 1.0")
                    fig_cr.update_layout(height=300)
                    st.plotly_chart(fig_cr, use_container_width=True)
                with tc3:
                    fig_d = px.line(yearly_data, x="filing_year", y="avg_duration_months",
                                   title="Avg Case Duration", markers=True,
                                   labels={"filing_year": "Year", "avg_duration_months": "Months"})
                    fig_d.update_layout(height=300)
                    st.plotly_chart(fig_d, use_container_width=True)

            # ── Comparison to State Average ──
            st.markdown("---")
            st.markdown("### 🏅 Comparison to State Average")
            all_state = load_court_stats()
            if not all_state.empty:
                state_courts = all_state[all_state["state_code"] == state_code]
                if not state_courts.empty:
                    state_avg = {
                        "Delay Rate": state_courts["delay_rate"].mean(),
                        "Clearance Ratio": state_courts["clearance_ratio"].mean(),
                        "Avg Duration (mo)": state_courts["avg_duration_months"].mean(),
                        "Pending Load": state_courts["pending_load"].mean(),
                    }
                    this_court = {
                        "Delay Rate": court_data["delay_rate"],
                        "Clearance Ratio": court_data["clearance_ratio"],
                        "Avg Duration (mo)": court_data["avg_duration_months"],
                        "Pending Load": court_data["pending_load"],
                    }
                    comp_df = pd.DataFrame({
                        "Metric": list(state_avg.keys()),
                        "This Court": [this_court[k] for k in state_avg],
                        f"State Avg ({selected_state_name})": list(state_avg.values()),
                    })
                    fig_comp = go.Figure()
                    fig_comp.add_trace(go.Bar(name="This Court", x=comp_df["Metric"], y=comp_df["This Court"], marker_color="#3498db"))
                    fig_comp.add_trace(go.Bar(name=f"State Avg", x=comp_df["Metric"], y=comp_df[f"State Avg ({selected_state_name})"], marker_color="#95a5a6"))
                    fig_comp.update_layout(barmode="group", height=350, title="This Court vs State Average")
                    st.plotly_chart(fig_comp, use_container_width=True)

            st.markdown('<p class="disclaimer">📊 Statistics derived from DevDataLab judicial data (2010-2018). '
                        'Designed for integration with eCourts real-time data feeds.</p>', unsafe_allow_html=True)

        else:
            st.info("No data found for the selected court. Try a different selection.")


# ============================================================
# PAGE 3: CASE PREDICTION (UPGRADED)
# ============================================================
elif page == "🎯 Case Prediction":
    st.markdown("# 🎯 Smart Case Prediction")
    st.markdown("Select a court and case type — congestion features are auto-populated from real court data.")
    st.markdown("---")

    clf = load_classifier()
    q_models = load_quantile_models()
    type_lookup = load_type_lookup()

    if clf is None:
        st.error("❌ Classifier model not loaded. Run training pipeline first.")
    else:
        col_sel, col_case = st.columns([1, 1])

        with col_sel:
            st.markdown("### 🏛️ Select Court")
            sc, dc, cn = court_selector(key_prefix="cp", show_all_option=False)

        court_info = None
        if sc and dc and cn and cn != "__ALL__":
            court_info = get_court_data(sc, dc, cn)

        with col_case:
            st.markdown("### 📋 Case Details")
            # Case type dropdown
            type_options = {}
            for code, name in sorted(type_lookup.items(), key=lambda x: x[1]):
                type_options[f"{name} ({code})"] = float(code)
            if not type_options:
                type_options = {f"Type {i}": float(i) for i in [929, 977, 981, 956, 915]}

            selected_type = st.selectbox("Case Type", list(type_options.keys()))
            type_code = type_options[selected_type]

            filing_date = st.date_input("Filing Date", value=date.today())
            filing_year = filing_date.year
            filing_month = filing_date.month
            filing_quarter = (filing_month - 1) // 3 + 1
            filing_dow = filing_date.weekday()

        # Show auto-populated congestion features
        if court_info is not None:
            st.markdown("---")
            st.markdown("### 🏗️ Auto-Populated Court Congestion Features")
            st.success("✅ Court data loaded! Features auto-filled from historical statistics.")
            ac1, ac2, ac3, ac4 = st.columns(4)
            with ac1: st.metric("Monthly Filings", f"{court_info['avg_monthly_filings']:.0f}")
            with ac2: st.metric("Pending Load", f"{court_info['pending_load']:.2f}")
            with ac3: st.metric("Clearance Ratio", f"{court_info['clearance_ratio']:.3f}")
            with ac4: st.metric("Court Mean Duration", f"{court_info['court_mean_duration']:.1f} mo")

            # Get type-specific stats
            ct_data = get_court_type_data(sc, dc, cn)
            type_row = ct_data[ct_data["type_name"] == type_code] if not ct_data.empty else pd.DataFrame()
            cat_med = type_row["avg_duration_months"].iloc[0] if not type_row.empty else 12.0
            cat_mean = cat_med
            cat_std = cat_med * 0.8

            if st.button("🔍 Predict Delay Risk & Duration", type="primary"):
                month_sin = np.sin(2 * np.pi * filing_month / 12)
                month_cos = np.cos(2 * np.pi * filing_month / 12)
                dow_sin = np.sin(2 * np.pi * filing_dow / 7)
                dow_cos = np.cos(2 * np.pi * filing_dow / 7)
                is_peak = 1 if filing_month in [1, 3, 7, 10] else 0

                features = pd.DataFrame([{
                    'state_code': sc, 'dist_code': dc, 'court_no': int(cn),
                    'type_name': type_code,
                    'filing_year': filing_year, 'filing_month': filing_month,
                    'filing_quarter': filing_quarter, 'filing_day_of_week': filing_dow,
                    'month_sin': month_sin, 'month_cos': month_cos,
                    'dow_sin': dow_sin, 'dow_cos': dow_cos,
                    'is_peak_season': is_peak,
                    'court_monthly_filings': court_info['avg_monthly_filings'],
                    'court_pending_load': court_info['pending_load'],
                    'court_clearance_ratio': court_info['clearance_ratio'],
                    'court_total_cases': court_info['total_cases'],
                    'court_median_duration': court_info['court_median_duration'],
                    'court_mean_duration': court_info['court_mean_duration'],
                    'cat_median_duration': cat_med,
                    'cat_mean_duration': cat_mean,
                    'cat_std_duration': cat_std,
                }], columns=FEATURE_COLS).astype(np.float32)

                risk_prob = clf.predict_proba(features)[0][1]
                risk_class = clf.predict(features)[0]

                st.markdown("---")
                st.markdown(f"## {risk_badge(risk_prob)}", unsafe_allow_html=True)

                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                with mcol1: st.metric("Delay Probability", f"{risk_prob*100:.1f}%")
                with mcol2: st.metric("Classification", "⚠️ DELAYED" if risk_class else "✅ ON TIME")

                if q_models:
                    q_preds = {a: float(m.predict(features)[0]) for a, m in q_models.items()}
                    lower = max(0, q_preds.get(0.05, 0))
                    q25 = max(lower, q_preds.get(0.25, 0))
                    median = max(q25, q_preds.get(0.50, 0))
                    q75 = max(median, q_preds.get(0.75, 0))
                    upper = max(q75, q_preds.get(0.95, 0))

                    with mcol3: st.metric("Median Duration", f"{median:.1f} months")
                    with mcol4: st.metric("90% Range", f"{lower:.1f} – {upper:.1f} mo")

                    st.markdown("### 📊 Predicted Duration Range")
                    fig = go.Figure()
                    fig.add_trace(go.Bar(y=['Duration'], x=[upper-lower], base=[lower], orientation='h',
                                        name='90% interval', marker_color='rgba(52,152,219,0.3)', width=0.6))
                    fig.add_trace(go.Bar(y=['Duration'], x=[q75-q25], base=[q25], orientation='h',
                                        name='50% interval', marker_color='rgba(52,152,219,0.6)', width=0.6))
                    fig.add_trace(go.Scatter(x=[median], y=['Duration'], mode='markers', name='Median',
                                            marker=dict(size=16, color='#e74c3c', symbol='diamond')))
                    fig.update_layout(title='Predicted Case Duration (months)', xaxis_title='Months', height=200,
                                     showlegend=True, barmode='overlay')
                    st.plotly_chart(fig, use_container_width=True)

                # SHAP explanation
                st.markdown("### 🔍 Why This Prediction?")
                try:
                    import shap
                    explainer = shap.TreeExplainer(clf)
                    shap_vals = explainer(features)
                    contributions = pd.DataFrame({
                        'Feature': FEATURE_COLS,
                        'SHAP Value': shap_vals.values[0],
                        'Actionable': [f in ACTIONABLE_FEATURES for f in FEATURE_COLS]
                    }).sort_values('SHAP Value', key=abs, ascending=False)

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
                except Exception as e:
                    st.warning(f"SHAP explanation unavailable: {e}")
        else:
            st.info("👆 Select a valid court (not 'All Courts') to auto-populate features and run predictions.")


# ============================================================
# PAGE 4: RESOURCE OPTIMIZER (AUTO-POPULATED)
# ============================================================
elif page == "💊 Resource Optimizer":
    st.markdown("# 💊 Resource Allocation Optimizer")
    st.markdown("Select a court to auto-populate its backlog, then optimize resource distribution.")
    st.markdown("---")

    st.markdown("### 🏛️ Select Court")
    sc, dc, cn = court_selector(key_prefix="ro")

    if sc and dc and cn:
        court_data = get_court_data(sc, dc, cn)
        type_data = get_court_type_data(sc, dc, cn)

        if court_data is not None and not type_data.empty:
            # Show current court status
            st.markdown("---")
            st.markdown("### 📊 Current Court Status")
            m1, m2, m3, m4 = st.columns(4)
            with m1: st.metric("Total Pending", f"{int(court_data['pending_count']):,}")
            with m2: st.metric("Delay Rate", f"{court_data['delay_rate']*100:.1f}%")
            with m3: st.metric("Clearance Ratio", f"{court_data['clearance_ratio']:.2f}")
            with m4: st.metric("Avg Duration", f"{court_data['avg_duration_months']:.1f} mo")

            # Auto-populated backlog table
            st.markdown("### 📥 Backlog by Case Category (Auto-populated)")
            top_types = type_data[type_data["pending_count"] > 0].head(10)

            if not top_types.empty:
                display_df = top_types[["type_name_s", "pending_count", "avg_monthly_disposals",
                                        "delay_rate", "months_to_clear"]].copy()
                display_df.columns = ["Category", "Pending", "Monthly Disposals", "Delay Rate", "Months to Clear"]
                st.dataframe(display_df.style.format({
                    "Delay Rate": "{:.1%}", "Months to Clear": "{:.0f}",
                    "Monthly Disposals": "{:.1f}"
                }), use_container_width=True)

                st.markdown("---")
                col_opt1, col_opt2, col_opt3 = st.columns(3)
                with col_opt1:
                    total_budget = st.slider("Total Extra Weekly Processing Slots", 5, 200, 50, 5)
                with col_opt2:
                    planning_horizon = st.slider("Planning Horizon (months)", 3, 36, 12)
                with col_opt3:
                    efficiency = st.slider("Cases/Slot/Month", 0.1, 2.0, 0.5, 0.1)

                if st.button("🧮 Optimize Resource Allocation", type="primary"):
                    # Build optimizer input
                    opt_input = top_types[["type_name_s", "pending_count", "avg_monthly_disposals",
                                           "delayed_count", "resolved_count", "months_to_clear"]].copy()
                    opt_input.columns = ["category", "pending_count", "avg_monthly_disposals",
                                         "predicted_delayed", "resolved_count", "months_to_clear"]
                    opt_input = opt_input.reset_index(drop=True)

                    with st.spinner("Running optimization..."):
                        allocation = optimize_slot_allocation(opt_input, total_budget=total_budget,
                                                              slots_per_case_month=efficiency)

                    st.markdown("---")
                    st.markdown("## ✅ Optimal Resource Allocation")

                    alloc_nonzero = allocation[allocation['extra_slots_allocated'] > 0].sort_values(
                        'extra_slots_allocated', ascending=True)
                    if not alloc_nonzero.empty:
                        fig = px.bar(alloc_nonzero, y='category', x='extra_slots_allocated', orientation='h',
                                     title='Recommended Extra Slots per Category',
                                     labels={'extra_slots_allocated': 'Extra Slots', 'category': 'Case Category'},
                                     color='reduction_pct', color_continuous_scale='Greens',
                                     text='extra_slots_allocated')
                        fig.update_layout(height=max(300, len(alloc_nonzero) * 40 + 100))
                        st.plotly_chart(fig, use_container_width=True)

                    st.markdown("### Detailed Allocation & Impact")
                    result_cols = ['category', 'current_pending', 'extra_slots_allocated',
                                   'extra_cases_processed', 'projected_backlog', 'backlog_reduction', 'reduction_pct']
                    result_cols = [c for c in result_cols if c in allocation.columns]
                    st.dataframe(allocation[result_cols].style.format({
                        'current_pending': '{:,}', 'extra_cases_processed': '{:,}',
                        'projected_backlog': '{:,}', 'backlog_reduction': '{:,}',
                        'reduction_pct': '{:.1f}%'
                    }), use_container_width=True)

                    total_reduction = allocation['backlog_reduction'].sum()
                    total_pending = allocation['current_pending'].sum()
                    st.success(f"**Total backlog reduction: {total_reduction:,} cases "
                               f"({total_reduction/max(total_pending,1)*100:.1f}% of total pending)**")

                    # Simulation
                    st.markdown("---")
                    st.markdown("## 📈 Before vs After Simulation")
                    scenarios = simulate_backlog(opt_input, allocation, months=planning_horizon,
                                                slots_per_case_month=efficiency)
                    comparison = compare_scenarios(scenarios)

                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(
                        x=comparison['month'], y=comparison['baseline_pending'],
                        name='Without Intervention', mode='lines+markers',
                        line=dict(color='#e74c3c', width=2, dash='dash'),
                        fill='tozeroy', fillcolor='rgba(231,76,60,0.1)'))
                    fig2.add_trace(go.Scatter(
                        x=comparison['month'], y=comparison['intervention_pending'],
                        name='With Intervention', mode='lines+markers',
                        line=dict(color='#27ae60', width=3),
                        fill='tozeroy', fillcolor='rgba(39,174,96,0.1)'))
                    fig2.update_layout(title=f'Projected Total Backlog Over {planning_horizon} Months',
                                      xaxis_title='Month', yaxis_title='Total Pending Cases', height=450)
                    st.plotly_chart(fig2, use_container_width=True)

                    fig3 = px.area(comparison, x='month', y='reduction',
                                  title='Cumulative Backlog Reduction Over Time',
                                  labels={'month': 'Month', 'reduction': 'Cases Reduced'},
                                  color_discrete_sequence=['#2ecc71'])
                    fig3.update_layout(height=350)
                    st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("No pending cases found for this court.")
        else:
            st.info("No data found for the selected court.")


# ============================================================
# PAGE 5: BATCH ANALYSIS
# ============================================================
elif page == "📊 Batch Analysis":
    st.markdown("# 📊 Batch Case Analysis")
    st.markdown("Upload a CSV of cases or use sample data from the validation set.")

    clf = load_classifier()
    q_models = load_quantile_models()
    type_lookup = load_type_lookup()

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
                        lambda x: type_lookup.get(str(float(x)), f'Type {x}') if pd.notna(x) else 'Unknown')

                    st.markdown("### Summary")
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    with mc1: st.metric("Total Cases", f"{len(sample):,}")
                    with mc2: st.metric("High Risk (>70%)", f"{(sample['risk_prob'] >= 0.7).sum():,}")
                    with mc3: st.metric("Moderate (40-70%)", f"{((sample['risk_prob'] >= 0.4) & (sample['risk_prob'] < 0.7)).sum():,}")
                    with mc4: st.metric("Low Risk (<40%)", f"{(sample['risk_prob'] < 0.4).sum():,}")

                    fig = px.histogram(sample, x='risk_prob', nbins=50,
                                       title='Distribution of Delay Risk Scores',
                                       labels={'risk_prob': 'Delay Risk Probability'},
                                       color_discrete_sequence=['#3498db'])
                    fig.add_vline(x=0.5, line_dash='dash', line_color='red', annotation_text='Decision Threshold')
                    st.plotly_chart(fig, use_container_width=True)

                    type_risk = sample.groupby('type_label')['risk_prob'].agg(['mean', 'count']).reset_index()
                    type_risk = type_risk.sort_values('mean', ascending=False).head(15)
                    fig2 = px.bar(type_risk, x='type_label', y='mean',
                                 title='Avg Delay Risk by Case Type (Top 15)',
                                 labels={'type_label': 'Case Type', 'mean': 'Avg Risk Score'},
                                 color='mean', color_continuous_scale='RdYlGn_r')
                    fig2.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig2, use_container_width=True)

                    display_cols = ['type_label', 'risk_prob', 'risk_class', 'duration_months',
                                    'court_clearance_ratio', 'court_pending_load']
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
# PAGE 6: SURVIVAL CURVES
# ============================================================
elif page == "📈 Survival Curves":
    st.markdown("# 📈 Survival Analysis")
    st.markdown("What percentage of cases remain pending after N months?")
    st.markdown("---")

    km_overall, km_by_type = load_km_models()
    cox = load_cox_model()
    type_lookup = load_type_lookup()

    if km_overall is not None:
        st.markdown("## Overall Kaplan-Meier Survival Curve")
        sf = km_overall.survival_function_
        ci = km_overall.confidence_interval_survival_function_
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sf.index, y=sf.iloc[:, 0], mode='lines',
                                 name='Survival Probability', line=dict(color='#2c3e50', width=2)))
        if ci.shape[1] >= 2:
            fig.add_trace(go.Scatter(x=ci.index, y=ci.iloc[:, 0], mode='lines',
                                     name='95% CI Lower', line=dict(color='rgba(44,62,80,0.2)', width=0)))
            fig.add_trace(go.Scatter(x=ci.index, y=ci.iloc[:, 1], mode='lines',
                                     name='95% CI Upper', fill='tonexty',
                                     line=dict(color='rgba(44,62,80,0.2)', width=0),
                                     fillcolor='rgba(44,62,80,0.15)'))
        fig.add_hline(y=0.5, line_dash='dash', line_color='red',
                      annotation_text=f'Median = {km_overall.median_survival_time_:.1f} months')
        fig.update_layout(xaxis_title='Months Since Filing', yaxis_title='P(Still Pending)',
                          yaxis_range=[0, 1], height=450, title='Overall Case Survival')
        st.plotly_chart(fig, use_container_width=True)

        if km_by_type:
            st.markdown("## Survival Curves by Case Type")
            type_labels = {}
            for code, km in km_by_type.items():
                type_labels[code] = type_lookup.get(str(float(code)), f'Type {code}')
            selected_types = st.multiselect("Select case types to compare:",
                                             options=list(km_by_type.keys()),
                                             default=list(km_by_type.keys())[:4],
                                             format_func=lambda x: type_labels.get(x, f'Type {x}'))
            if selected_types:
                fig2 = go.Figure()
                colors = px.colors.qualitative.Set2
                for i, code in enumerate(selected_types):
                    km = km_by_type[code]
                    sf = km.survival_function_
                    label = type_labels.get(code, f'Type {code}')
                    med = km.median_survival_time_
                    fig2.add_trace(go.Scatter(x=sf.index, y=sf.iloc[:, 0], mode='lines',
                                              name=f'{label} (med={med:.1f}mo)',
                                              line=dict(color=colors[i % len(colors)], width=2)))
                fig2.update_layout(xaxis_title='Months', yaxis_title='P(Still Pending)',
                                   yaxis_range=[0, 1], height=500, title='Case Survival by Type')
                st.plotly_chart(fig2, use_container_width=True)

                med_data = [{'Case Type': type_labels.get(c, f'Type {c}'), 'Code': c,
                             'Median Survival (months)': round(km_by_type[c].median_survival_time_, 1)}
                            for c in selected_types]
                st.table(pd.DataFrame(med_data))

    if cox is not None:
        st.markdown("## 🔬 Cox Proportional Hazards Model")
        st.metric("Concordance Index", f"{cox.concordance_index_:.4f}")
        summary = cox.summary.copy()
        summary['hazard_ratio'] = np.exp(summary['coef'])
        summary['interpretation'] = summary['hazard_ratio'].apply(
            lambda hr: f"{'Faster' if hr > 1 else 'Slower'} resolution by {abs(hr-1)*100:.1f}%")
        st.markdown("### Hazard Ratios (HR > 1 = faster resolution)")
        display = summary[['coef', 'exp(coef)', 'p', 'interpretation']].sort_values('coef', key=abs, ascending=False)
        st.dataframe(display, use_container_width=True)

    if km_overall is None:
        st.warning("⚠️ Survival models not found. Run training pipeline first.")


# ============================================================
# PAGE 7: EXPLAINABILITY
# ============================================================
elif page == "🔍 Explainability":
    st.markdown("# 🔍 Prediction Explainability (SHAP)")
    st.markdown("Understand **why** the model predicts delays for specific cases.")
    st.markdown("---")

    shap_importance = load_shap_importance()
    shap_values, X_shap = load_shap_data()

    st.markdown("## 📊 Global Feature Importance")
    if shap_importance is not None:
        imp = shap_importance.copy()
        imp['actionable'] = imp['feature'].isin(ACTIONABLE_FEATURES)
        imp['color'] = imp['actionable'].map({True: '⚡ Actionable', False: '🔒 Non-Actionable'})

        fig = px.bar(imp.head(15), y='feature', x='mean_abs_shap', orientation='h', color='color',
                     color_discrete_map={'⚡ Actionable': '#27ae60', '🔒 Non-Actionable': '#3498db'},
                     title='Top 15 Features by Mean |SHAP| Value',
                     labels={'mean_abs_shap': 'Mean |SHAP Value|', 'feature': 'Feature'})
        fig.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

        acol1, acol2 = st.columns(2)
        with acol1:
            st.markdown("#### ⚡ Actionable Factors")
            st.markdown("*Court administrators can influence these:*")
            for _, r in imp[imp['actionable']].head(10).iterrows():
                st.markdown(f"- **{r['feature']}**: SHAP = {r['mean_abs_shap']:.4f}")
        with acol2:
            st.markdown("#### 🔒 Non-Actionable Factors")
            st.markdown("*Inherent to the case:*")
            for _, r in imp[~imp['actionable']].head(10).iterrows():
                st.markdown(f"- **{r['feature']}**: SHAP = {r['mean_abs_shap']:.4f}")

    if shap_values is not None and X_shap is not None:
        st.markdown("---")
        st.markdown("## 🐝 SHAP Summary (Beeswarm)")
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import shap as shap_lib

            fig_shap, ax = plt.subplots(figsize=(10, 8))
            shap_lib.summary_plot(shap_values.values, X_shap, feature_names=FEATURE_COLS, show=False, max_display=15)
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close()

            st.markdown("---")
            st.markdown("## 🔬 Individual Case Waterfall")
            case_idx = st.slider("Select case index", 0, len(X_shap) - 1, 0)
            fig_wf, ax_wf = plt.subplots(figsize=(10, 6))
            shap_lib.waterfall_plot(shap_values[case_idx], max_display=12, show=False)
            plt.tight_layout()
            st.pyplot(fig_wf)
            plt.close()
        except Exception as e:
            st.warning(f"SHAP visualization error: {e}")

    if shap_importance is None:
        st.warning("⚠️ SHAP data not found. Run training pipeline first.")


# ============================================================
# PAGE 8: COURT COMPARISON (NEW)
# ============================================================
elif page == "📋 Court Comparison":
    st.markdown("# 📋 Court Comparison")
    st.markdown("Compare 2–4 courts side by side on key performance metrics.")
    st.markdown("---")

    n_courts = st.slider("Number of courts to compare", 2, 4, 2)
    court_selections = []
    cols = st.columns(n_courts)

    for i in range(n_courts):
        with cols[i]:
            st.markdown(f"**Court {i+1}**")
            hier = load_court_hierarchy()
            states = hier.get("states", {})
            state_opts = {v: k for k, v in sorted(states.items(), key=lambda x: x[1])}
            sn = st.selectbox("State", sorted(state_opts.keys()), key=f"cmp_s{i}")
            sc = int(state_opts[sn])

            dd = hier.get("districts", {}).get(state_opts[sn], {})
            d_opts = {v if v else f"Dist {k}": k for k, v in sorted(dd.items(), key=lambda x: x[1])}
            dn = st.selectbox("District", sorted(d_opts.keys()), key=f"cmp_d{i}")
            dc = int(d_opts[dn])

            cd = hier.get("courts", {}).get(state_opts[sn], {}).get(d_opts[dn], {})
            c_opts = {f"{v} (#{k})" if v else f"Court #{k}": k for k, v in sorted(cd.items())}
            if c_opts:
                cl = st.selectbox("Court", list(c_opts.keys()), key=f"cmp_c{i}")
                cn = c_opts[cl]
                court_selections.append({"label": f"{sn} - {dn} #{cn}", "sc": sc, "dc": dc, "cn": cn})
            else:
                st.info("No courts")

    if len(court_selections) >= 2 and st.button("🔍 Compare Courts", type="primary"):
        # Gather data
        comparison_rows = []
        for sel in court_selections:
            data = get_court_data(sel["sc"], sel["dc"], sel["cn"])
            if data is not None:
                comparison_rows.append({
                    "Court": sel["label"],
                    "Total Cases": int(data["total_cases"]),
                    "Pending": int(data["pending_count"]),
                    "Delay Rate": data["delay_rate"],
                    "Clearance Ratio": data["clearance_ratio"],
                    "Avg Duration (mo)": data["avg_duration_months"],
                    "Pending Load": data["pending_load"],
                    "Monthly Filings": data["avg_monthly_filings"],
                })

        if comparison_rows:
            comp_df = pd.DataFrame(comparison_rows)
            st.markdown("### 📊 Metrics Comparison Table")
            st.dataframe(comp_df.style.format({
                "Delay Rate": "{:.1%}", "Clearance Ratio": "{:.3f}",
                "Avg Duration (mo)": "{:.1f}", "Pending Load": "{:.2f}",
                "Monthly Filings": "{:.0f}"
            }), use_container_width=True)

            # Radar chart
            st.markdown("### 🕸️ Performance Radar")
            radar_metrics = ["Delay Rate", "Clearance Ratio", "Avg Duration (mo)", "Pending Load"]
            # Normalize to 0-1 for radar
            norm_df = comp_df[radar_metrics].copy()
            for col in radar_metrics:
                col_max = norm_df[col].max()
                col_min = norm_df[col].min()
                rng = col_max - col_min if col_max != col_min else 1
                norm_df[col] = (norm_df[col] - col_min) / rng

            fig = go.Figure()
            colors = ['#3498db', '#e74c3c', '#27ae60', '#f39c12']
            for i, row in norm_df.iterrows():
                vals = row.tolist() + [row.tolist()[0]]  # close the polygon
                cats = radar_metrics + [radar_metrics[0]]
                fig.add_trace(go.Scatterpolar(
                    r=vals, theta=cats, fill='toself', name=comp_df.iloc[i]["Court"],
                    line_color=colors[i % len(colors)], opacity=0.6))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                              showlegend=True, height=500, title="Normalized Performance Comparison")
            st.plotly_chart(fig, use_container_width=True)

            # Yearly trends overlay
            st.markdown("### 📈 Yearly Filing Trends Overlay")
            fig_trend = go.Figure()
            for i, sel in enumerate(court_selections):
                yd = get_court_yearly_data(sel["sc"], sel["dc"], sel["cn"])
                if not yd.empty:
                    fig_trend.add_trace(go.Scatter(
                        x=yd["filing_year"], y=yd["filings_count"], mode='lines+markers',
                        name=sel["label"], line=dict(color=colors[i % len(colors)], width=2)))
            fig_trend.update_layout(xaxis_title="Year", yaxis_title="Cases Filed",
                                    height=400, title="Filing Volume Comparison")
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.warning("Could not load data for the selected courts.")


# ============================================================
# FOOTER
# ============================================================
st.sidebar.markdown("---")
st.sidebar.markdown("**JUSTICE-RX** v2.0")
st.sidebar.markdown("BTech CSE Data Science Project")
st.sidebar.caption("⚠️ For academic use only.")
st.sidebar.caption("Does not predict verdicts, guilt, or bail.")
st.sidebar.caption("Administrative delay analysis only.")
st.sidebar.caption("Data: DDL eCourts (2010-2018)")
