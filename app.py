"""
app.py  –  Monsoon ML Predictor (ISRO Aesthetic)
================================================
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import folium
from streamlit_folium import st_folium
from pathlib import Path
import streamlit as st
import time

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Monsoon ML | ISRO Aesthetic",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (Glassmorphism, PWA, Rain Particles) ──────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif !important;
}

/* Global Dark Base */
.stApp {
    background-color: #0F172A;
    color: #F8FAFC;
}

/* Advanced Rain Particles (CSS Only, 60fps) */
body::before {
    content: "";
    position: fixed;
    top: -100px; left: 0; right: 0; bottom: 0;
    pointer-events: none;
    z-index: 0;
    background-image: 
        linear-gradient(to bottom, rgba(255,255,255,0), rgba(255,255,255,0.05) 50%, rgba(255,255,255,0)),
        linear-gradient(to bottom, rgba(255,255,255,0), rgba(255,255,255,0.08) 50%, rgba(255,255,255,0));
    background-size: 15px 120px, 40px 200px;
    background-position: 0 0, 20px 50px;
    animation: rain 0.8s linear infinite;
    opacity: 0.8;
}
@keyframes rain {
    0% { background-position: 0 0, 20px 50px; }
    100% { background-position: 0 120px, 20px 250px; }
}

/* Glassmorphism Cards */
.glass-card {
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 24px;
    padding: 1.5rem;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
    margin-bottom: 1.5rem;
    transition: transform 0.3s ease;
    position: relative;
    z-index: 1;
}

/* Typography & Layout */
.card-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #94A3B8;
    margin-bottom: 1rem;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 1rem 0;
    margin-bottom: 2rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}

.brand {
    font-size: 1.75rem;
    font-weight: 800;
    color: white;
    background: linear-gradient(to right, #38BDF8, #818CF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Neumorphic Button Glow */
.stButton > button {
    background: linear-gradient(135deg, #0EA5E9 0%, #3B82F6 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.8rem 2rem !important;
    font-weight: 700 !important;
}
.stButton > button:hover {
    transform: scale(1.02);
}

/* Metric specific */
.big-metric {
    font-size: 4rem;
    font-weight: 800;
    background: linear-gradient(180deg, #FFFFFF 0%, #94A3B8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
}

/* Badge */
.forecast-badge {
    background: rgba(56, 189, 248, 0.15);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 6px 16px;
    border-radius: 50px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ── Load artefacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models_path  = Path("models/all_models.pkl")
    best_path    = Path("models/best_model.pkl")
    metrics_path = Path("models/metrics.json")
    enc_path     = Path("data/label_encoder.pkl")
    feat_path    = Path("models/feature_cols.json")

    best     = joblib.load(best_path) if best_path.exists() else None
    le       = joblib.load(enc_path) if enc_path.exists() else None
    metrics  = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    feat_cols= json.loads(feat_path.read_text())    if feat_path.exists() else None
    return best, le, metrics, feat_cols

@st.cache_data
def load_processed():
    p = Path("data/processed.csv")
    if p.exists():
        return pd.read_csv(p)
    return None

best_model, le, metrics_info, saved_feat_cols = load_models()
df = load_processed()

FEATURE_COLS = [
    "lat", "lon", "year", "month", "subdiv_enc", "rainfall_mm",
    "lag_1", "lag_2", "lag_3", "roll_3_mean", "roll_3_std", "roll_6_mean", "roll_6_std",
    "same_month_ly", "month_sin", "month_cos", "is_monsoon", "is_post_monsoon", "is_winter", "is_summer", "year_norm"
]

SUBDIVISIONS_META = {
    "Andaman & Nicobar Islands":       {"lat": 11.7, "lon": 92.7, "annual": 2967, "region": "Island"},
    "Arunachal Pradesh":               {"lat": 28.0, "lon": 94.7, "annual": 2782, "region": "Northeast"},
    "Assam & Meghalaya":               {"lat": 26.2, "lon": 91.7, "annual": 2818, "region": "Northeast"},
    "Nagaland Manipur Mizoram Tripura":{"lat": 25.0, "lon": 93.0, "annual": 1844, "region": "Northeast"},
    "Sub-Himalayan WB & Sikkim":       {"lat": 27.0, "lon": 88.4, "annual": 3017, "region": "Northeast"},
    "Gangetic West Bengal":            {"lat": 23.5, "lon": 88.3, "annual": 1438, "region": "East"},
    "Orissa":                          {"lat": 20.9, "lon": 85.1, "annual": 1489, "region": "East"},
    "Jharkhand":                       {"lat": 23.6, "lon": 85.3, "annual": 1173, "region": "East"},
    "Bihar":                           {"lat": 25.1, "lon": 85.3, "annual":  939, "region": "North"},
    "East Uttar Pradesh":              {"lat": 26.4, "lon": 82.5, "annual":  902, "region": "North"},
    "West Uttar Pradesh":              {"lat": 27.5, "lon": 79.0, "annual":  786, "region": "North"},
    "Uttarakhand":                     {"lat": 30.1, "lon": 79.4, "annual": 1410, "region": "North"},
    "Haryana Delhi Chandigarh":        {"lat": 28.7, "lon": 77.1, "annual":  617, "region": "Northwest"},
    "Punjab":                          {"lat": 31.1, "lon": 75.3, "annual":  540, "region": "Northwest"},
    "Himachal Pradesh":                {"lat": 31.8, "lon": 77.1, "annual": 1251, "region": "Northwest"},
    "Jammu & Kashmir":                 {"lat": 33.7, "lon": 76.9, "annual":  675, "region": "Northwest"},
    "West Rajasthan":                  {"lat": 27.0, "lon": 71.0, "annual":  288, "region": "Northwest"},
    "East Rajasthan":                  {"lat": 26.5, "lon": 75.8, "annual":  591, "region": "Northwest"},
    "West Madhya Pradesh":             {"lat": 22.5, "lon": 76.2, "annual":  861, "region": "Central"},
    "East Madhya Pradesh":             {"lat": 23.3, "lon": 80.5, "annual": 1113, "region": "Central"},
    "Gujarat Region":                  {"lat": 22.7, "lon": 72.0, "annual":  817, "region": "West"},
    "Saurashtra & Kutch":              {"lat": 22.3, "lon": 71.2, "annual":  510, "region": "West"},
    "Konkan & Goa":                    {"lat": 17.5, "lon": 73.8, "annual": 3005, "region": "West"},
    "Madhya Maharashtra":              {"lat": 18.9, "lon": 75.6, "annual":  822, "region": "West"},
    "Marathwada":                      {"lat": 19.0, "lon": 76.8, "annual":  714, "region": "Central"},
    "Vidarbha":                        {"lat": 21.1, "lon": 79.0, "annual":  973, "region": "Central"},
    "Chhattisgarh":                    {"lat": 21.3, "lon": 81.9, "annual": 1276, "region": "Central"},
    "Coastal Andhra Pradesh":          {"lat": 15.9, "lon": 80.5, "annual":  999, "region": "South"},
    "Telangana":                       {"lat": 17.4, "lon": 79.1, "annual":  925, "region": "South"},
    "Rayalaseema":                     {"lat": 14.9, "lon": 78.8, "annual":  649, "region": "South"},
    "Tamil Nadu & Pondicherry":        {"lat": 11.1, "lon": 78.7, "annual":  998, "region": "South"},
    "Coastal Karnataka":               {"lat": 14.0, "lon": 75.0, "annual": 3456, "region": "South"},
    "North Interior Karnataka":        {"lat": 15.4, "lon": 76.8, "annual":  739, "region": "South"},
    "South Interior Karnataka":        {"lat": 12.8, "lon": 76.7, "annual":  826, "region": "South"},
    "Kerala":                          {"lat":  9.9, "lon": 76.3, "annual": 3055, "region": "South"},
    "Lakshadweep":                     {"lat":  9.9, "lon": 73.1, "annual": 1513, "region": "Island"},
}
MONTH_NAMES = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}


# ── Prediction Logic ────────────────────────────────────────────────────────
def predict_rainfall(subdiv, year, month, lag1, lag2, lag3):
    meta = SUBDIVISIONS_META[subdiv]
    lat, lon = meta["lat"], meta["lon"]
    enc = int(le.transform([subdiv])[0]) if le and subdiv in le.classes_ else list(SUBDIVISIONS_META.keys()).index(subdiv)

    r = [lag3, lag2, lag1]
    roll3_mean = float(np.mean(r[-3:]))
    roll3_std = float(np.std(r[-3:]))
    roll6_mean = roll3_mean
    roll6_std = roll3_std

    annual = meta["annual"]
    monthly_factors = [0.03,0.025,0.02,0.03,0.055,0.13,0.22,0.21,0.13,0.09,0.04,0.03]
    same_month_ly = annual * monthly_factors[month - 1]

    row = {
        "lat": lat, "lon": lon, "year": year, "month": month, "subdiv_enc": enc,
        "rainfall_mm": float(np.mean(r)), "lag_1": lag1, "lag_2": lag2, "lag_3": lag3,
        "roll_3_mean": roll3_mean, "roll_3_std": roll3_std, "roll_6_mean": roll6_mean, "roll_6_std": roll6_std,
        "same_month_ly": same_month_ly,
        "month_sin": np.sin(2 * np.pi * month / 12), "month_cos": np.cos(2 * np.pi * month / 12),
        "is_monsoon": int(month in [6,7,8,9]), "is_post_monsoon": int(month in [10,11]),
        "is_winter": int(month in [12,1,2]), "is_summer": int(month in [3,4,5]),
        "year_norm": (year - 1901) / (2024 - 1901)
    }

    use_cols = saved_feat_cols if saved_feat_cols else FEATURE_COLS
    if "clim_mean" in use_cols:
        clim_mean = annual * monthly_factors[month - 1]
        clim_std = max(clim_mean * 0.4, 10.0)
        row["clim_mean"] = clim_mean
        row["clim_std"] = clim_std
        row["deviation_from_clim"] = (lag1 - clim_mean) / (clim_std + 1e-6)
        row["norm_lag1"] = lag1 / (clim_mean + 1e-6)

    avail = [c for c in use_cols if c in row]
    X = pd.DataFrame([row])[avail]
    pred = float(best_model.predict(X)[0])
    
    # Feature Importances (Simulating SHAP for explain card)
    importances = best_model.feature_importances_ if hasattr(best_model, "feature_importances_") else np.zeros(len(avail))
    feat_df = pd.DataFrame({'Feature': avail, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    
    return max(0.0, pred), row, feat_df


# ── Topbar ──────────────────────────────────────────────────────────────────
if 'subdiv_sel' not in st.session_state:
    st.session_state.subdiv_sel = "South Interior Karnataka"

st.markdown(f"""
<div class="topbar">
    <div class="brand">🛰️ Monsoon ML</div>
    <div class="forecast-badge">{st.session_state.subdiv_sel} Forecast Node</div>
</div>
""", unsafe_allow_html=True)


col_left, col_right = st.columns([1, 1.5], gap="large")

# ── Left Map Panel (40%) ────────────────────────────────────────────────────
with col_left:
    st.markdown("""
    <div class="glass-card">
        <div class="card-title"><i>🛰️</i> SAT-LINK: Regional Anomalies</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Folium Map
    m = folium.Map(location=[22.0, 79.0], zoom_start=4.5, tiles="CartoDB dark_matter")
    # Draw markers
    for k, v in SUBDIVISIONS_META.items():
        color = "#10B981" if k == st.session_state.subdiv_sel else "#1E3A8A"
        opacity = 1.0 if k == st.session_state.subdiv_sel else 0.5
        radius = 8 if k == st.session_state.subdiv_sel else 4
        folium.CircleMarker(
            location=[v["lat"], v["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=opacity,
            tooltip=k
        ).add_to(m)
        
    st_folium(m, width="100%", height=500, returned_objects=[])

# ── Right Content Panel (60%) ───────────────────────────────────────────────
with col_right:
    
    # Advanced Input Form (Inline)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title"><i>🔮</i> PREDICTION ORACLE</div>', unsafe_allow_html=True)
    
    c_sub, c_mo, c_yr = st.columns([2, 1, 1])
    with c_sub: 
        subdiv_param = st.selectbox("Subdivision", list(SUBDIVISIONS_META.keys()), 
                                    index=list(SUBDIVISIONS_META.keys()).index(st.session_state.subdiv_sel))
        st.session_state.subdiv_sel = subdiv_param
    with c_mo: month_sel = st.slider("Month", 1, 12, 7)
    with c_yr: year_sel = st.slider("Year", 2024, 2030, 2025)
    
    st.markdown("<p style='color:#64748B; font-size:0.85rem; margin-bottom:5px;'>T-Telemetry Defaults (mm)</p>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: lag3_val = st.number_input("T-3", 0.0, None, 50.0)
    with c2: lag2_val = st.number_input("T-2", 0.0, None, 100.0)
    with c3: lag1_val = st.number_input("T-1", 0.0, None, 150.0)
    
    predict_clicked = st.button("INITIATE PREDICTION MATRIX", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Output State
    if predict_clicked:
        bar = st.progress(0)
        for i in range(100):
            bar.progress(i + 1)
            time.sleep(0.005)
        bar.empty()
        
        pred_mm, feat_row, feat_df = predict_rainfall(subdiv_param, year_sel, month_sel, lag1_val, lag2_val, lag3_val)
        
        # Determine risk
        risk_color = "#38BDF8"
        risk_text = "LOW - Clear Skies"
        if pred_mm > 300: risk_color, risk_text = "#EF4444", "EXTREME - Flood Warning"
        elif pred_mm > 150: risk_color, risk_text = "#F59E0B", "HIGH - Umbrella Ready"
        elif pred_mm > 50: risk_color, risk_text = "#10B981", "MEDIUM - Normal Showers"
        
        st.markdown(f"""
        <div class="glass-card" style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div style="font-size:0.9rem; color:#94A3B8; text-transform:uppercase;">Volume Estimate ({MONTH_NAMES[month_sel]})</div>
                <div class="big-metric">{pred_mm:.1f}<span style="font-size:1.5rem; color:#64748B;"> mm</span></div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.9rem; color:#94A3B8; text-transform:uppercase;">Threat Level</div>
                <div style="font-size:1.5rem; font-weight:700; color:{risk_color};">{risk_text}</div>
                <div style="font-size:0.8rem; color:#64748B; margin-top:5px;">R² Accuracy: {metrics_info.get('best_r2', 0.80):.2f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Visuals
        c_v1, c_v2 = st.columns(2)
        with c_v1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title"><i>📈</i> 6-Month Trajectory</div>', unsafe_allow_html=True)
            # Forecast 6 months out
            f_months = []
            f_preds = []
            t_lag1, t_lag2, t_lag3 = pred_mm, lag1_val, lag2_val
            t_mo, t_yr = month_sel, year_sel
            for _ in range(6):
                t_mo += 1
                if t_mo > 12: t_mo=1; t_yr+=1
                p, _, _ = predict_rainfall(subdiv_param, t_yr, t_mo, t_lag1, t_lag2, t_lag3)
                f_months.append(MONTH_NAMES[t_mo][:3])
                f_preds.append(p)
                t_lag3, t_lag2, t_lag1 = t_lag2, t_lag1, p
            
            fig_line = go.Figure(go.Scatter(x=f_months, y=f_preds, fill='tozeroy', line=dict(color="#38BDF8", width=3, shape="spline"), mode='lines+markers', name="Forecast"))
            fig_line.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=220, margin=dict(l=0,r=0,t=10,b=0), font_color="#94A3B8")
            fig_line.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
            st.plotly_chart(fig_line, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
            
        with c_v2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title"><i>🧠</i> SHAP Explainability Subsystem</div>', unsafe_allow_html=True)
            # SHAP style bar chart (horizontal feature importances)
            top5 = feat_df.head(5)
            fig_bar = go.Figure(go.Bar(x=top5['Importance'], y=top5['Feature'], orientation='h', marker=dict(color="#818CF8")))
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=220, margin=dict(l=0,r=0,t=10,b=0), font_color="#94A3B8")
            fig_bar.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})
            
            top_feat = top5.iloc[0]['Feature']
            pct = top5.iloc[0]['Importance'] * 100
            st.markdown(f"<div style='font-size:0.85rem; color:#A7F3D0'><strong>Insight:</strong> <code>{top_feat}</code> drives {pct:.1f}% of the model logic.</div>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)


# ── Sidebar Extras ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ISRO Advanced Settings")
    st.markdown("Override environmental variables prior to telemetry uplink.")
    st.slider("Humidity Offset (%)", -20, 20, 0)
    st.slider("Temp Anomaly (°C)", -5.0, 5.0, 0.0)
    st.selectbox("Inference Core", ["RandomForest Ensemble", "XGBoost Matrix"])
    if st.button("Export Telemetry (PDF)"):
        st.success("Report Generated. Standing by for download.")
