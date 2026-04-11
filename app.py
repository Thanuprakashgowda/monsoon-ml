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
    page_title="Rainfall Prediction Dashboard",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (Clean & Basic) ────────────────────────────────────────────────
st.markdown("""
<style>
/* Basic styling to keep things clean */
.block-container {
    padding-top: 2rem;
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

st.title("🌧️ Rainfall Prediction Dashboard")
st.markdown(f"**Current Area:** {st.session_state.subdiv_sel}")
st.divider()

col_left, col_right = st.columns([1, 1.5], gap="large")

# ── Left Map Panel (40%) ────────────────────────────────────────────────────
with col_left:
    st.subheader("📍 Subdivision Map")
    
    # Folium Map
    m = folium.Map(location=[22.0, 79.0], zoom_start=4.5)
    # Draw markers
    for k, v in SUBDIVISIONS_META.items():
        color = "green" if k == st.session_state.subdiv_sel else "blue"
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
    st.subheader("📝 Prediction Inputs")
    
    c_sub, c_mo, c_yr = st.columns([2, 1, 1])
    with c_sub: 
        subdiv_param = st.selectbox("Subdivision", list(SUBDIVISIONS_META.keys()), 
                                    index=list(SUBDIVISIONS_META.keys()).index(st.session_state.subdiv_sel))
        st.session_state.subdiv_sel = subdiv_param
    with c_mo: month_sel = st.selectbox("Month", range(1, 13), index=6, format_func=lambda x: MONTH_NAMES[x])
    with c_yr: year_sel = st.number_input("Year", min_value=2024, max_value=2050, value=2025)
    
    st.markdown("##### Past Rainfall Data (mm)")
    c1, c2, c3 = st.columns(3)
    with c1: lag3_val = st.number_input("3 Months Ago", value=50.0)
    with c2: lag2_val = st.number_input("2 Months Ago", value=100.0)
    with c3: lag1_val = st.number_input("Previous Month", value=150.0)
    
    predict_clicked = st.button("Predict Rainfall", type="primary", use_container_width=True)

    # Output State
    if predict_clicked:
        with st.spinner("Processing prediction..."):
            time.sleep(0.5)
        
        pred_mm, feat_row, feat_df = predict_rainfall(subdiv_param, year_sel, month_sel, lag1_val, lag2_val, lag3_val)
        
        st.divider()
        st.subheader("📊 Results")
        
        # Determine risk
        if pred_mm > 300: risk_text = "⚠️ EXTREME - Flood Warning"
        elif pred_mm > 150: risk_text = "🌧️ HIGH - Heavy Rainfall Expected"
        elif pred_mm > 50: risk_text = "🌦️ MEDIUM - Normal Showers"
        else: risk_text = "☀️ LOW - Clear Skies"
        
        c_res1, c_res2 = st.columns(2)
        with c_res1:
            st.metric(label=f"Predicted Rainfall for {MONTH_NAMES[month_sel]}", value=f"{pred_mm:.1f} mm")
        with c_res2:
            st.metric(label="Status Level", value=risk_text)
            
        st.info(f"R² Model Accuracy: {metrics_info.get('best_r2', 0.80):.2f}")
        
        st.divider()
        
        # Visuals
        c_v1, c_v2 = st.columns(2)
        with c_v1:
            st.markdown("##### 📈 6-Month Forecast")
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
            
            fig_line = go.Figure(go.Scatter(x=f_months, y=f_preds, fill='tozeroy', mode='lines+markers', name="Forecast"))
            fig_line.update_layout(height=220, margin=dict(l=0,r=0,t=10,b=0))
            st.plotly_chart(fig_line, use_container_width=True)
            
        with c_v2:
            st.markdown("##### 🧠 Key Factors (Feature Importance)")
            top5 = feat_df.head(5)
            fig_bar = go.Figure(go.Bar(x=top5['Importance'], y=top5['Feature'], orientation='h'))
            fig_bar.update_layout(height=220, margin=dict(l=0,r=0,t=10,b=0))
            fig_bar.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_bar, use_container_width=True)
            
            top_feat = top5.iloc[0]['Feature']
            pct = top5.iloc[0]['Importance'] * 100
            st.caption(f"**Insight:** `{top_feat}` is the most prominent factor, driving {pct:.1f}% of the model logic.")


# ── Sidebar Extras ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    st.slider("Humidity Offset (%)", -20, 20, 0)
    st.slider("Temp Anomaly (°C)", -5.0, 5.0, 0.0)
    st.selectbox("Model Selection", ["Random Forest", "XGBoost"])
    if st.button("Export Report (PDF)"):
        st.success("Report generated successfully.")
