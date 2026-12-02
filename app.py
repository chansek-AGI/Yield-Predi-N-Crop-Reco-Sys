"""Streamlit app: Crop Recommendation + Yield Prediction.   Run: streamlit run app.py"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import joblib
import pandas as pd
import streamlit as st
from config import *
from utils import fetch_nasa_power

st.set_page_config(page_title="Crop Recommendation & Yield Prediction", page_icon="🌾", layout="wide")


@st.cache_resource
def load_models():
    crop = joblib.load(MODEL_DIR / "crop_model.joblib")
    yld = joblib.load(MODEL_DIR / "yield_model.joblib")
    meta = json.load(open(MODEL_DIR / "yield_meta.json"))
    ranges = pd.read_csv(MODEL_DIR / "crop_ranges.csv", index_col=0)
    return crop, yld, meta, ranges


def read_json(name):
    p = REPORT_DIR / name
    return json.load(open(p)) if p.exists() else None


if not (MODEL_DIR / "crop_model.joblib").exists():
    st.error("Models not found. Run `python run_all.py` first.")
    st.stop()

crop_model, yield_model, meta, ranges = load_models()

st.title("🌾 Yield Prediction & Crop Recommendation System (from Group-20)")
st.caption("Using weather and soil data")
cm = read_json("crop_metrics.json")
if cm and cm["data_source"] == "synthetic":
    st.warning("Models were trained on SYNTHETIC demo data. Add the real datasets to `data/` "
               "and re-run `python run_all.py` for real results.")

tab1, tab2, tab3, tab4 = st.tabs(["🌱 Crop Recommendation", "📈 Yield Prediction", "📊 Model Performance", "ℹ️ About & Data"])

# ---------------------------------------------------------------- crop recommendation
with tab1:
    st.subheader("Which crop should I grow?")
    with st.expander("Optional: auto-fill weather from NASA POWER (needs internet)"):
        c1, c2, c3 = st.columns([1, 1, 1])
        lat = c1.number_input("Latitude", value=17.38, format="%.4f")
        lon = c2.number_input("Longitude", value=78.48, format="%.4f")
        if c3.button("Fetch weather"):
            w = fetch_nasa_power(lat, lon)
            if w:
                st.session_state.update({"t": w["temperature"], "h": w["humidity"], "r": w["rainfall"]})
                st.success(f"Temperature {w['temperature']} °C, humidity {w['humidity']} %, "
                           f"rainfall {w['rainfall']} mm/month (long-term average)")
            else:
                st.error("Could not fetch weather. Enter values manually.")

    col = st.columns(3)
    N = col[0].slider("Nitrogen (N) kg/ha", 0, 140, 60)
    P = col[1].slider("Phosphorus (P) kg/ha", 5, 145, 45)
    K = col[2].slider("Potassium (K) kg/ha", 5, 205, 40)
    col = st.columns(4)
    temp = col[0].slider("Temperature (°C)", 8.0, 44.0, float(st.session_state.get("t", 25.0)))
    hum = col[1].slider("Humidity (%)", 14.0, 100.0, float(st.session_state.get("h", 70.0)))
    ph = col[2].slider("Soil pH", 3.5, 9.9, 6.5)
    rain = col[3].slider("Rainfall (mm/month)", 20.0, 300.0, float(st.session_state.get("r", 100.0)))

    if st.button("Recommend crop", type="primary"):
        x = pd.DataFrame([[N, P, K, temp, hum, ph, rain]], columns=CROP_FEATURES)
        proba = pd.Series(crop_model.predict_proba(x)[0], index=crop_model.classes_).sort_values(ascending=False)
        top = proba.head(3)
        st.success(f"Recommended crop: **{top.index[0].title()}**  (confidence {top.iloc[0]*100:.1f}%)")
        c1, c2 = st.columns(2)
        c1.write("Top 3 suggestions")
        c1.bar_chart(top.rename("probability"))
        r = ranges.loc[top.index[0]]
        c2.write(f"Typical growing conditions for {top.index[0]}")
        c2.dataframe(pd.DataFrame({"min": [r[f"{f}_min"] for f in CROP_FEATURES],
                                   "mean": [r[f"{f}_mean"] for f in CROP_FEATURES],
                                   "max": [r[f"{f}_max"] for f in CROP_FEATURES],
                                   "your input": [N, P, K, temp, hum, ph, rain]}, index=CROP_FEATURES))

# ---------------------------------------------------------------- yield prediction
with tab2:
    st.subheader("How much yield can I expect?")
    c = st.columns(3)
    area = c[0].selectbox("Country / Area", meta["areas"])
    item = c[1].selectbox("Crop", meta["items"])
    year = c[2].number_input("Year", meta["year_min"], 2100, meta["year_max"])
    c = st.columns(3)
    rain_y = c[0].number_input("Average rainfall (mm/year)", 0.0, 6000.0, float(sum(meta["rain_range"]) / 2))
    pest = c[1].number_input("Pesticides (tonnes)", 0.0, 500000.0, float(sum(meta["pest_range"]) / 4))
    temp_y = c[2].number_input("Average temperature (°C)", -5.0, 45.0, float(sum(meta["temp_range"]) / 2))
    hectares = st.number_input("Field area (hectares) - for total production estimate", 0.1, 100000.0, 1.0)

    if st.button("Predict yield", type="primary"):
        x = pd.DataFrame([[area, item, year, rain_y, pest, temp_y]], columns=YIELD_CAT + YIELD_NUM)
        y = float(yield_model.predict(x)[0])
        c1, c2 = st.columns(2)
        c1.metric("Predicted yield", f"{y:.2f} t/ha")
        c2.metric(f"Estimated production for {hectares:g} ha", f"{y*hectares:,.1f} tonnes")
        # sensitivity to rainfall
        sweep = pd.DataFrame({"rainfall": [rain_y * f for f in (0.6, 0.8, 1.0, 1.2, 1.4)]})
        sweep["yield_t_ha"] = [float(yield_model.predict(
            pd.DataFrame([[area, item, year, r, pest, temp_y]], columns=YIELD_CAT + YIELD_NUM))[0]) for r in sweep.rainfall]
        st.write("What if rainfall changes?")
        st.line_chart(sweep.set_index("rainfall"))

# ---------------------------------------------------------------- performance
with tab3:
    st.subheader("Model comparison")
    for key, title in (("crop_metrics.json", "Crop recommendation (classification)"),
                       ("yield_metrics.json", "Yield prediction (regression)")):
        m = read_json(key)
        if m:
            st.write(f"**{title}** — best model: `{m['best_model']}`, data: {m['data_source']} ({m['rows']} rows)")
            st.dataframe(pd.DataFrame(m["results"]).T)
    imgs = [("crop_model_comparison.png", "Crop model accuracy"), ("crop_feature_importance.png", "Crop feature importance"),
            ("crop_confusion_matrix.png", "Crop confusion matrix"), ("yield_model_comparison.png", "Yield model R²"),
            ("yield_actual_vs_pred.png", "Yield: actual vs predicted")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(imgs):
        if (REPORT_DIR / f).exists():
            cols[i % 2].image(str(REPORT_DIR / f), caption=cap)

# ---------------------------------------------------------------- about
with tab4:
    st.markdown("""
**Data sources:** Kaggle Crop Recommendation Dataset · Kaggle Crop Yield Prediction Dataset (FAO/World Bank) ·
FAOSTAT · ICRISAT District Level Database · data.gov.in · Soil Health Card portal · NASA POWER · IMD · ISRIC SoilGrids · ERA5

**Disclaimer:** predictions are decision-support estimates, not guarantees. Confirm with local agricultural
experts and a soil test before making decisions.
""")
