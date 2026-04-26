import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# ---------------- LOAD FILES ----------------
model = load_model("traffic_ann_model.h5", compile=False)
scaler = pickle.load(open("traffic_scaler.pkl", "rb"))
feature_columns = pickle.load(open("feature_columns.pkl", "rb"))

st.set_page_config(page_title="Traffic Prediction", layout="centered")

st.title("🚦 Traffic Volume Prediction")

st.markdown("Select the conditions below to predict traffic volume.")

# ---------------- INPUT SECTION ----------------

holiday = st.selectbox(
    "Holiday",
    ["None", "Labor Day", "Christmas Day", "Thanksgiving Day"]
)

weather_main = st.selectbox(
    "Weather Main",
    ["Clear", "Clouds", "Rain", "Snow", "Mist"]
)

weather_description = st.selectbox(
    "Weather Description",
    ["clear sky", "few clouds", "light rain", "snow"]
)

hour = st.selectbox("Hour", list(range(0, 24)))
day = st.selectbox("Day", list(range(1, 32)))
month = st.selectbox("Month", list(range(1, 13)))
dayofweek = st.selectbox("Day of Week (0=Mon, 6=Sun)", list(range(0, 7)))

# ---------------- PREPARE INPUT ----------------

# Create empty dictionary with all model features
input_dict = dict.fromkeys(feature_columns, 0)

# Default numeric values (since we hide them from user)
if "temp" in input_dict:
    input_dict["temp"] = 25
if "rain_1h" in input_dict:
    input_dict["rain_1h"] = 0
if "snow_1h" in input_dict:
    input_dict["snow_1h"] = 0
if "clouds_all" in input_dict:
    input_dict["clouds_all"] = 20

# Time features
if "hour" in input_dict:
    input_dict["hour"] = hour
if "day" in input_dict:
    input_dict["day"] = day
if "month" in input_dict:
    input_dict["month"] = month
if "dayofweek" in input_dict:
    input_dict["dayofweek"] = dayofweek

# One-hot encoding manually
holiday_col = f"holiday_{holiday}"
weather_main_col = f"weather_main_{weather_main}"
weather_desc_col = f"weather_description_{weather_description}"

if holiday_col in input_dict:
    input_dict[holiday_col] = 1

if weather_main_col in input_dict:
    input_dict[weather_main_col] = 1

if weather_desc_col in input_dict:
    input_dict[weather_desc_col] = 1

# Convert to array
input_array = np.array([list(input_dict.values())])

# ---------------- PREDICTION ----------------

if st.button("Predict Traffic Volume"):

    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)

    traffic_value = int(prediction[0][0])

    st.success(f"🚗 Predicted Traffic Volume: {traffic_value}")

    # Traffic level indicator
    if traffic_value < 2000:
        st.info("🟢 Traffic Level: Low")
    elif traffic_value < 4000:
        st.warning("🟡 Traffic Level: Medium")
    else:
        st.error("🔴 Traffic Level: High")