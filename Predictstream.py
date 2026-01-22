import streamlit as st
import numpy as np
import requests
import joblib
from collections import deque

from tensorflow.keras.models import load_model
import time

# ---------------- PAGE CONFIG (FIRST) ----------------
st.set_page_config(page_title="Gyro Live Prediction", layout="centered")

# ---------------- CONFIG ----------------
SEQ_LEN = 10
PHY_URL = "http://192.168.1.3:8080/get?gyrX&gyrY&gyrZ"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_resources():
    model = load_model(
        r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\Streamlit\gyro_cnn_lstm_model.h5"
    )
    scaler = joblib.load(
        r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\Streamlit\scaler.save"
    )
    return model, scaler

model, scaler = load_resources()

# ---------------- SESSION STATE ----------------
if "run" not in st.session_state:
    st.session_state.run = False

if "gyro_window" not in st.session_state:
    st.session_state.gyro_window = deque(maxlen=SEQ_LEN)

# ---------------- FUNCTIONS ----------------
def get_live_gyro():
    try:
        r = requests.get(PHY_URL, timeout=1)
        buf = r.json()["buffer"]
        gx = buf["gyrX"]["buffer"][-1]
        gy = buf["gyrY"]["buffer"][-1]
        gz = buf["gyrZ"]["buffer"][-1]
        return [gx, gy, gz]
    except Exception:
        return None


def real_time_predict(window):
    window = scaler.transform(window)
    window = np.expand_dims(window, axis=0)
    pred = model.predict(window, verbose=0)
    return np.argmax(pred)


import base64
import streamlit as st

def set_bg_image(image_path):
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(
            circle at 30% 20%,
            #1e3c72 0%,
            #162a4a 35%,
            #0b1d3a 60%,
            #050f26 100%
        );
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ✅ YOUR WINDOWS IMAGE PATH
set_bg_image(
    r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\Streamlit\Background.JPG"
)

st.set_page_config(page_title="Gyro Live Prediction", layout="centered")

set_bg_image(
    r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\Streamlit\Background.JPG"
)



# ---------------- UI ----------------

st.markdown(
    """
    <h1 style="
        color: white;
        text-align: center;
        font-size: 48px;
        font-weight: 800;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.7);
    ">
        📱 Live Gyroscope Prediction
    </h1>
    """,
    unsafe_allow_html=True
)


# ----------- BUTTON STYLES -----------
st.markdown(
    """
<style>
div.stButton > button {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    font-size: 22px;
    font-weight: bold;
    padding: 14px 40px;
    border-radius: 30px;
    border: none;
    box-shadow: 0px 6px 15px rgba(0,0,0,0.3);
    transition: 0.3s;
}

div.stButton > button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg, #dd2476, #ff512f);
}
</style>
""",
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)
with col1:
    start = st.button("🚀 START LIVE PREDICTION")
with col2:
    stop = st.button("⛔ STOP")

if start:
    st.session_state.run = True

if stop:
    st.session_state.run = False

status = st.empty()
values_box = st.empty()
pred_box = st.empty()

# ---------------- MAIN LOGIC ----------------
if st.session_state.run:
    status.success("Connected. Reading live data...")
    status.markdown(
    """
    <div style="
        color: white;
        background: rgba(0,200,83,0.30);
        padding: 14px;
        border-radius: 12px;
        font-size: 18px;
        text-align: center;
        font-weight: 600;
        box-shadow: 0 0 12px rgba(0,0,0,0.6);
    ">
        ✅ Connected. Reading live data...
    </div>
    """,
    unsafe_allow_html=True
)

    gyro = get_live_gyro()

    if gyro is not None:
        st.session_state.gyro_window.append(gyro)
        values_box.info(
            f"Gyro → X: {gyro[0]:.3f} | Y: {gyro[1]:.3f} | Z: {gyro[2]:.3f}"
        )

    if len(st.session_state.gyro_window) == SEQ_LEN:
        window_np = np.array(st.session_state.gyro_window)
        label = real_time_predict(window_np)

        pred_box.markdown(
            f"""
            <div style="
                font-size:48px;
                font-weight:bold;
                color:#00C853;
                text-align:center;
            ">
                ✅ Predicted Number: {label}
            </div>
            """,
            unsafe_allow_html=True,
        )

    time.sleep(0.2)
    st.rerun()
else:
    status.markdown(
    """
    <div style="
        color: white;
        background: rgba(255,165,0,0.25);
        padding: 14px;
        border-radius: 10px;
        font-size: 18px;
        text-align: center;
        font-weight: 600;
        box-shadow: 0 0 10px rgba(0,0,0,0.6);
    ">
        ⚠️ Click <b>Start Live Prediction</b> to begin
    </div>
    """,
    unsafe_allow_html=True
)

