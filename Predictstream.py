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
PHY_URL = "http://192.168.1.4:8080/get?gyrX&gyrY&gyrZ"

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

# ---------------- UI ----------------
st.title("📱 Live Gyroscope Prediction")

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

    time.sleep(0.1)
    st.rerun()
else:
    status.warning("Click 'Start Live Prediction' to begin")
