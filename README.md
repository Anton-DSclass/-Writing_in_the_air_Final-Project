
# 📱 Gyroscope Activity Classification using CNN + LSTM

This project trains a deep learning model using **gyroscope sensor data** (`gyrX, gyrY, gyrZ`) to classify activities and then performs **real-time prediction** using live sensor data from a mobile phone.

---

## 🔹 1. Import Required Libraries

```python
import os
import numpy as np
import pandas as pd
```

* `os` → handle file paths
* `numpy` → numerical operations
* `pandas` → read and merge CSV files

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
```

* `StandardScaler` → normalize sensor values
* `train_test_split` → split dataset into training & testing
* `classification_report`, `confusion_matrix` → evaluate model performance

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, GRU, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
```

* TensorFlow/Keras → build and train deep learning model
* `Conv1D` → extract temporal features
* `LSTM` → learn long-term motion patterns

---

## 🔹 2. Load and Merge CSV Files

```python
data_path = r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\Cleaned data"
```

* Path where cleaned gyroscope CSV files are stored

```python
dfs = []
for i in range(10):   # 000 to 009
    file = os.path.join(data_path, f"{i:03d}.csv")
    df = pd.read_csv(file)
    dfs.append(df)
```

* Reads `000.csv` to `009.csv`
* Stores each file as a DataFrame

```python
data = pd.concat(dfs, ignore_index=True)
print(data.shape)
```

* Merges all CSV files into a single dataset

---

## 🔹 3. Feature Selection & Labels

```python
feature_cols = ["gyrX", "gyrY", "gyrZ"]
X = data[feature_cols].values
y = data["label"].values
```

* `X` → gyroscope features
* `y` → activity labels

---

## 🔹 4. Data Normalization

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

* Normalizes sensor values
* Improves training stability

---

## 🔹 5. Create Time Sequences (Sliding Window)

```python
SEQ_LEN = 100
```

* Each input sample contains **100 time steps**

```python
def create_sequences(X, y, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return np.array(X_seq), np.array(y_seq)
```

* Converts raw data into **3D format**
* Shape: `(samples, timesteps, features)`

```python
X_seq, y_seq = create_sequences(X_scaled, y, SEQ_LEN)
print(X_seq.shape)
```

* Final shape → `(N, 100, 3)`

---

## 🔹 6. Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, random_state=42, stratify=y_seq
)
```

* 80% training, 20% testing
* `stratify=y_seq` keeps class balance

---

## 🔹 7. CNN + LSTM Model Architecture

```python
model = Sequential([
    Conv1D(64, kernel_size=3, activation="relu",
           input_shape=(SEQ_LEN, 3)),
    MaxPooling1D(2),
```

* CNN extracts motion features from sensor signals

```python
    Conv1D(128, kernel_size=3, activation="relu"),
    MaxPooling1D(2),
```

* Deeper CNN for complex patterns

```python
    LSTM(64),
    Dropout(0.5),
```

* LSTM captures temporal dependencies
* Dropout prevents overfitting

```python
    Dense(32, activation="relu"),
    Dense(len(np.unique(y)), activation="softmax")
])
```

* Fully connected layers
* Softmax outputs class probabilities

---

## 🔹 8. Compile the Model

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

* `Adam` optimizer
* Sparse labels (no one-hot encoding)

```python
model.summary()
```

* Displays model architecture

---

## 🔹 9. Train the Model

```python
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=64
)
```

* Trains for 20 epochs
* Uses 20% of training data for validation

---

## 🔹 10. Model Evaluation

```python
y_pred = np.argmax(model.predict(X_test), axis=1)
```

* Converts probabilities into class labels

```python
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

* Displays precision, recall, F1-score
* Shows confusion matrix

---

## 🔹 11. Save Model & Scaler

```python
model.save("gyro_cnn_lstm_model.h5")
```

* Saves trained deep learning model

```python
import joblib
joblib.dump(scaler, "scaler.save")
```

* Saves scaler for real-time prediction

---

# 🔴 Real-Time Prediction Section

---

## 🔹 12. Load Model & Scaler

```python
from tensorflow.keras.models import load_model
model = load_model("gyro_cnn_lstm_model.h5")
scaler = joblib.load("scaler.save")
```

* Loads trained model and normalization scaler

---

## 🔹 13. Live Sensor Configuration

```python
SEQ_LEN = 15
PHY_URL = "http://192.168.1.4:8080/get?gyrX&gyrY&gyrZ"
gyro_window = deque(maxlen=SEQ_LEN)
```

* Uses **15 recent readings** for prediction
* `deque` automatically removes old values

---

## 🔹 14. Test Sensor Connection

```python
r = requests.get("http://192.168.1.4:8080/get")
print(json.dumps(r.json(), indent=2))
```

* Verifies phone sensor data is received

---

## 🔹 15. Fetch Live Gyroscope Data

```python
def get_live_gyro():
```

* Reads latest `gyrX, gyrY, gyrZ` values

```python
gx = buf["gyrX"]["buffer"][-1]
gy = buf["gyrY"]["buffer"][-1]
gz = buf["gyrZ"]["buffer"][-1]
```

* Extracts most recent sensor values

```python
except Exception as e:
    print("❌ Connection error:", e)
    return None
```

* Handles network or phone disconnection

---

## 🔹 16. Real-Time Prediction Function

```python
def real_time_predict(new_sensor_window):
```

* Takes latest sensor window

```python
new_sensor_window = scaler.transform(new_sensor_window)
new_sensor_window = np.expand_dims(new_sensor_window, axis=0)
```

* Normalizes and reshapes data

```python
pred = model.predict(new_sensor_window, verbose=0)
return np.argmax(pred)
```

* Returns predicted activity label

---

## 🔹 17. Continuous Live Prediction Loop

```python
while True:
```

* Runs continuously

```python
gyro_window.append(gyro)
```

* Adds new sensor reading

```python
if len(gyro_window) == SEQ_LEN:
    window_np = np.array(gyro_window)
    label = real_time_predict(window_np)
    print("✅ Predicted Label:", label)
```

* Predicts activity once window is full

---

## ✅ Output

* Displays **live predicted activity label**
* Updates in real-time based on phone motion

---
-------------------------------------------------------------------------------------------------------------------------------------------------------

# 📡 Gyroscope Sensor Data Collection, Cleaning & CSV Export

This script is responsible for **collecting live gyroscope sensor data from a mobile phone**, **saving it as a CSV file**, **cleaning the data**, **adding labels**, and **exporting cleaned data** for deep learning model training.

---

## 📌 Purpose of This Script

* Fetch live **gyroscope sensor data** using HTTP API
* Convert nested JSON buffer into a Pandas DataFrame
* Save raw data as CSV
* Perform **data trimming, formatting, and labeling**
* Export cleaned CSV for CNN/LSTM training

---

## 🧰 Libraries Used

```python
import requests
import json
import pandas as pd
import os
import numpy as np
```

* `requests` → call mobile sensor API
* `json` → parse JSON response
* `pandas` → data processing
* `os` → file & folder handling
* `numpy` → numerical operations

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler
```

* Used later during model training

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
```

* Imported for consistency with training pipeline
* Not used directly in data collection phase

---

## 🌐 Sensor API Configuration

```python
url = "http://192.168.1.8:8080/get?gyrX=full&gyrY=full&gyrZ=full&gyr_time=full"
```

* Mobile phone runs a sensor server (e.g., Physics Toolbox / Sensor Server)
* Fetches **full buffer data** for:

  * `gyrX`
  * `gyrY`
  * `gyrZ`
  * `gyr_time`

---

## 📁 Project Paths

```python
project_path = r"C:\Users\ANTON\Documents\VS Code\Project -06 Final"
csv_path = os.path.join(project_path, "gyro_sensor_data.csv")
```

* Defines main project directory
* Sets path for raw sensor CSV output

---

## 🔄 API Call & Data Retrieval

```python
response = requests.get(url, timeout=5)
response.raise_for_status()
data_json = response.json()
print("✅ Data received successfully!")
```

* Sends GET request to mobile sensor server
* Converts response into JSON
* Timeout prevents infinite waiting

---

## 🧠 Extract Nested Sensor Buffer

```python
buffer = data_json["buffer"]
```

* Accesses nested `buffer` object inside JSON

```python
df = pd.DataFrame({
    "gyr_time": buffer["gyr_time"]["buffer"],
    "gyrX": buffer["gyrX"]["buffer"],
    "gyrY": buffer["gyrY"]["buffer"],
    "gyrZ": buffer["gyrZ"]["buffer"]
})
```

* Extracts sensor values from nested lists
* Converts them into a structured DataFrame

---

## 📊 Preview Collected Data

```python
print(df.head())
```

* Displays first 5 rows for verification

---

## 💾 Save Raw Sensor Data

```python
df.to_csv(csv_path, index=False)
print(f"CSV saved successfully at: {csv_path}")
```

* Stores unprocessed sensor data
* Useful for debugging and reprocessing

---

## ❌ Error Handling

```python
except requests.exceptions.ConnectionError:
```

* Server unreachable (IP, Wi-Fi, phone OFF)

```python
except requests.exceptions.Timeout:
```

* Network delay or slow response

```python
except KeyError:
```

* Unexpected JSON format

```python
except Exception:
```

* Catches unknown errors safely

---

# 🧹 Data Cleaning Pipeline

---

## 📥 Load Raw CSV

```python
df = pd.read_csv(r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\0.csv")
```

* Loads raw sensor CSV for cleaning

---

## ✂️ Trim Noise from Start & End

```python
df = df.iloc[15:]
df = df.iloc[:-15]
```

### Why trimming?

* Initial & ending values often contain:

  * Sensor stabilization noise
  * Motion start/stop artifacts

---

## ⏱ Time Formatting

```python
df["gyr_time"] = df["gyr_time"].astype(float).map("{:.6f}".format)
```

* Converts timestamps to float
* Keeps **6 decimal precision** for consistency

---

## 🔍 Null Value Check

```python
cols = ["gyr_time", "gyrX", "gyrY", "gyrZ"]
df[cols].isna().sum()
```

* Ensures no missing values before training

---

## 🏷 Add Label Column

```python
df["label"] = 0
```

* Adds activity class label
* `0` represents a specific activity
* Used for supervised learning

---

## 📂 Save Cleaned Dataset

```python
path = r"C:\Users\ANTON\Documents\VS Code\Project -06 Final\Cleaned data"
os.makedirs(path, exist_ok=True)
```

* Creates folder for cleaned datasets

```python
df.to_csv(os.path.join(path, "000.csv"), index=False)
```

* Saves cleaned file
* Naming format supports multiple activity files (`000.csv`, `001.csv`, etc.)

---

## 📐 Final Cleaned Data Format

| Column   | Description      |
| -------- | ---------------- |
| gyr_time | Timestamp        |
| gyrX     | Gyroscope X-axis |
| gyrY     | Gyroscope Y-axis |
| gyrZ     | Gyroscope Z-axis |
| label    | Activity class   |

---

## 🔗 How This Fits the Full Pipeline

```
Mobile Sensors
      ↓
HTTP API
      ↓
Raw CSV
      ↓
Data Cleaning
      ↓
Cleaned CSV
      ↓
CNN + LSTM Training
      ↓
Real-Time Prediction
```

---

## ✅ Output

* Cleaned, labeled CSV files
* Ready for **sequence creation & model training**
* Supports real-time & offline learning

---

## 👤 Author

**Anton Sam**
📱 Sensor AI | 🤖 Deep Learning | ⏱ Real-Time Systems

--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Streamlit
-------------------------------------------------------------------------------------------------------------------------------------------------------





---

# 📱 Gyroscope Live Prediction Web App (Streamlit)

This project provides a **real-time gyroscope prediction dashboard** using Streamlit.
It connects to a **mobile phone gyroscope server**, reads live data, and predicts activity numbers using a **CNN + LSTM model**.

---

## 🔹 Features

* Live gyroscope data fetching over HTTP
* Real-time sequence-based prediction
* Interactive Start / Stop buttons
* Styled UI with large prediction display
* Scalable architecture with `st.session_state`

---

## 🧰 Libraries Used

```python
import streamlit as st
import numpy as np
import requests
import joblib
from collections import deque
from tensorflow.keras.models import load_model
import time
```

* `streamlit` → Web app UI framework
* `numpy` → numerical operations
* `requests` → fetch live sensor data
* `joblib` → load saved scaler
* `deque` → fixed-length sensor window
* `tensorflow.keras` → load pre-trained CNN+LSTM model
* `time` → control refresh rate

---

## 🔹 Page Configuration

```python
st.set_page_config(page_title="Gyro Live Prediction", layout="centered")
```

* Sets the **browser tab title**
* Centers the page content

---

## 🔹 App Configuration

```python
SEQ_LEN = 10
PHY_URL = "http://192.168.1.4:8080/get?gyrX&gyrY&gyrZ"
```

* `SEQ_LEN` → Number of recent sensor readings per prediction
* `PHY_URL` → Mobile phone sensor API endpoint

---

## 🔹 Load Model & Scaler

```python
@st.cache_resource
def load_resources():
    model = load_model("gyro_cnn_lstm_model.h5")
    scaler = joblib.load("scaler.save")
    return model, scaler

model, scaler = load_resources()
```

* `@st.cache_resource` → caches model & scaler to avoid reloading each rerun
* Loads **pre-trained CNN+LSTM model**
* Loads **StandardScaler** for live normalization

---

## 🔹 Session State Initialization

```python
if "run" not in st.session_state:
    st.session_state.run = False

if "gyro_window" not in st.session_state:
    st.session_state.gyro_window = deque(maxlen=SEQ_LEN)
```

* `run` → tracks if prediction loop is active
* `gyro_window` → stores last `SEQ_LEN` sensor readings

---

## 🔹 Live Gyroscope Function

```python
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
```

* Fetches **latest gyroscope reading**
* Returns `[gyrX, gyrY, gyrZ]`
* Returns `None` if connection fails

---

## 🔹 Real-Time Prediction Function

```python
def real_time_predict(window):
    window = scaler.transform(window)
    window = np.expand_dims(window, axis=0)
    pred = model.predict(window, verbose=0)
    return np.argmax(pred)
```

* Normalizes sensor window
* Adds batch dimension `(1, SEQ_LEN, 3)`
* Predicts label using CNN+LSTM
* Returns **predicted class number**

---

## 🔹 User Interface (UI)

```python
st.title("📱 Live Gyroscope Prediction")
```

* Sets page title

### Button Styling (Custom CSS)

```python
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
unsafe_allow_html=True)
```

* Adds **gradient buttons**, hover effect, rounded corners

---

### Start / Stop Buttons

```python
col1, col2 = st.columns(2)
with col1:
    start = st.button("🚀 START LIVE PREDICTION")
with col2:
    stop = st.button("⛔ STOP")

if start:
    st.session_state.run = True

if stop:
    st.session_state.run = False
```

* Two buttons in columns
* Toggle prediction loop via `st.session_state.run`

---

### Status & Output Boxes

```python
status = st.empty()
values_box = st.empty()
pred_box = st.empty()
```

* Dynamic placeholders for:

  * Connection status
  * Current gyroscope values
  * Predicted label

---

## 🔹 Main Live Prediction Loop

```python
if st.session_state.run:
    status.success("Connected. Reading live data...")
```

* Updates **status message**

```python
gyro = get_live_gyro()

if gyro is not None:
    st.session_state.gyro_window.append(gyro)
    values_box.info(
        f"Gyro → X: {gyro[0]:.3f} | Y: {gyro[1]:.3f} | Z: {gyro[2]:.3f}"
    )
```

* Fetches live data
* Adds to sensor window
* Displays current X, Y, Z

```python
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
```

* Predicts activity when window is full
* Displays **large green prediction number**

```python
time.sleep(0.1)
st.rerun()
```

* Waits 0.1s before rerunning loop
* Ensures real-time updates

---

### If Not Running

```python
else:
    status.warning("Click 'Start Live Prediction' to begin")
```

* Shows **warning** if prediction not active

---

## 🔹 Output / Dashboard

* ✅ Real-time gyroscope X/Y/Z display
* ✅ Live prediction label (large font)
* ✅ Start / Stop buttons for control
* ✅ Connection status

---

## 🔗 How It Fits the Pipeline

```
Mobile Sensors (Phone)
      ↓
HTTP API
      ↓
Streamlit App
      ↓
Live Prediction (CNN+LSTM)
```

* Fully integrated **real-time sensor dashboard**

---

## 👤 Author

**Anton Sam**
📱 Real-Time Sensor AI | 🤖 Deep Learning | ⏱ Streamlit Apps

