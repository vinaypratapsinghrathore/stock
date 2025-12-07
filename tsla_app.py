# tsla_app.py
# Tesla (TSLA) Stock Price Prediction Dashboard using LSTM

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import datetime as dt

st.set_page_config(page_title="TSLA Stock Prediction", page_icon="📈", layout="wide")

st.title("📈 Tesla (TSLA) Stock Price Prediction Dashboard")
st.markdown("Using LSTM Deep Learning Model")

# -----------------------
# 1. LOAD DATA
# -----------------------
@st.cache_data
def load_data():
    df = yf.download("TSLA", start="2010-01-01", end=dt.date.today())
    df = df[['Close']].copy()      # KEEP as DataFrame, NOT .values
    df.dropna(inplace=True)
    return df

df = load_data()

# Check structure (optional)
# st.write(df.head())

st.subheader("📊 TSLA Close Price History")

# Ensure y is 1D
close_prices = df["Close"].values.reshape(-1)   # (3885,) 1D array

fig_hist = px.line(
    x=df.index,
    y=close_prices,
    labels={"x": "Date", "y": "Close Price (USD)"},
    title="Tesla Close Price Over Time"
)

st.plotly_chart(fig_hist, use_container_width=True)


# -----------------------
# 2. PREPARE DATA FOR LSTM
# -----------------------
data = df.copy()          # DataFrame
dataset = data.values     # numpy array (N,1)

training_data_len = int(len(dataset) * 0.8)

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Test data (last 20%)
test_data = scaled_data[training_data_len-60:, :]

x_test = []
for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# -----------------------
# 3. LOAD MODEL
# -----------------------
st.sidebar.header("⚙️ Prediction Settings")
model_file = st.sidebar.text_input("Model file name", "tsla_lstm_model.keras")

try:
    model = load_model(model_file)

    # -----------------------
    # 4. MAKE PREDICTIONS
    # -----------------------
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)

    # Real vs Predicted
    train = data[:training_data_len]
    valid = data[training_data_len:]
    valid = valid.copy()
    valid["Predictions"] = predictions

    st.subheader("📉 Real vs Predicted Closing Price (Last 20%)")

    fig_pred = px.line()
    fig_pred.add_scatter(x=train.index, y=train["Close"], name="Train")
    fig_pred.add_scatter(x=valid.index, y=valid["Close"], name="Real Price")
    fig_pred.add_scatter(x=valid.index, y=valid["Predictions"], name="Predicted Price")
    fig_pred.update_layout(xaxis_title="Date", yaxis_title="Price (USD)")
    st.plotly_chart(fig_pred, use_container_width=True)

    # -----------------------
    # 5. LAST 10 DAYS TABLE
    # -----------------------
    st.subheader("🔍 Last 10 Days: Real vs Predicted")
    st.dataframe(valid[["Close", "Predictions"]].tail(10))

except Exception as e:
    st.error(f"Could not load model file: {model_file}")
    st.info("Make sure tsla_lstm_model.keras is in the same folder as tsla_app.py")
    st.text(f"Error details: {e}")
