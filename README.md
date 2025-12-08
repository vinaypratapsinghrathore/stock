# 🚀 Tesla (TSLA) Stock Price Prediction using LSTM

A deep learning powered stock prediction project that uses an **LSTM (Long Short-Term Memory)** neural network to forecast Tesla (TSLA) stock closing prices based on historical data.

🔗 **Live Demo:** https://stock-pre.streamlit.app/  
💻 **Tech Stack:** Python, TensorFlow/Keras, Pandas, NumPy, yfinance, Scikit-Learn, Streamlit, Plotly

---

## 📌 Overview

This project aims to predict **future closing prices of Tesla (TSLA) stock** using an LSTM model. The application allows users to:

- View historical TSLA price charts
- See actual vs predicted closing prices
- Interact with a dashboard for visualization

---

## 📥 Data Source

The dataset is fetched directly from **Yahoo Finance** using the `yfinance` API.

- **Ticker Used:** `TSLA`
- **Range Used:** 2010 – Current Date

No CSV downloads needed — data loads automatically.

---

## 🧠 Model Architecture (LSTM)

- Scaled data using MinMaxScaler
- 60-day timestep windows as input
- LSTM layers used to capture long-term dependencies
- Dense output layer for prediction

📌 **Training Summary**

| Parameter | Value |
|----------|-------|
| Model Type | LSTM (Sequential) |
| Loss Function | Mean Squared Error |
| Optimizer | Adam |
| Scaling | MinMaxScaler |
| Window Size | 60 Days |

---

## 📊 Dashboard Features (Streamlit)

- 📈 Historical closing price visualization
- 🔁 Train/test split visualization
- 🧪 Prediction vs actual line graph
- 📉 Future trends estimated through model

---

## 🧱 Project Structure

```text
tsla-stock-prediction/
├── tsla_app.py           # Streamlit application
├── model/                # Saved trained LSTM model
├── data/                 # Cached/Yfinance source (optional)
├── requirements.txt      # Dependencies
└── README.md             # Project documentation

