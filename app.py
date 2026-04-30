import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import requests
import plotly.graph_objects as go
import sqlite3

st.set_page_config(page_title="BTC Range Predictor", layout="wide", initial_sidebar_state="collapsed")

# --- DATABASE FUNCTIONS ---
def init_db():
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT UNIQUE,
            lower REAL,
            upper REAL,
            actual_close REAL
        )
    ''')
    conn.commit()
    conn.close()

def save_prediction(timestamp, lower, upper):
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    # INSERT OR IGNORE prevents duplicates for the same hour if the page is refreshed
    c.execute('''
        INSERT OR IGNORE INTO predictions (timestamp, lower, upper)
        VALUES (?, ?, ?)
    ''', (str(timestamp), lower, upper))
    conn.commit()
    conn.close()

def backfill_actuals(df):
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('SELECT id, timestamp FROM predictions WHERE actual_close IS NULL')
    missing = c.fetchall()
    
    for row_id, ts_str in missing:
        ts = pd.to_datetime(ts_str)
        # If the timestamp is now in our historical dataframe, it has closed!
        match = df[df['timestamp'] == ts]
        if not match.empty:
            actual = float(match['close'].iloc[0])
            c.execute('UPDATE predictions SET actual_close = ? WHERE id = ?', (actual, row_id))
            
    conn.commit()
    conn.close()

def load_history():
    conn = sqlite3.connect('predictions.db')
    # Load into dataframe and sort with newest at the top
    history_df = pd.read_sql_query('SELECT * FROM predictions ORDER BY timestamp DESC', conn)
    conn.close()
    return history_df

# --- MODEL FUNCTIONS ---
@st.cache_data(ttl=3600)
def fetch_btc_data() -> pd.DataFrame:
    url = "https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1h&limit=500"
    response = requests.get(url)
    response.raise_for_status()
    data = response.json()
    
    columns = ["timestamp", "open", "high", "low", "close", "volume", 
               "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    df = pd.DataFrame(data, columns=columns)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna(subset=["log_return"]).reset_index(drop=True)
    return df

def predict_range(closes, window=24):
    log_returns = np.log(closes[1:] / closes[:-1])
    nu, _, _ = stats.t.fit(log_returns)
    recent_returns = log_returns[-window:]
    _, loc, scale = stats.t.fit(recent_returns, f0=nu)
    simulated_returns = stats.t.rvs(df=nu, loc=loc, scale=scale, size=10000)
    current_close = closes[-1]
    simulated_prices = current_close * np.exp(simulated_returns)
    return {
        "lower": float(np.percentile(simulated_prices, 2.5)),
        "upper": float(np.percentile(simulated_prices, 97.5)),
        "current": float(current_close),
        "nu": float(nu),
        "sigma": float(scale)
    }

# --- DASHBOARD UI ---
# Initialize DB
init_db()

st.title("Bitcoin 1-Hour Forecast (AlphaI x Polaris)")

if st.button("🔄 Refresh Live Data"):
    fetch_btc_data.clear()
    
# 1. Headline metrics (Hardcoded from Part A backtest)
st.subheader("Historical Model Performance (30-Day Backtest)")
col1, col2, col3 = st.columns(3)
col1.metric("Coverage (Target: 95%)", "95.81%")
col2.metric("Mean Range Width", "$1,366.65")
col3.metric("Mean Winkler Score", "1,751.89")

st.markdown("---")

# Fetch live data and predict
with st.spinner("Fetching live Binance data and running simulation..."):
    df = fetch_btc_data()
    closes = df["close"].values
    prediction = predict_range(closes)
    
    # Calculate timestamps
    current_time = df["timestamp"].iloc[-1]
    next_hour = current_time + pd.Timedelta(hours=1)
    
    # DB Persistence
    save_prediction(str(next_hour), prediction['lower'], prediction['upper'])
    backfill_actuals(df)

# 2. & 3. Current Price and Prediction
st.subheader("Live Prediction for Next Hour")
c1, c2, c3 = st.columns(3)
c1.metric("Current BTC Price", f"${prediction['current']:,.2f}")
c2.metric("Predicted Lower Bound", f"${prediction['lower']:,.2f}")
c3.metric("Predicted Upper Bound", f"${prediction['upper']:,.2f}")

st.markdown("---")

# 4. Plotly Chart
st.subheader("Recent Price Action & Forecast")
last_50 = df.tail(50).copy()

fig = go.Figure()

# Plot the historical line
fig.add_trace(go.Scatter(
    x=last_50["timestamp"],
    y=last_50["close"],
    mode="lines",
    name="Historical Price",
    line=dict(color="#F7931A", width=3)
))

# Connect the current price to the forecasted bounds
x_ribbon = [current_time, next_hour, next_hour, current_time]
y_ribbon = [prediction['current'], prediction['upper'], prediction['lower'], prediction['current']]

fig.add_trace(go.Scatter(
    x=x_ribbon,
    y=y_ribbon,
    fill="toself",
    fillcolor="rgba(0, 255, 127, 0.3)",
    line=dict(color="rgba(255,255,255,0)"),
    hoverinfo="skip",
    name="95% Confidence Interval"
))

# Mark the current price point
fig.add_trace(go.Scatter(
    x=[current_time],
    y=[prediction['current']],
    mode="markers",
    marker=dict(color="white", size=8),
    showlegend=False,
    hoverinfo="skip"
))

fig.update_layout(
    template="plotly_dark",
    xaxis_title="Time",
    yaxis_title="BTC Price (USDT)",
    hovermode="x unified",
    margin=dict(l=0, r=0, t=30, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)

# 5. Prediction History Table
st.markdown("---")
st.subheader("Prediction History")

history_df = load_history()

# Add a derived "covered" column if actual_close is present
def check_coverage(row):
    if pd.isna(row['actual_close']):
        return None
    return bool(row['lower'] <= row['actual_close'] <= row['upper'])

history_df['covered'] = history_df.apply(check_coverage, axis=1)

# Format the dataframe for display
display_df = history_df[['timestamp', 'lower', 'upper', 'actual_close', 'covered']].copy()

st.dataframe(display_df, use_container_width=True)
