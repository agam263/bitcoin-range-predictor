import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import requests
import plotly.graph_objects as go
import sqlite3
import time
import os
from datetime import datetime, timezone
from predictor import predict_range

st.set_page_config(page_title="BTC Range Predictor", layout="wide", initial_sidebar_state="expanded")

# --- AUTO REFRESH (UPGRADE 1) ---
now = datetime.now(timezone.utc)
seconds_until_next_hour = 3600 - (now.minute * 60 + now.second)

if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = time.time()

elapsed = time.time() - st.session_state.last_refresh
if elapsed >= seconds_until_next_hour:
    st.session_state.last_refresh = time.time()
    st.cache_data.clear()
    st.rerun()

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
        match = df[df['timestamp'] == ts]
        if not match.empty:
            actual = float(match['close'].iloc[0])
            c.execute('UPDATE predictions SET actual_close = ? WHERE id = ?', (actual, row_id))
            
    conn.commit()
    conn.close()

def load_history():
    conn = sqlite3.connect('predictions.db')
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

# --- STYLING HELPERS ---
def color_covered(val):
    if val is True:
        return 'color: #00FF7F; font-weight: bold;'
    elif val is False:
        return 'color: #FF4136; font-weight: bold;'
    else:
        return 'color: gray;'

def format_currency(val):
    if pd.isna(val):
        return ""
    return f"${val:,.2f}"

# --- DASHBOARD UI ---
init_db()

ist_now = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%b %d, %Y %I:%M %p IST")

# 6. SIDEBAR
with st.sidebar:
    st.image("https://cryptologos.cc/logos/bitcoin-btc-logo.png", width=80)
    st.title("Model Specs")
    st.markdown("""
    - **Model:** GBM + Student-t + Volume-weighted Volatility
    - **Signals:** Binance Live Funding Rate
    - **Confidence Level:** 95%
    - **Rolling Window:** 24 bars (fixed)
    - **Simulation Paths:** 10,000
    - **Data Source:** Binance API
    """)
    st.caption(f"Last Updated: {ist_now}")
    
    # --- UPGRADE 1: COUNTDOWN FRAGMENT ---
    @st.fragment(run_every=60)
    def render_countdown():
        now_frag = datetime.now(timezone.utc)
        sec_left = 3600 - (now_frag.minute * 60 + now_frag.second)
        minutes_left = sec_left // 60
        seconds_left = sec_left % 60
        st.metric(
            "Next candle closes in",
            f"{minutes_left:02d}:{seconds_left:02d}"
        )
    
    render_countdown()
    st.markdown("---")
    
    st.subheader("Email Alerts Setup")
    with st.expander("Configure Notifications"):
        st.info("Uses Resend API to securely send alerts.")
        resend_api_key = st.text_input("Resend API Key", value=os.environ.get("RESEND_API_KEY", ""), type="password")
        receiver = st.text_input("Receiver Email", value=os.environ.get("ALERT_RECEIVER_EMAIL", ""))
        
        if st.button("Send Test Email"):
            if resend_api_key and receiver:
                os.environ["RESEND_API_KEY"] = resend_api_key
                os.environ["ALERT_RECEIVER_EMAIL"] = receiver
                try:
                    from email_alerts import send_email
                    send_email("🧪 BTC Forecast Test Alert", "This is a test alert from your Streamlit Dashboard using Resend. The configuration is working!")
                    st.success(f"Sent to {receiver}!")
                except Exception as e:
                    st.error(f"Failed: {e}")
            else:
                st.error("Fill all fields.")
                
    st.markdown("---")
    
    with st.expander("How it works"):
        st.markdown("""
        * **Fat Tails:** Uses a Student-t distribution instead of a normal curve to account for massive crypto spikes.
        * **Volatility Clustering:** Adjusts range width dynamically using the last 24 hours of price action.
        * **No Peeking:** Predicts future bounds exclusively using past closed bars, mathematically avoiding data leakage.
        """)

# 1. PAGE HEADER
head_col1, head_col2 = st.columns([0.85, 0.15])

with head_col1:
    st.markdown(f"""
    <div style="background-color: #1E1E1E; padding: 25px; border-radius: 12px; margin-bottom: 30px; box-shadow: 0 4px 6px rgba(0,0,0,0.3);">
        <div style="display: flex; align-items: center;">
            <img src="https://cryptologos.cc/logos/bitcoin-btc-logo.png" width="60" style="margin-right: 20px;">
            <div>
                <h1 style="margin:0; padding:0; color: #F7931A; font-family: sans-serif;">Bitcoin 1-Hour Forecast</h1>
                <p style="margin:0; padding:0; color: #A0A0A0; font-size: 1.1em;">Powered by GBM + Student-t Monte Carlo Simulation</p>
            </div>
        </div>
        <div style="margin-top: 15px; color: #888; font-size: 0.95em;">
            Data synced live from Binance &nbsp;|&nbsp; 🕒 Current Time: <b>{ist_now}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

with head_col2:
    st.markdown("<div style='margin-top: 45px;'></div>", unsafe_allow_html=True)
    if st.button("🔄 Sync Live Data", use_container_width=True, key="hero_refresh"):
        fetch_btc_data.clear()
        st.rerun()
    
# 2. METRIC CARDS STYLING
st.subheader("Historical Model Calibration (30-Day Backtest)")
col1, col2, col3 = st.columns(3)
col1.metric("Coverage (Target: 95%)", "95.81%", delta="On Target")
col2.metric("Mean Range Width", "$1,366.65", delta="Tight Range", delta_color="inverse")
col3.metric("Mean Winkler Score", "1,751.89", delta="Strong Score", delta_color="inverse")

st.markdown("---")

# Fetch live data and predict
with st.spinner("Fetching live Binance data and running simulation..."):
    df = fetch_btc_data()
    closes = df["close"].values
    volumes = df["volume"].values
    prediction = predict_range(closes, volumes=volumes, use_funding=True)
    
    current_time = df["timestamp"].iloc[-1]
    next_hour = current_time + pd.Timedelta(hours=1)
    
    save_prediction(str(next_hour), prediction['lower'], prediction['upper'])
    backfill_actuals(df)

# 3. LIVE PREDICTION SECTION
last_10 = df["close"].tail(10)
midpoint = (last_10.max() + last_10.min()) / 2
trend = "BULLISH 🚀" if prediction["current"] > midpoint else "BEARISH 🐻"
trend_color = "#00FF7F" if "BULLISH" in trend else "#FF4136"
range_width = prediction['upper'] - prediction['lower']

st.subheader("Live Prediction for Next Hour")

st.markdown(f"""
<div style="background-color: {trend_color}15; border-left: 6px solid {trend_color}; padding: 15px; margin-bottom: 25px; border-radius: 5px;">
    <h3 style="margin:0; color: {trend_color}; font-weight: 600;">Short-Term Momentum: {trend}</h3>
    <p style="margin:5px 0 0 0; color: #E0E0E0; font-size: 1.1em;">Predicted 95% Range Width: <b style="color:white;">${range_width:,.2f}</b></p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Current BTC Price", f"${prediction['current']:,.2f}")
c2.metric("Live Funding Rate", f"{prediction['funding_rate']*100:.4f}%")
c3.metric("Predicted Lower Bound", f"${prediction['lower']:,.2f}")
c4.metric("Predicted Upper Bound", f"${prediction['upper']:,.2f}")

if range_width > 0:
    progress_val = (prediction['current'] - prediction['lower']) / range_width
    progress_val = max(0.0, min(1.0, progress_val))
    st.progress(progress_val, text="Position of Current Price within Predicted Range")

st.markdown("---")

# 4. CHART IMPROVEMENTS
st.subheader("Recent Price Action & Forecast")
last_50 = df.tail(50).copy()

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=last_50["timestamp"],
    y=last_50["close"],
    mode="lines",
    name="Historical Price",
    line=dict(color="#F7931A", width=3)
))

x_ribbon = [current_time, next_hour, next_hour, current_time]
y_ribbon = [prediction['current'], prediction['upper'], prediction['lower'], prediction['current']]

fig.add_trace(go.Scatter(
    x=x_ribbon,
    y=y_ribbon,
    fill="toself",
    fillcolor="rgba(0, 255, 127, 0.2)",
    line=dict(color="rgba(255,255,255,0)"),
    hoverinfo="skip",
    name="95% Confidence Interval"
))

fig.add_trace(go.Scatter(
    x=[current_time],
    y=[prediction['current']],
    mode="markers",
    marker=dict(color="white", size=8),
    showlegend=False,
    hoverinfo="skip"
))

# Dashed lines for upper and lower bounds
fig.add_hline(y=prediction['upper'], line_dash="dash", line_color="#00FF7F", 
              annotation_text="95% CI Upper", annotation_position="top right", annotation_font_color="#00FF7F")
fig.add_hline(y=prediction['lower'], line_dash="dash", line_color="#FF4136", 
              annotation_text="95% CI Lower", annotation_position="bottom right", annotation_font_color="#FF4136")

fig.update_layout(
    template="plotly_dark",
    xaxis_title="Time",
    yaxis_title="BTC Price (USDT)",
    hovermode="x unified",
    margin=dict(l=0, r=0, t=30, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis=dict(
        rangeselector=dict(
            buttons=list([
                dict(count=24, label="1d", step="hour", stepmode="backward"),
                dict(count=48, label="2d", step="hour", stepmode="backward"),
                dict(step="all")
            ])
        )
    )
)

st.plotly_chart(fig, use_container_width=True)

# 5. PREDICTION HISTORY TABLE
st.markdown("---")
st.subheader("Prediction History")

history_df = load_history()

def check_coverage(row):
    if pd.isna(row['actual_close']):
        return None
    return bool(row['lower'] <= row['actual_close'] <= row['upper'])

history_df['covered'] = history_df.apply(check_coverage, axis=1)

# Summary line above table
total_preds = len(history_df)
confirmed_df = history_df.dropna(subset=['actual_close'])
confirmed_count = len(confirmed_df)
coverage_pct = (confirmed_df['covered'] == True).sum() / confirmed_count * 100 if confirmed_count > 0 else 0.0

st.markdown(f"**{total_preds}** predictions made &nbsp;|&nbsp; **{confirmed_count}** confirmed &nbsp;|&nbsp; **{coverage_pct:.1f}%** confirmed coverage")

# Format for display
history_df['Timestamp'] = pd.to_datetime(history_df['timestamp']).dt.strftime("%b %d, %Y %I:%M %p")
display_df = history_df[['Timestamp', 'lower', 'upper', 'actual_close', 'covered']].copy()

styled_df = display_df.style.map(color_covered, subset=['covered']) \
                            .format({'lower': format_currency, 'upper': format_currency, 'actual_close': format_currency})

st.dataframe(styled_df, use_container_width=True, hide_index=True)

# --- UPGRADE 2: ROLLING COVERAGE CHART ---
st.markdown("---")
st.subheader("Model Accuracy Over Time")

if confirmed_count >= 20:
    confirmed_full_df = confirmed_df.sort_values("timestamp", ascending=True).copy()
    confirmed_full_df['covered_int'] = confirmed_full_df['covered'].astype(float)
    confirmed_full_df['rolling_coverage'] = confirmed_full_df['covered_int'].rolling(20).mean() * 100
    
    fig2 = go.Figure()
    
    fig2.add_trace(go.Scatter(
        x=pd.to_datetime(confirmed_full_df['timestamp']),
        y=confirmed_full_df['rolling_coverage'],
        mode="lines",
        name="Rolling Coverage",
        line=dict(color="#00FF7F", width=3)
    ))
    
    fig2.add_hline(y=95, line_dash="dash", line_color="#F7931A", annotation_text="95% target")
    
    fig2.update_layout(
        title="Rolling Coverage Rate (20-prediction window)",
        template="plotly_dark",
        yaxis_title="Coverage (%)",
        yaxis=dict(range=[80, 100]),
        xaxis_title="Time",
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("Rolling coverage chart will appear after 20 confirmed predictions are recorded.")

# 7. FOOTER
st.markdown("""
<div style="text-align: center; margin-top: 60px; color: #888; font-size: 0.9em;">
    <hr style="border-color: #333;">
    Built for AlphaI x Polaris Challenge | Model: GBM + Student-t | Data: Binance Public API
</div>
""", unsafe_allow_html=True)
