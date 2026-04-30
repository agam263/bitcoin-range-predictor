import requests
import pandas as pd
import numpy as np

def fetch_btc_data() -> pd.DataFrame:
    # 1. Call the Binance public endpoint to fetch 720 hourly bars
    url = "https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1h&limit=720"
    response = requests.get(url)
    response.raise_for_status() # Ensure the request was successful
    data = response.json()
    
    # 2. Parse the JSON response
    # Binance kline standard order: [open_time, open, high, low, close, volume, close_time, ...]
    columns = [
        "timestamp", "open", "high", "low", "close", "volume", 
        "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(data, columns=columns)
    
    # Select only the required columns
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    
    # Convert timestamp to a proper datetime object (Binance returns milliseconds)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    
    # Convert price and volume string data to numeric (float)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    # Ensure chronologically sorted data
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    # 4. Compute log returns: ln(current_close / previous_close)
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    
    # Drop the very first row since it won't have a valid previous close to calculate log_return
    df = df.dropna(subset=["log_return"]).reset_index(drop=True)
    
    # 5. Print a summary of the processed data
    print("--- Data Summary ---")
    print(f"Shape: {df.shape}")
    print(f"Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Missing Values:\n{df.isna().sum()}")
    print(f"\nFirst 3 Rows:\n{df.head(3)}")
    print("-" * 20)
    
    return df

# Execute the function
if __name__ == "__main__":
    df = fetch_btc_data()
    
    # Final checks to raise an AssertionError if data integrity is compromised
    assert len(df) >= 700, f"Error: DataFrame has fewer than 700 rows (found {len(df)})"
    assert not df["close"].isna().any(), "Error: NaN values found in the close price column"
    assert (df["close"] > 0).all(), "Error: Zero or negative values found in the close price column"
