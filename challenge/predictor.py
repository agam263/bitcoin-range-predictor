import numpy as np
import scipy.stats as stats
import requests

# Try importing the fetch function for the sanity check if run directly
try:
    from data_fetcher import fetch_btc_data
except ImportError:
    pass

def get_funding_rate():
    try:
        url = "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT"
        resp = requests.get(url, timeout=5)
        data = resp.json()
        return float(data.get('lastFundingRate', 0.0001))
    except Exception as e:
        print(f"Warning: Could not fetch funding rate: {e}")
        return 0.0001

def predict_range(closes, volumes=None, window=24, use_funding=False):
    # Calculate log returns from the full closes array
    log_returns = np.log(closes[1:] / closes[:-1])
    
    # 1. Fit nu once on the FULL log_return series
    nu, _, _ = stats.t.fit(log_returns)
    
    # 2. Extract only the last `window` log returns
    recent_returns = log_returns[-window:]
    
    # Fit loc and raw scale (sigma) on the recent window while freezing nu to the global value
    _, loc, raw_scale = stats.t.fit(recent_returns, f0=nu)
    scale = raw_scale
    
    # --- LEVEL 3: Volume-adjusted sigma ---
    # High volume candles carry more weight in the volatility estimate
    if volumes is not None:
        recent_volumes = volumes[-(window+1):-1]  # align volumes with log_returns
        if len(recent_volumes) == len(recent_returns) and np.sum(recent_volumes) > 0:
            weights = recent_volumes / np.sum(recent_volumes)
            weighted_mean = np.sum(weights * recent_returns)
            weighted_var = np.sum(weights * (recent_returns - weighted_mean)**2)
            vol_weighted_std = np.sqrt(weighted_var)
            raw_std = np.std(recent_returns)
            
            # Adjust scale based on volume weight vs equal weight ratio
            if raw_std > 0:
                adjustment = vol_weighted_std / raw_std
                scale *= adjustment
            loc = weighted_mean
            
    # --- LEVEL 3: On-chain data (Funding Rate) ---
    funding_rate = 0.0001
    if use_funding:
        funding_rate = get_funding_rate()
        # Typical funding is 0.01% (0.0001). If absolute funding > 0.00015, market is volatile/overleveraged.
        # Widen the scale proportionally.
        abs_funding = abs(funding_rate)
        if abs_funding > 0.00015:
            # Example: funding = 0.0004 -> diff = 0.0003 -> multiplier = 1 + (0.0003 / 0.0001) * 0.05 = 1.15x
            multiplier = 1.0 + ((abs_funding - 0.0001) / 0.0001) * 0.05
            scale *= multiplier

    # 3. Simulate 10,000 next-bar log returns
    simulated_returns = stats.t.rvs(df=nu, loc=loc, scale=scale, size=10000)
    
    current_close = closes[-1]
    simulated_prices = current_close * np.exp(simulated_returns)
    
    lower = float(np.percentile(simulated_prices, 2.5))
    upper = float(np.percentile(simulated_prices, 97.5))
    
    return {
        "lower": lower,
        "upper": upper,
        "current": float(current_close),
        "nu": float(nu),
        "sigma": float(scale),
        "funding_rate": funding_rate
    }

def fit_nu(log_returns):
    nu, loc, scale = stats.t.fit(log_returns)
    print(f"Fitted degrees of freedom (nu) on full series: {nu:.4f}")
    return nu

if __name__ == "__main__":
    df = fetch_btc_data()
    closes = df["close"].values
    volumes = df["volume"].values
    log_returns = df["log_return"].values
    
    print("\n--- Model Fitting Analysis ---")
    fit_nu(log_returns)
    
    print("\n--- Prediction Sanity Check ---")
    prediction = predict_range(closes, volumes=volumes, window=24, use_funding=True)
    print("Prediction Dict:")
    for key, value in prediction.items():
        if key in ['nu', 'sigma', 'funding_rate']:
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value:.2f}")
    
    width = prediction['upper'] - prediction['lower']
    print(f"  -> Predicted range width: ${width:.2f}")
