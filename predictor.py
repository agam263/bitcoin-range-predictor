import numpy as np
import scipy.stats as stats
import math

# Try importing the fetch function for the sanity check if run directly
try:
    from data_fetcher import fetch_btc_data
except ImportError:
    pass

def predict_range(closes, window=24):
    # Calculate log returns from the full closes array
    log_returns = np.log(closes[1:] / closes[:-1])
    
    # 1. Fit nu once on the FULL log_return series
    nu, _, _ = stats.t.fit(log_returns)
    
    # 2. Extract only the last `window` log returns
    recent_returns = log_returns[-window:]
    
    # Fit loc and scale (sigma) on the recent window while freezing nu to the global value
    _, loc, scale = stats.t.fit(recent_returns, f0=nu)
    
    # 3. Simulate 10,000 next-bar log returns using the fixed nu and rolling sigma
    simulated_returns = stats.t.rvs(df=nu, loc=loc, scale=scale, size=10000)
    
    # Current close price
    current_close = closes[-1]
    
    # Next bar simulated prices using Geometric Brownian Motion step
    simulated_prices = current_close * np.exp(simulated_returns)
    
    # Calculate the 2.5th and 97.5th percentiles for the 95% confidence interval
    lower = float(np.percentile(simulated_prices, 2.5))
    upper = float(np.percentile(simulated_prices, 97.5))
    
    return {
        "lower": lower,
        "upper": upper,
        "current": float(current_close),
        "nu": float(nu),
        "sigma": float(scale)
    }

def fit_nu(log_returns):
    # Fit the Student-t distribution to the full series
    nu, loc, scale = stats.t.fit(log_returns)
    print(f"Fitted degrees of freedom (nu) on full series: {nu:.4f}")
    return nu

if __name__ == "__main__":
    # Fetch data using the previous module for the sanity check
    df = fetch_btc_data()
    
    closes = df["close"].values
    log_returns = df["log_return"].values
    
    print("\n--- Model Fitting Analysis ---")
    # Check if nu is in the 3-6 range typical for crypto
    fit_nu(log_returns)
    
    print("\n--- Prediction Sanity Check ---")
    prediction = predict_range(closes, window=24)
    print("Prediction Dict:")
    for key, value in prediction.items():
        if key in ['nu', 'sigma']:
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value:.2f}")
    
    width = prediction['upper'] - prediction['lower']
    print(f"  -> Predicted range width: ${width:.2f}")
