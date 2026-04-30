import json
import numpy as np
import pandas as pd
from data_fetcher import fetch_btc_data
from predictor import predict_range

def run_backtest(df, window=24, min_history=50):
    predictions = []
    
    # 1. Iterate i from min_history up to the last index of the dataframe
    for i in range(min_history, len(df)):
        
        # 2. Slice closes and volumes from index 0 to i-1. NO PEEKING at the future!
        closes_up_to_now = df['close'].values[:i]
        volumes_up_to_now = df['volume'].values[:i]
        
        # 3. Call predict_range to estimate the 95% range for the next bar
        pred = predict_range(closes_up_to_now, volumes=volumes_up_to_now, window=window, use_funding=False)
        
        # 4. Reveal the ACTUAL close at bar i (the ground truth we tried to predict)
        actual_close = float(df['close'].values[i])
        
        # 5. Append the prediction vs reality into our results list
        predictions.append({
            "timestamp": str(df['timestamp'].iloc[i]),
            "lower": pred["lower"],
            "upper": pred["upper"],
            "actual": actual_close
        })
        
    # 6. Return the full list of predictions after the backtest finishes
    return predictions

def evaluate(predictions):
    covered_count = 0
    total_width = 0.0
    total_winkler = 0.0
    
    alpha = 0.05
    penalty_factor = 2.0 / alpha
    
    for p in predictions:
        lower = p["lower"]
        upper = p["upper"]
        actual = p["actual"]
        
        width = upper - lower
        total_width += width
        
        # Check if the actual price landed inside the predicted range
        if lower <= actual <= upper:
            covered_count += 1
            winkler = width
        else:
            # If it missed, add a harsh penalty proportional to how far off it was
            miss_distance = max(lower - actual, actual - upper)
            winkler = width + penalty_factor * miss_distance
            
        total_winkler += winkler
        
    n = len(predictions)
    
    return {
        "coverage_95": covered_count / n,
        "mean_width": total_width / n,
        "mean_winkler_95": total_winkler / n
    }

if __name__ == "__main__":
    print("Fetching data...")
    df = fetch_btc_data()
    
    print(f"Running backtest on {len(df) - 50} bars (this takes ~10 seconds)...")
    predictions = run_backtest(df, window=24, min_history=50)
    
    metrics = evaluate(predictions)
    
    print("\n--- Backtest Metrics ---")
    print(f"Coverage 95%:   {metrics['coverage_95']:.4f}")
    print(f"Mean Width:     ${metrics['mean_width']:.2f}")
    print(f"Mean Winkler:   {metrics['mean_winkler_95']:.2f}")
    
    output_file = "backtest_results.jsonl"
    with open(output_file, "w") as f:
        for p in predictions:
            f.write(json.dumps(p) + "\n")
            
    print(f"\nSaved {len(predictions)} predictions to {output_file}")
