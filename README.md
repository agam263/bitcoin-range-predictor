# 📈 Bitcoin Price Forecasting System

A sophisticated walk-forward backtested Bitcoin price-range forecasting system. It leverages Geometric Brownian Motion and a Student-t distribution to provide probabilistic forecasts, and features a live Streamlit dashboard to visualize the real-time 95% confidence intervals for BTCUSDT hourly price movements.

![Dashboard Preview](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

## 🚀 Features

- **Live Dashboard**: Interactive Streamlit dashboard to visualize real-time BTCUSDT prices and forecasts.
- **Advanced Forecasting**: Geometric Brownian Motion (GBM) combined with a Student-t distribution.
- **Walk-Forward Backtesting**: Robust backtesting methodology to validate predictive accuracy over time.
- **Real-Time Data**: Fetches and processes live market data for up-to-date insights.
- **Confidence Intervals**: Calculates and visualizes the 95% confidence interval for upcoming price movements.

## 🛠️ Technology Stack

- **Python 3**
- **Streamlit**: For the interactive web dashboard.
- **Pandas & NumPy**: For robust data manipulation and numerical calculations.
- **Scipy**: For statistical modeling (Student-t distribution).
- **SQLite**: Local caching and data storage.

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/agam263/bitcoin-range-predictor.git
   cd bitcoin-range-predictor
   ```

2. **Set up a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Usage

To start the live Streamlit dashboard, run:
```bash
streamlit run app.py
```
*(or if using the challenge folder)*
```bash
streamlit run challenge/app.py
```

### Note on Streamlit Community Cloud
If deploying to Streamlit Community Cloud, be aware that the `predictions.db` SQLite database is ephemeral and will reset when the application sleeps or restarts. For persistent history across sessions in a cloud environment, consider swapping the SQLite connection for a remote database like Postgres or Supabase.

## 📊 Project Structure

- `app.py`: Main Streamlit application and dashboard UI.
- `backtest.py`: Walk-forward backtesting framework for model validation.
- `data_fetcher.py`: Connects to external APIs to retrieve real-time and historical BTCUSDT data.
- `predictor.py`: Core logic for the Geometric Brownian Motion and Student-t distribution forecasting model.

## 🧠 Model Methodology

The system models asset price paths using a modified Geometric Brownian Motion approach. Instead of assuming standard normal distribution for returns, it fits a **Student-t distribution** to capture the heavier tails and extreme volatility inherent in cryptocurrency markets. This produces a much more robust and realistic 95% confidence band compared to traditional models.

## 📝 License

This project is open-source and available under the MIT License.

---
*Built with ❤️ for quantitative finance and crypto enthusiasts.*
