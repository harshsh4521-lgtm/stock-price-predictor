#Stock Price Predictor using Machine Learning

**Stock Price Predictor** is a Python-based machine learning project that uses historical stock closing prices to predict the next day’s price using Linear Regression. The model leverages Yahoo Finance data via `yfinance`, processes it with `pandas`, and visualizes the prediction results using `matplotlib`. This project demonstrates basic time series forecasting and data-driven financial analysis.

---

##Overview

- 📉 Download historical stock data (e.g., Apple - AAPL)
- 🧠 Train a **Linear Regression** model to predict next-day closing prices
- 📊 Visualize actual vs predicted stock prices
- 📈 Evaluate model performance using Mean Squared Error (MSE)

---

##Tech Stack

- Python 3.x
- [yfinance](https://pypi.org/project/yfinance/)
- pandas
- numpy
- scikit-learn
- matplotlib

---

##How to Run

1. **Install dependencies** (create a virtual environment if desired):
   ```bash
   pip install yfinance pandas numpy scikit-learn matplotlib
