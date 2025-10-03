"""
Stock Price Predictor using Linear Regression

Author: Harsh Sharma
Date: October 2025
"""

#  Step 0: Auto-install missing packages
import subprocess
import sys

required = ['yfinance', 'pandas', 'numpy', 'scikit-learn', 'matplotlib']
for package in required:
    try:
        __import__(package if package != 'scikit-learn' else 'sklearn')
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

#  Step 1: Import packages
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Step 2: Download stock data
ticker = 'AAPL'  # You can change this
df = yf.download(ticker, start='2018-01-01', end='2023-12-31')

#  Step 3: Prepare the data
df = df[['Close']].copy()
df['Target'] = df['Close'].shift(-1)
df.dropna(inplace=True)

#  Step 4: Features and Labels
X = df[['Close']].values
y = df['Target'].values

# Step 5: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Step 6: Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predict and Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"\n📉 Mean Squared Error: {mse:.4f}\n")

# Step 8: Plot Results
plt.figure(figsize=(12, 6))
plt.plot(y_test, label='Actual Price', linewidth=2)
plt.plot(y_pred, label='Predicted Price', linewidth=2, linestyle='--')
plt.title(f'{ticker} Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Stock Price (USD)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
