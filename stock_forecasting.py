
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import yfinance as yf

# Download stock data
ticker = "AAPL"
data = yf.download(ticker, start="2020-01-01", end="2024-01-01")

# Prepare dataset
data = data[['Close']]
data['Prediction'] = data[['Close']].shift(-30)

X = np.array(data.drop(['Prediction'], axis=1))[:-30]
y = np.array(data['Prediction'])[:-30]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
mse = mean_squared_error(y_test, predictions)
print(f"Mean Squared Error: {mse}")

# Forecast next 30 days
future_X = np.array(data.drop(['Prediction'], axis=1))[-30:]
future_predictions = model.predict(future_X)

print("\nNext 30-Day Forecast:")
print(future_predictions)

# Visualization
plt.figure(figsize=(10,5))
plt.plot(y_test, label='Actual Prices')
plt.plot(predictions, label='Predicted Prices')
plt.title(f'{ticker} Stock Price Prediction')
plt.xlabel('Days')
plt.ylabel('Price')
plt.legend()
plt.show()
