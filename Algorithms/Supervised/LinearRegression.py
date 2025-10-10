import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import pandas as pd
import joblib

# Real dataset for benglore house price sample
data = [
    {"area_sqrt": 900, "price_inr": 5500000},
    {"area_sqrt": 1200, "price_inr": 6500000},
    {"area_sqrt": 1500, "price_inr": 8100000},
    {"area_sqrt": 1800, "price_inr": 9000000},
    {"area_sqrt": 2100, "price_inr": 11500000},
    {"area_sqrt": 2400, "price_inr": 12500000},
    {"area_sqrt": 2700, "price_inr": 13500000},
    {"area_sqrt": 3000, "price_inr": 14500000},
    {"area_sqrt": 3300, "price_inr": 16200000},
    {"area_sqrt": 3600, "price_inr": 19000000},
    {"area_sqrt": 3900, "price_inr": 20500000},
 ]
df = pd.DataFrame(data)
# print(df)

sizes = df['area_sqrt']
prices = df['price_inr']
# print(prices)


plt.figure(figsize=(10, 6))
plt.scatter(sizes, prices, color='blue', marker='o', label='Data Points')

plt.xlabel("Area (Srft)")
plt.ylabel("Prices (INR)")
plt.title("Bengaluru House Prices vs Area")
plt.legend()
plt.grid(True)


# model training part -----------

model = LinearRegression()

model.fit(sizes.values.reshape(-1, 1), prices)
predictions = model.predict(sizes.values.reshape(-1, 1))

print(predictions)

mse = mean_squared_error(prices, predictions)
print(f"Mean Squared Error: {mse}")

plt.plot(sizes, predictions, color='red', linewidth=2, label='Linear Regression Line')
plt.legend()


# --------------------------

plt.show()

joblib.dump(model, "bengaluru_house_price_model.pkl")






