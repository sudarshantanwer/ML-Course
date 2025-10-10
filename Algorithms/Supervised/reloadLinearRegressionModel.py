import joblib
import numpy as np

loaded_model = joblib.load("bengaluru_house_price_model.pkl")

# print(dir(loaded_model))

for attr, value in loaded_model.__dict__.items():
    print(f"{attr}: {value}")

new_area = np.array([[12000]])
predicted_price = loaded_model.predict(new_area)
print(f"\n💰 Predicted price for {new_area[0][0]} sqft: INR {predicted_price[0]:,.0f}")
