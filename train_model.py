import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB

# load dataset (gunakan file yang ada di folder)
df = pd.read_csv("data_car.csv")

# label HighPrice: 1 jika Price > median, 0 jika <= median
price_median = df["Price"].median()
df["HighPrice"] = (df["Price"] > price_median).astype(int)

# fitur sederhana: Price diskalakan 0-1
scaler = MinMaxScaler(feature_range=(0, 1))
df["Price_scaled"] = scaler.fit_transform(df[["Price"]])

X = df[["Price_scaled"]]
y = df["HighPrice"]

# train model
model = GaussianNB()
model.fit(X, y)

# save model & scaler
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model & Scaler saved successfully (HighPrice label)")
