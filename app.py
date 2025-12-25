from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

# load data, model & scaler
df = pd.read_csv("data_car.csv")
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
median_price = df["Price"].median()
total_data = len(df)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None

    if request.method == "POST":
        price = float(request.form["price"])

        data = pd.DataFrame({"Price": [price]})
        data["Price_scaled"] = scaler.transform(data[["Price"]])

        pred = model.predict(data[["Price_scaled"]])[0]
        proba = model.predict_proba(data[["Price_scaled"]])[0].tolist()

        prediction = "Harga Tinggi (1)" if pred == 1 else "Harga Rendah (0)"

    return render_template(
        "index.html",
        prediction=prediction,
        proba=proba,
        median_price=int(median_price),
        total_data=total_data,
    )


@app.route("/visualisasi")
def visualisasi():
    # histogram harga
    counts, edges = np.histogram(df["Price"], bins=10)
    price_labels = [f"{int(edges[i]):,} - {int(edges[i+1]):,}" for i in range(len(edges)-1)]
    price_counts = counts.tolist()

    # distribusi tahun
    year_counts = df["Year"].value_counts().sort_index()
    year_labels = year_counts.index.astype(str).tolist()
    year_values = year_counts.values.tolist()

    # sample scatter Price vs Kilometer
    sample = df[["Price", "Kilometer"]].sample(n=min(200, len(df)), random_state=0)
    scatter_price = sample["Price"].tolist()
    scatter_km = sample["Kilometer"].tolist()

    return render_template(
        "visualisasi.html",
        price_labels=price_labels,
        price_counts=price_counts,
        year_labels=year_labels,
        year_values=year_values,
        scatter_price=scatter_price,
        scatter_km=scatter_km,
        median_price=int(median_price),
        total_data=total_data,
    )


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
