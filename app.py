from flask import Flask, render_template
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import os

app = Flask(__name__)

@app.route("/")
def index():
    # ===============================
    # LOAD DATA
    # ===============================
    df = pd.read_csv(
        "household_power_consumption.csv",
        sep=";",
        na_values="?",
        low_memory=False
    )

    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    df.set_index("Datetime", inplace=True)
    ts = df["Global_active_power"].astype(float).interpolate()

    # ===============================
    # STATISTIK
    # ===============================
    stats = {
        "total": int(ts.count()),
        "mean": round(ts.mean(), 3),
        "min": round(ts.min(), 3),
        "max": round(ts.max(), 3),
        "std": round(ts.std(), 3),
    }

    # ===============================
    # BUAT FOLDER PLOT
    # ===============================
    os.makedirs("static/plots", exist_ok=True)

    # ===============================
    # PLOT 1: TIME SERIES
    # ===============================
    plt.figure(figsize=(10,4))
    plt.plot(ts.iloc[:100000], linewidth=0.4)
    plt.title("Time Series Konsumsi Listrik (Sampel)")
    plt.xlabel("Waktu")
    plt.ylabel("kW")
    plt.tight_layout()
    plt.savefig("static/plots/timeseries.png")
    plt.close()

    # ===============================
    # PLOT 2: BULANAN
    # ===============================
    monthly = ts.resample("M").mean()

    plt.figure(figsize=(10,4))
    plt.plot(monthly)
    plt.title("Rata-rata Konsumsi Listrik Bulanan")
    plt.xlabel("Waktu")
    plt.ylabel("kW")
    plt.tight_layout()
    plt.savefig("static/plots/monthly_avg.png")
    plt.close()

    # ===============================
    # PLOT 3: DECOMPOSITION
    # ===============================
    decomposition = seasonal_decompose(monthly.dropna(), period=12)

    fig = decomposition.plot()
    fig.set_size_inches(10,6)
    plt.tight_layout()
    plt.savefig("static/plots/decomposition.png")
    plt.close()

    return render_template("index.html", stats=stats)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)