# ============================================================
# TA-12: Jurnal Eksplorasi Data Time Series
# Judul: Analisis Time Series Konsumsi Listrik Rumah Tangga
# Dataset: Household Electric Power Consumption (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

# ============================================================
# JURNAL PART 1: The First Encounter (Setup & Cleaning)
# ============================================================

print("=== JURNAL PART 1: SETUP & CLEANING ===")

# 🔥 PASTIKAN NAMA FILE SESUAI YANG ADA DI FOLDER
df = pd.read_csv(
    "household_power_consumption.csv",
    sep=';',
    na_values='?',
    low_memory=False
)

print("Shape data:", df.shape)
print("\nKolom data:")
print(df.columns)

# Gabungkan Date dan Time → Datetime
df['Datetime'] = pd.to_datetime(
    df['Date'] + ' ' + df['Time'],
    format='%d/%m/%Y %H:%M:%S'
)

df.set_index('Datetime', inplace=True)
df.drop(columns=['Date', 'Time'], inplace=True)

# Ambil variabel utama
ts = df['Global_active_power'].astype(float)

print("\nMissing value sebelum interpolasi:", ts.isnull().sum())

# Interpolasi
ts = ts.interpolate(method='time')

print("Missing value setelah interpolasi:", ts.isnull().sum())

print(f"Jumlah total data: {ts.count()}")
print(f"Jumlah data duplikat: {ts.duplicated().sum()}")
print(f"Jumlah data unik: {ts.nunique()}")

print("\nStatistik deskriptif:")
print(ts.describe())

# ============================================================
# JURNAL PART 2: Visual Inspection
# ============================================================

print("\n=== JURNAL PART 2: VISUAL INSPECTION ===")

plt.figure(figsize=(12,5))
plt.plot(ts.iloc[:100000], linewidth=0.5)
plt.title("Konsumsi Listrik Global (Data Asli - Sampel)")
plt.xlabel("Waktu")
plt.ylabel("Global Active Power (kW)")
plt.grid()
plt.show()

monthly_avg = ts.resample('M').mean()

plt.figure(figsize=(12,5))
plt.plot(monthly_avg)
plt.title("Rata-rata Konsumsi Listrik Bulanan")
plt.xlabel("Waktu")
plt.ylabel("Global Active Power (kW)")
plt.grid()
plt.show()

# ============================================================
# JURNAL PART 3: Decomposing the Pattern
# ============================================================

print("\n=== JURNAL PART 3: DECOMPOSITION ===")

decomposition = seasonal_decompose(
    monthly_avg.dropna(),
    model='additive',
    period=12
)

decomposition.plot()
plt.tight_layout()
plt.show()

# ============================================================
# JURNAL PART 4: Statistical Health Check
# ============================================================

print("\n=== JURNAL PART 4: STASIONERITAS ===")

rolling_mean = monthly_avg.rolling(12).mean()
rolling_std = monthly_avg.rolling(12).std()

plt.figure(figsize=(12,5))
plt.plot(monthly_avg, label='Data Asli')
plt.plot(rolling_mean, label='Rolling Mean (12 bulan)')
plt.plot(rolling_std, label='Rolling Std (12 bulan)')
plt.legend()
plt.grid()
plt.show()

adf_result = adfuller(monthly_avg.dropna())

print("ADF Statistic:", adf_result[0])
print("p-value:", adf_result[1])

if adf_result[1] <= 0.05:
    print("Kesimpulan: Data STASIONER")
else:
    print("Kesimpulan: Data TIDAK STASIONER")

print("\n=== ANALISIS SELESAI ===")
