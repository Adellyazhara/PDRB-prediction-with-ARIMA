# Import library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# Load data
df = pd.read_csv('C:/Users/Lenovo/Documents/KULIAH/Bismillah laporan PKL/Data_PDRB 2011-2024.csv')
df['Tahun'] = pd.to_datetime(df['Tahun'], format='%Y')
df.set_index(['Tahun'], inplace=True)

# Pilih sektor
sector = 'A. Pertanian, Kehutanan, dan Perikanan'
data = df[sector]

# Plot data awal
data.plot(title=f'Data PDRB Tahunan - {sector}', marker='o')
plt.ylabel('Nilai PDRB')
plt.xlabel('Tahun')
plt.grid(True)
plt.show()

# TRAIN sampai 2021
train = data[data.index.year <= 2021]
test = data[(data.index.year >= 2022) & (data.index.year <= 2024)]

# Fit ARIMA model
model = sm.tsa.ARIMA(train, order=(1,1,1))
result = model.fit()

# Plot diagnostik residual
result.plot_diagnostics(figsize=(14, 8), lags=5)
plt.show()

# Prediksi 5 tahun: 2022–2026
forecast = result.get_forecast(steps=5)
predicted_mean = forecast.predicted_mean
conf_int = forecast.conf_int()
forecast_years = pd.date_range(start='2022', periods=5, freq='YS')

predicted_mean.index = forecast_years
conf_int.index = forecast_years

# Plot hasil prediksi dan data aktual
plt.figure(figsize=(12, 6))
plt.plot(data, label='Data Aktual', marker='o')
plt.plot(predicted_mean, label='Prediksi ARIMA (2022–2026)', marker='o', linestyle='--')
plt.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                 color='gray', alpha=0.3, label='Confidence Interval')
plt.title(f'Prediksi PDRB Sektor - {sector} (2022–2026)')
plt.xlabel('Tahun')
plt.ylabel('Nilai PDRB')
plt.legend()
plt.grid(True)
plt.show()

# -------------------------
# Hitung MAPE untuk tahun 2022–2024 (jika data aktual tersedia)
actual = data[data.index.year.isin([2022, 2023, 2024])]

if not actual.empty and len(actual) == 3:
    mape = np.mean(np.abs((actual.values - predicted_mean[:3].values) / actual.values)) * 100
    print(f'MAPE untuk tahun 2022–2024: {mape:.2f}%')
else:
    print("Data aktual tahun 2022–2024 tidak lengkap, MAPE tidak bisa dihitung.")

print("\nPrediksi PDRB tahun 2025 dan 2026:")
print(predicted_mean[3:])
