import numpy as np
from sklearn.linear_model import LinearRegression

# Data training (umur, pengeluaran dalam juta)
umur = np.array([20, 22, 25, 30, 40, 50]).reshape(-1, 1)
pengeluaran = np.array([1, 1.2, 1.5, 2, 4, 6])

# Buat model
model = LinearRegression()
model.fit(umur, pengeluaran)

print("program dimulai")

# Input dari user
u = int(input("Masukkan umur: "))

print("program selesai")

# Prediksi
prediksi = model.predict([[u]])

print(f"Estimasi pengeluaran: {prediksi[0]:.2f} juta")