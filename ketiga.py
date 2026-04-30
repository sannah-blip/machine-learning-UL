import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

print("=== Prediksi Pengeluaran + Kategori ===")

# DATA TRAINING
umur = np.array([20, 22, 25, 30, 40, 50]).reshape(-1, 1)
pengeluaran = np.array([6, 3, 1.5, 2, 4, 2])

# TRAIN MODEL
model = LinearRegression()
model.fit(umur, pengeluaran)

# INPUT USER
u = int(input("Masukkan umur: "))
pred = model.predict([[u]])[0]

# KATEGORI PENGELUARAN
if pred < 2:
    kategori = "Hemat 🟢"
elif pred < 4:
    kategori = "Sedang 🟡"
else:
    kategori = "Boros 🔴"

print(f"\nHasil prediksi: {pred:.2f} juta")
print(f"Kategori: {kategori}")

# ===== GRAFIK =====
plt.scatter(umur, pengeluaran, color='blue', label="Data Asli")

# garis prediksi
x_line = np.linspace(20, 50, 100).reshape(-1, 1)
y_line = model.predict(x_line)


# titik user
plt.scatter(u, pred, color='green', s=100, label="Kamu")

plt.xlabel("Umur")
plt.ylabel("Pengeluaran (juta)")
plt.title("Prediksi Pengeluaran Berdasarkan Umur")
plt.legend()
plt.show()