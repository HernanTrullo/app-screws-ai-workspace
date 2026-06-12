import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np

# === 1. Cargar el archivo .mat ===
data = sio.loadmat("data_probe/ur/resultadosECR.mat")
name = "AN5 ECR"
# === 2. Extraer los datos relevantes ===
ik_times = data["ik_times"].flatten()      # Asegura vector 1D
errors = data["errors"].flatten()          # Asegura vector 1D


# ========================
# Filtrado de outliers
# ========================
Q1, Q3 = np.percentile(errors, [25, 75])
IQR = Q3 - Q1
umbral = 1.5 * IQR
valid_mask = (errors >= Q1 - umbral) & (errors <= Q3 + umbral)
valid_errors = errors[valid_mask]
valid_times = ik_times[valid_mask]

# === 3. Graficar los tiempos ===
plt.figure(figsize=(10, 5))
plt.plot(ik_times*1000, ".",label="Tiempo IK por muestra")
plt.title(f"Tiempo en la obtención de la solución de IK, por muestra ({name})")
plt.xlabel("Puntos de muestra")
plt.ylabel("Tiempo (ms)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# === 4. Graficar los errores ===
plt.figure(figsize=(10, 5))
plt.plot(errors, ".",label="Error por muestra")
plt.yscale("log")
plt.title(f"Error en la obtención de la solución de IK, por muestra ({name})")
plt.xlabel("Puntos de muestra")
plt.ylabel("Error Euclidiano (m)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
