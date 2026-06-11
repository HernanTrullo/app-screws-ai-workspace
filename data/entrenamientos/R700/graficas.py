import scipy.io as sio
import matplotlib.pyplot as plt

name_robot = "R700"
# === 1. Cargar el archivo .mat ===
data = sio.loadmat("data_probe/r700/resultados_IK_R700.mat")

# === 2. Extraer los datos relevantes ===
ik_times = data["ik_times"].flatten()      # Asegura vector 1D
errors = data["errors"].flatten()          # Asegura vector 1D

# === 3. Graficar los tiempos ===
plt.figure(figsize=(10, 5))
plt.plot(ik_times*1000, ".",label="Tiempo IK por muestra")
plt.title(f"Tiempo en la obtención de la solución de IK, por muestra ({name_robot})")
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
plt.title(f"Error en la obtención de la solución de IK, por muestra ({name_robot})")
plt.xlabel("Puntos de muestra")
plt.ylabel("Error Euclidiano (m)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
