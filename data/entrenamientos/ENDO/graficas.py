import scipy.io as sio
import matplotlib.pyplot as plt

# === 1. Cargar el archivo .mat ===
data = sio.loadmat("data_probe/endo/resultados_IK_ENDO_IA_High_precise400_ECR_th4.mat")

# === 2. Extraer los datos relevantes ===
ik_times = data["ik_times"].flatten()      # Asegura vector 1D
errors = data["errors"].flatten()          # Asegura vector 1D

# === 3. Graficar los tiempos ===
plt.figure(figsize=(10, 5))
plt.plot(ik_times*1000, ".",label="Tiempo IK por muestra")
plt.title("Tiempo en la obtención de la solución de IK, por muestra (ENDO ECR)")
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
plt.title("Error en la obtención de la solución de IK, por muestra (ENDO ECR)")
plt.xlabel("Puntos de muestra")
plt.ylabel("Error Euclidiano (m)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
