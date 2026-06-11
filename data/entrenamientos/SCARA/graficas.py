import scipy.io as sio
import matplotlib.pyplot as plt
import os

name_robot = "SCARA"

# Crear carpeta para guardar PDFs
os.makedirs("graficas", exist_ok=True)

# Lista de archivos a procesar
archivos = [
    ("data_probe/scara/resultados_IK_SCARA.mat", "SCARA"),
    ("data_probe/scara/resultados_IK_SCARA_ECR.mat", "SCARA_ECR")
]

for archivo, sufijo in archivos:
    print(f"\nProcesando {archivo}...")
    
    # === 1. Cargar el archivo .mat ===
    data = sio.loadmat(archivo)

    # === 2. Extraer los datos relevantes ===
    ik_times = data["ik_times"].flatten()      # Asegura vector 1D
    errors = data["errors"].flatten()          # Asegura vector 1D

    # === 3. Graficar los tiempos ===
    plt.figure(figsize=(10, 5))
    plt.plot(ik_times*1000, ".",label="Tiempo IK por muestra")
    plt.title(f"Tiempo en la obtención de la solución de IK, por muestra ({name_robot} - {sufijo})")
    plt.xlabel("Puntos de muestra")
    plt.ylabel("Tiempo (ms)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    pdf_time = f"graficas/tiempos_{sufijo}.pdf"
    plt.savefig(pdf_time, format='pdf', bbox_inches='tight')
    print(f"  ✅ Gráfica de tiempos guardada: {pdf_time}")
    plt.close()

    # === 4. Graficar los errores ===
    plt.figure(figsize=(10, 5))
    plt.plot(errors, ".",label="Error por muestra")
    plt.yscale("log")
    plt.title(f"Error en la obtención de la solución de IK, por muestra ({name_robot} - {sufijo})")
    plt.xlabel("Puntos de muestra")
    plt.ylabel("Error Euclidiano (m)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    pdf_error = f"graficas/errores_{sufijo}.pdf"
    plt.savefig(pdf_error, format='pdf', bbox_inches='tight')
    print(f"  ✅ Gráfica de errores guardada: {pdf_error}")
    plt.close()

print("\n✅ Todas las gráficas han sido generadas y guardadas en la carpeta 'graficas/'")
