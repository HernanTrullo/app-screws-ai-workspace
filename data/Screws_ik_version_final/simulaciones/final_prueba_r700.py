import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.io import savemat
from data.Screws_ik_version_final.toolbox.screws_code import joint2twist, forward_kinematics_poe, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_one, paden_kahan_two
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_seven

# =====================================================
# CONFIGURACIÓN DEL ROBOT
# =====================================================
n = 5
D3 = 0.45
D4 = 0.45

# Puntos característicos
po = np.array([0, 0, 0])
pf = np.array([0, 0, D3])
pp = np.array([0, 0, D3+D4])

# Ejes de las articulaciones
AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])
Point = np.column_stack([po, po, pf, pp, pp])

JointType = ['rot'] * 5
Axis = np.column_stack([AxisZ, AxisY, AxisY, AxisY, AxisZ])

# Twists para todas las articulaciones
Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

# Pose home del efector
Hst0 = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 1, D3+D4],
                 [0, 0, 0, 1]])

# =====================================================
# GENERACIÓN DE CONFIGURACIONES ALEATORIAS
# =====================================================
num_samples = 1000
np.random.seed(42)

# Rango de articulaciones
theta_ranges = [
    (-np.pi, np.pi),        # θ1
    (-np.pi, np.pi),        # θ2
    (-np.pi, np.pi),        # θ3
    (-np.pi, np.pi),        # θ4
    (-np.pi, np.pi)         # θ5
]

# Generar configuraciones articulares aleatorias
thetas_random = np.column_stack([
    np.random.uniform(lo, hi, num_samples)
    for lo, hi in theta_ranges
])

# =====================================================
# CINEMÁTICA INVERSA Y VERIFICACIÓN
# =====================================================
errors = np.zeros(num_samples)
ik_times = np.zeros(num_samples)   # <--- nuevo vector de tiempos
failed_cases = []

for k in range(num_samples):
    # FK deseada
    H_deseada = forward_kinematics_poe(np.vstack((Twist, thetas_random[k]))) @ Hst0
    pd = H_deseada[:3, 3]

    try:
        ThSTR = np.zeros((8, 5))

        # --------------------------------
        # 🔹 Medición del tiempo de IK
        # --------------------------------
        start_time = time.perf_counter()

        # Paso 1: Calcular θ1, θ2, θ3  PG7
        pkp = H_deseada @ np.linalg.inv(Hst0) @ np.append(pp, 1)
        Theta123 = pardos_gotor_seven(Twist[:, 0],Twist[:, 1], Twist[:, 2], pp, pkp[0:3])
        
        if Theta123 is not None:
            ThSTR[:4, :3] = Theta123
        
        
        noapHst0ip = H_deseada @ np.linalg.inv(Hst0) @ np.append(pp, 1)
        for i in range(0, 8, 2):
            pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 0], ThSTR[i, 0]))) @ noapHst0ip
            pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 1], ThSTR[i, 1]))) @ pk2pt
            pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 2], ThSTR[i, 2]))) @ pk2pt
            pk2p = pk2pt[:3]
            t4t5 = paden_kahan_two(Twist[:, 3], Twist[:, 4], pp, pk2p)
            ThSTR[i:i+2, 3:5] = t4t5

        

        # Paso 4: Verificación FK
        best_err = np.inf
        for i in range(4):
            TwMagi = np.vstack((Twist[:, :4], ThSTR[i, :4]))
            Hsol = forward_kinematics_poe(TwMagi) @ Hst0
            err = np.linalg.norm(Hsol[:3, 3] - pd)
            best_err = min(best_err, err)

        # 🔹 Fin del cálculo IK
        end_time = time.perf_counter()
        ik_times[k] = end_time - start_time  # Tiempo por muestra (en segundos)
        errors[k] = best_err

        if best_err > 1e-4:
            failed_cases.append({
                "index": k,
                "thetas_original": thetas_random[k],
                "error": best_err,
                "position_deseada": pd
            })

    except Exception as e:
        print(f"⚠️ Error en muestra {k}: {e}")
        errors[k] = np.nan
        ik_times[k] = np.nan
        failed_cases.append({
            "index": k,
            "thetas_original": thetas_random[k],
            "error": np.nan,
            "position_deseada": pd,
            "exception": str(e)
        })


# =====================================================
# RESULTADOS
# =====================================================
# Filtrar NaN
valid_errors = errors[~np.isnan(errors)]

print("====================================")
print(f"Número total de muestras: {num_samples}")
print(f"Soluciones válidas: {len(valid_errors)}")
print(f"Fallidas o con error alto: {len(failed_cases)}")
print("------------------------------------")
print(f"Error promedio: {np.nanmean(errors):.2e} m")
print(f"Error máximo: {np.nanmax(errors):.2e} m")
print("====================================")

# =====================================================
# GRÁFICO DE ERRORES
# =====================================================
plt.figure(figsize=(10, 5))
plt.plot(errors, markersize=4, alpha=0.7)
plt.xlabel("Índice de muestra")
plt.ylabel("Error cartesiano [m]")
plt.title("Error entre posición deseada y obtenida (FK tras IK)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =====================================================
# RESUMEN DE CASOS FALLIDOS
# =====================================================
if failed_cases:
    print("\nCasos con error alto o fallo:")
    for fail in failed_cases[:10]:  # mostrar primeros 10
        print(f" - Índice {fail['index']}: Error = {fail['error']:.2e}")
else:
    print("\n✅ Todas las configuraciones se resolvieron correctamente.")



# =====================================================
# RESULTADOS DE TIEMPOS
# =====================================================
valid_times = ik_times[~np.isnan(ik_times)]

print("\n====================================")
print("      ANÁLISIS DE TIEMPOS IK        ")
print("====================================")
print(f"Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
print(f"Tiempo máximo:   {np.max(valid_times)*1000:.3f} ms")
print(f"Tiempo mínimo:   {np.min(valid_times)*1000:.3f} ms")
print("====================================")

# Gráfico opcional de tiempos
plt.figure(figsize=(10, 5))
plt.plot(valid_times * 1000, alpha=0.6)
plt.xlabel("Índice de muestra")
plt.ylabel("Tiempo de resolución IK [ms]")
plt.title("Tiempo de cómputo por muestra (IK)")
plt.grid(True)
plt.tight_layout()
plt.show()


# =====================================================
# GUARDADO DE RESULTADOS EN ARCHIVO .MAT
# =====================================================
from scipy.io import savemat
import datetime

# Crear nombre del archivo con marca temporal
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"data_probe/r700/resultados_IK_R700.mat"

# Crear diccionario con los datos relevantes
data_to_save = {
    "errors": errors,             # vector completo de errores (NaN incluidos)
    "ik_times": ik_times,         # vector de tiempos por muestra
    "valid_errors": valid_errors, # errores válidos (sin NaN)
    "valid_times": valid_times,   # tiempos válidos
    "failed_cases_count": len(failed_cases),
    "num_samples": num_samples
}

# Guardar el archivo
savemat(filename, data_to_save)

print(f"\n✅ Resultados guardados correctamente en: {filename}")
