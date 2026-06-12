import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.io import savemat
from data.Screws_ik_version_final.toolbox.screws_code import joint2twist, forward_kinematics_poe, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_one, paden_kahan_two
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_three

# =====================================================
# CONFIGURACIÓN DEL ROBOT
# =====================================================
n = 4
D3 = 0.45

# Puntos característicos
po = np.array([0, 0, 0])
pf = np.array([0, -D3, 0])
pp = np.array([0, -D3, D3])

# Ejes de las articulaciones
AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])
Point = np.column_stack([po, po, pf, pf])

JointType = ['rot'] * n
JointType[3] = 'tra'
Axis = np.column_stack([AxisZ, AxisY, AxisY, AxisZ])

# Twists para todas las articulaciones
Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

# Pose home del efector
Hst0 = np.array([[1, 0, 0, 0],
                 [0, 1, 0, -D3],
                 [0, 0, 1, D3],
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
    ( -0.5,0.5)                  # θ4 (prismática) 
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
        ThSTR = np.zeros((4, 4))

        # --------------------------------
        # 🔹 Medición del tiempo de IK
        # --------------------------------
        start_time = time.perf_counter()

        # Paso 1: Calcular θ4 (prismática)
        pkf = H_deseada @ np.linalg.inv(Hst0) @ np.append(pf, 1)
        Theta4 = pardos_gotor_three(Twist[:, 3:4], pf, po, np.linalg.norm(pkf[0:3] - po))
        ThSTR[0:2, 3] = Theta4[0]
        ThSTR[2:4, 3] = Theta4[1]

        # Paso 2: Resolver θ1 y θ2
        pkf = H_deseada @ np.linalg.inv(Hst0) @ np.append(pf, 1)
        for i in range(2):
            TwMag_4 = np.hstack((Twist[:, 3], Theta4[i]))
            Hpf = expScrew(TwMag_4) @ np.append(pf, 1)
            pff = Hpf[:3]
            Th1Th2 = paden_kahan_two(Twist[:, 0], Twist[:, 1], pff, pkf[:3])
            ThSTR[2*i, 0:2] = Th1Th2[0]
            ThSTR[2*i+1, 0:2] = Th1Th2[1]

        # Paso 3: Resolver θ3
        noap_if = H_deseada @ np.linalg.inv(Hst0) @ np.append(pp, 1)
        for i in range(4):
            TwMag_4 = np.hstack((Twist[:, 3], ThSTR[i, 3]))
            Hpp = expScrew(TwMag_4) @ np.append(pp, 1)
            pfp = Hpp[:3]
            pkp = np.linalg.inv(expScrew(np.hstack((Twist[:, 0], ThSTR[i, 0])))) @ noap_if
            pkp = np.linalg.inv(expScrew(np.hstack((Twist[:, 1], ThSTR[i, 1])))) @ pkp
            ThSTR[i, 2] = paden_kahan_one(Twist[:, 2:3], pfp, pkp[:3])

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

"""
# =====================================================
# GUARDADO DE RESULTADOS EN ARCHIVO .MAT
# =====================================================
from scipy.io import savemat
import datetime

# Crear nombre del archivo con marca temporal
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"data_probe/endo/resultados_IK_ENDO_version_distinta.mat"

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

print(f"\n✅ Resultados guardados correctamente en: {filename}")"""