# -*- coding: utf-8 -*-
"""
Integración del método STR1 (PG1 + PG4 + PK1) con métricas y configuraciones aleatorias.
Autor: Hernan Trullo (adaptado)
Fecha: 2025
"""

import numpy as np
import time
import datetime
import matplotlib.pyplot as plt
from scipy.io import savemat

# Toolbox (deben existir en tu path)
from data.Screws_ik_version_final.toolbox.screws_code import joint2twist, forward_kinematics_poe, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_one
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_one, pardos_gotor_four

# -----------------------------
# CONFIGURACIÓN DEL ROBOT
# -----------------------------
po = np.array([0.0, 0.0, 0.0])
pr = np.array([0.4, 0.0, 0.0])
pf = np.array([0.65, 0.0, 0.0])
pp = np.array([0.65, 0.125, 0.0])
Point = np.column_stack([po, pr, pf, pp])

AxisY = np.array([0.0, 1.0, 0.0])
Axis = np.column_stack([AxisY, AxisY, AxisY, -AxisY])
JointType = ['rot', 'rot', 'tra', 'rot']

Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
n = len(JointType)
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

Hst0 = np.array([[-1, 0, 0, 0.65],
                 [ 0, 0,-1, 0.125],
                 [ 0,-1, 0, 0.0],
                 [ 0, 0, 0, 1.0]])

# -----------------------------
# PARÁMETROS DE PRUEBA
# -----------------------------
np.random.seed(42)
num_samples = 1000
error_threshold = 1e-4  # metros

theta_ranges = [
    (-np.pi, np.pi),
    (-np.pi, np.pi),
    (0,0),
    (-np.pi, np.pi)
]

thetas_random = np.column_stack([
    np.random.uniform(lo, hi, num_samples) for (lo, hi) in theta_ranges
])

# -----------------------------
# ESTRUCTURAS DE ALMACENAMIENTO
# -----------------------------
errors = np.full(num_samples, np.nan)
ik_times = np.full(num_samples, np.nan)
failed_cases = []

# -----------------------------
# FUNCIÓN AUXILIAR STR1
# -----------------------------
def solve_STR1_for_H(H_deseada, Twist, Hst0):
    """
    Ejecuta el método STR1 (PG1 + PG4 + PK1)
    """
    try:
        ThSTR = np.zeros((2, 6))
        pkp = H_deseada @ np.linalg.inv(Hst0) @ np.append(pf, 1)
        ThSTR[0, 2] = pardos_gotor_one(Twist[:, 2:3], pf, pkp[:3])
        ThSTR[1, 2] = ThSTR[0, 2]

        pfp = expScrew(np.hstack((Twist[:, 2], ThSTR[0, 2]))) @ np.append(pf, 1)
        th12 = pardos_gotor_four(Twist[:, 0], Twist[:, 1], pfp[:3], pkp[:3])
        ThSTR[0:2, 0:2] = th12

        noapHst0io = H_deseada @ np.linalg.inv(Hst0) @ np.append(po, 1)
        for i in range(2):
            pk3p = np.linalg.inv(expScrew(np.hstack((Twist[:, 0], ThSTR[i, 0])))) @ noapHst0io
            pk3p = np.linalg.inv(expScrew(np.hstack((Twist[:, 1], ThSTR[i, 1])))) @ pk3p
            pk3p = np.linalg.inv(expScrew(np.hstack((Twist[:, 2], ThSTR[i, 2])))) @ pk3p
            ThSTR[i, 3] = paden_kahan_one(Twist[:, 3:4], po, pk3p[:3])

        pd = H_deseada[:3, 3]
        best_err = np.inf
        best_theta = None

        for i in range(2):
            twmagi = np.vstack((Twist[:, :4], ThSTR[i, :4]))
            Hsol = forward_kinematics_poe(twmagi) @ Hst0
            p_sol = Hsol[:3, 3]
            err = np.linalg.norm(p_sol - pd)
            if err < best_err:
                best_err = err
                best_theta = ThSTR[i, :4].copy()

        return best_theta, best_err, None

    except Exception as e:
        return None, np.inf, str(e)

# -----------------------------
# BUCLE PRINCIPAL
# -----------------------------
for k in range(num_samples):
    thetas_k = thetas_random[k, :]
    TwMag_k = np.vstack((Twist[:, :4], thetas_k[:4]))
    H_deseada = forward_kinematics_poe(TwMag_k) @ Hst0
    pd = H_deseada[:3, 3]

    try:
        start = time.perf_counter()
        theta_sol, err_val, exc = solve_STR1_for_H(H_deseada, Twist, Hst0)
        end = time.perf_counter()

        ik_times[k] = end - start
        errors[k] = err_val

        if exc is not None or theta_sol is None or err_val > error_threshold:
            failed_cases.append({
                "index": k,
                "thetas_original": thetas_k,
                "theta_solution": theta_sol,
                "error": err_val if not np.isinf(err_val) else np.nan,
                "position_deseada": pd,
                "exception": exc
            })

    except Exception as e:
        ik_times[k] = np.nan
        errors[k] = np.nan
        failed_cases.append({
            "index": k,
            "thetas_original": thetas_k,
            "theta_solution": None,
            "error": np.nan,
            "position_deseada": pd,
            "exception": str(e)
        })

# -----------------------------
# ANÁLISIS ESTADÍSTICO
# -----------------------------
valid_errors = errors[~np.isnan(errors)]
valid_times = ik_times[~np.isnan(ik_times)]

print("====================================")
print("ANÁLISIS: CONFIGURACIONES ALEATORIAS - STR1")
print("====================================")
print(f"Muestras totales: {num_samples}")
print(f"Soluciones válidas: {len(valid_errors)}")
print(f"Fallidas o con error alto: {len(failed_cases)}")
print("------------------------------------")
print(f"Error promedio: {np.nanmean(errors):.2e} m")
print(f"Error máximo:    {np.nanmax(errors):.2e} m")
print(f"Desviación std:  {np.nanstd(errors):.2e} m")
print("------------------------------------")
if len(valid_times) > 0:
    print(f"Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
    print(f"Tiempo máximo:   {np.max(valid_times)*1000:.3f} ms")
    print(f"Tiempo mínimo:   {np.min(valid_times)*1000:.3f} ms")
print("====================================\n")

if failed_cases:
    print("Primeros casos fallidos:")
    for fail in failed_cases[:10]:
        print(f" - Índice {fail['index']}: Error = {fail['error']}, Excepción = {fail.get('exception')}")
else:
    print("✅ Todas las configuraciones fueron resueltas correctamente.")

# -----------------------------
# GRÁFICOS
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(np.arange(num_samples), errors, marker='.', markersize=3, alpha=0.6)
plt.xlabel("Índice de muestra")
plt.ylabel("Error cartesiano [m]")
plt.title("Error (FK tras IK) por muestra - STR1")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(np.arange(num_samples), ik_times * 1000, alpha=0.6)
plt.xlabel("Índice de muestra")
plt.ylabel("Tiempo de resolución IK [ms]")
plt.title("Tiempo de cómputo por muestra - STR1")
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# GUARDADO EN .MAT
# -----------------------------
filename = f"data_probe/scara/resultados_IK_scara_ECR_th3.mat"

data_to_save = {
    "errors": errors,
    "ik_times": ik_times,
    "failed_cases": failed_cases,
    "num_samples": num_samples,
    "error_threshold": error_threshold,
    "theta_ranges": np.array(theta_ranges, dtype=object)
}

savemat(filename, data_to_save)
print(f"\n✅ Resultados guardados en: {filename}")
