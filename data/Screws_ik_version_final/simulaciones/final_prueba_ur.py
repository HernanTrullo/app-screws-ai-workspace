# -*- coding: utf-8 -*-
"""
Evaluación de la cinemática inversa (IK) del robot UR mediante teoría de tornillos.
Autor: Hernan Trullo
Fecha: 2025
"""

import numpy as np
import time
import datetime
import matplotlib.pyplot as plt
from scipy.io import savemat

# Importaciones del toolbox
from data.Screws_ik_version_final.toolbox.screws_code import joint2twist, forward_kinematics_poe, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_one
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_five, pardos_gotor_three, pardos_gotor_eight

# =====================================================
# CONFIGURACIÓN DEL ROBOT UR
# =====================================================
n = 6
po = np.array([0, 0, 0])
pk = np.array([0, 0, 0.1625])
pr = np.array([0.425, 0, 0.1625])
pf = np.array([0.817, 0.1333, 0.1625])
pg = np.array([0.817, 0.1333, 0.0628])
pp = np.array([0.817, 0.2333, 0.0628])
AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])
Point = np.column_stack([po, pk, pr, pf, pg, pp])
JointType = ['rot'] * 6
Axis = np.column_stack([AxisZ, AxisY, AxisY, AxisY, -AxisZ, AxisY])

Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

Hst0 = np.array([[-1, 0, 0, 0.817],
                 [ 0, 0, 1, 0.2333],
                 [ 0, 1, 0, 0.0628],
                 [ 0, 0, 0, 1]])

# =====================================================
# FUNCIÓN DE CINEMÁTICA INVERSA UR (devuelve 8 soluciones)
# =====================================================
def ik_robot_ur(HstR):
    noap = HstR
    Theta_STR4 = np.zeros((8, n))

    # Paso 1: Theta1 usando PG5
    noapHst0ig = noap @ np.linalg.inv(Hst0) @ np.append(pg, 1)
    pk1 = noapHst0ig[:3]
    t1 = pardos_gotor_five(Twist[:, 0:1], pg, pk1)

    w1 = Twist[3:, 0]
    v1 = Twist[:3, 0]
    r1 = np.cross(w1, v1) / np.linalg.norm(w1)**2
    v = pk1 - r1
    vw1 = np.outer(w1, w1) @ v
    vp1 = v - vw1
    nvp = np.linalg.norm(vp1)

    u = pg - r1
    uw1 = np.outer(w1, w1) @ u
    up1 = u - uw1
    nup = np.linalg.norm(up1)

    t11 = t1[0] - np.arcsin(pg[1]/nvp) + np.arcsin(pg[1]/nup)
    t12 = t1[1] + np.arcsin(pg[1]/nvp) + np.arcsin(pg[1]/nup)
    Theta_STR4[0:4, 0] = np.real(t11)
    Theta_STR4[4:8, 0] = np.real(t12)

    # Paso 2: Theta5 usando PG3 y PK1
    noapHst0ip = noap @ np.linalg.inv(Hst0) @ np.append(pp, 1)
    for i in range(0, 6, 4):
        pk2ph = np.linalg.inv(expScrew(np.append(Twist[:, 0], Theta_STR4[i, 0]))) @ noapHst0ip
        pk2p = pk2ph[:3]
        w7 = np.array([1, 0, 0])
        x7 = np.hstack((w7.reshape(-1, 1), np.zeros((3,1))))
        t7 = pardos_gotor_three(x7, np.append(pk2p[:2], 0), np.append(pg[:2], 0), np.linalg.norm(pp - pg))
        pk2 = pk2p + w7 * t7[1]
        t51 = paden_kahan_one(Twist[:, 4:5], pp, pk2)
        Theta_STR4[i:i+2, 4] = np.real(t51)
        Theta_STR4[i+2:i+4, 4] = np.real(-t51)

    # Paso 3: Theta6
    ox, oy = noap[0, 1], noap[1, 1]
    nx, ny = noap[0, 0], noap[1, 0]
    for i in range(0, 8, 2):
        s1 = np.sin(Theta_STR4[i, 0])
        c1 = np.cos(Theta_STR4[i, 0])
        s5 = np.sin(Theta_STR4[i, 4])
        t61a = np.arctan2((ox*s1 - oy*c1)/s5, (ny*c1 - nx*s1)/s5)
        Theta_STR4[i:i+2, 5] = np.real(t61a)

    # Paso 4: Theta2–4 usando PG8
    for i in range(0, 8, 2):
        Hp = expScrew(np.append(Twist[:, 5], Theta_STR4[i, 5])) @ Hst0
        Hp = expScrew(np.append(Twist[:, 4], Theta_STR4[i, 4])) @ Hp
        Hk = np.linalg.inv(expScrew(np.append(Twist[:, 0], Theta_STR4[i, 0]))) @ noap
        t234 = pardos_gotor_eight(Twist[:, 1], Twist[:, 2], Twist[:, 3], Hp, Hk)
        Theta_STR4[i:i+2, 1:4] = t234

    return Theta_STR4


# =====================================================
# GENERACIÓN DE CONFIGURACIONES ALEATORIAS
# =====================================================
np.random.seed(42)
num_samples = 1000
theta_ranges = [
    (-np.pi, np.pi),
    (-np.pi/2, np.pi/2),
    (-np.pi, np.pi),
    (-np.pi, np.pi),
    (-np.pi, np.pi),
    (-np.pi, np.pi)
]

thetas_random = np.column_stack([
    np.random.uniform(lo, hi, num_samples)
    for lo, hi in theta_ranges
])

# =====================================================
# MÉTRICAS DE EVALUACIÓN
# =====================================================
errors = np.full(num_samples, np.nan)
ik_times = np.full(num_samples, np.nan)
failed_cases = []
error_threshold = 1e-4

for k in range(num_samples):
    thetas_k = thetas_random[k, :]
    TwMag_k = np.vstack((Twist[:, :6], thetas_k))
    H_deseada = forward_kinematics_poe(TwMag_k) @ Hst0
    pd = H_deseada[:3, 3]

    try:
        start = time.perf_counter()
        Theta_sol_all = ik_robot_ur(H_deseada)
        end = time.perf_counter()
        ik_times[k] = end - start

        best_err = np.inf
        for i in range(Theta_sol_all.shape[0]):
            TwMagi = np.vstack((Twist, Theta_sol_all[i, :]))
            Hsol = forward_kinematics_poe(TwMagi) @ Hst0
            err = np.linalg.norm(Hsol[:3, 3] - pd)
            if err < best_err:
                best_err = err

        errors[k] = best_err
        if best_err > error_threshold:
            failed_cases.append({
                "index": k,
                "thetas_original": thetas_k,
                "error": best_err,
                "position_deseada": pd
            })

    except Exception as e:
        errors[k] = np.nan
        ik_times[k] = np.nan
        failed_cases.append({
            "index": k,
            "thetas_original": thetas_k,
            "error": np.nan,
            "position_deseada": pd,
            "exception": str(e)
        })

# =====================================================
# RESULTADOS
# =====================================================
valid_errors = errors[~np.isnan(errors)]
valid_times = ik_times[~np.isnan(ik_times)]

print("====================================")
print("ANÁLISIS IK UR (8 soluciones, se toma la de menor error)")
print("====================================")
print(f"Número total de muestras: {num_samples}")
print(f"Soluciones válidas: {len(valid_errors)}")
print(f"Fallidas o con error alto: {len(failed_cases)}")
print("------------------------------------")
print(f"Error promedio: {np.nanmean(errors):.2e} m")
print(f"Error máximo:   {np.nanmax(errors):.2e} m")
print(f"Desv. estándar: {np.nanstd(errors):.2e} m")
print("------------------------------------")
print(f"Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
print(f"Tiempo máximo:   {np.max(valid_times)*1000:.3f} ms")
print(f"Tiempo mínimo:   {np.min(valid_times)*1000:.3f} ms")
print("====================================")

# =====================================================
# GRÁFICOS
# =====================================================
plt.figure(figsize=(10, 4))
plt.plot(errors, marker='.', markersize=3, alpha=0.7)
plt.xlabel("Índice de muestra")
plt.ylabel("Error cartesiano [m]")
plt.title("Error FK tras IK - UR (mejor solución de 8)")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(ik_times * 1000, alpha=0.7)
plt.xlabel("Índice de muestra")
plt.ylabel("Tiempo de resolución [ms]")
plt.title("Tiempo de cómputo por muestra - UR IK")
plt.grid(True)
plt.tight_layout()
plt.show()

# =====================================================
# GUARDADO EN ARCHIVO .MAT
# =====================================================
filename = f"data_probe/ur/resultados_IK.mat"

data_to_save = {
    "errors": errors,
    "ik_times": ik_times,
    "failed_cases": failed_cases,
    "num_samples": num_samples
}

savemat(filename, data_to_save)
print(f"\n✅ Resultados guardados en: {filename}")
