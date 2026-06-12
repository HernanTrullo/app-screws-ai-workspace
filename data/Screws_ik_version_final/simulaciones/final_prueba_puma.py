#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluación estadística de la IK (Paden-Kahan + variantes) para el robot tipo IRB120.
Script único que genera muestras aleatorias, calcula FK para obtener la pose deseada,
resuelve la IK mediante la función `ik_robot_puma` (adaptada para devolver todas las soluciones),
verifica soluciones (FK tras IK), mide tiempo por muestra, grafica resultados y guarda .mat.
Autor: Hernan Trullo (adaptación)
Fecha: 2025
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import time
import datetime
from scipy.io import savemat

# ------------------------------------------------------------------
# Importar funciones externas (asumidas disponibles en toolbox)
# ------------------------------------------------------------------
from data.Screws_ik_version_final.toolbox.screws_code import forward_kinematics_poe, joint2twist, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_three, paden_kahan_two, paden_kahan_one

# ------------------------------------------------------------------
# CONFIGURACIÓN DEL ROBOT (IRB120-like) - tal como en tu segundo script
# ------------------------------------------------------------------
n = 6

po = np.array([0.0, 0.0, 0.0])
pk = np.array([0.0, 0.0, 0.290])
pr = np.array([0.0, 0.0, 0.630])
pf = np.array([0.302, 0.0, 0.630])

AxisX = np.array([1.0, 0.0, 0.0])
AxisY = np.array([0.0, 1.0, 0.0])
AxisZ = np.array([0.0, 0.0, 1.0])

# Puntos de articulación (columnas)
Point = np.column_stack((po, pk, pr, pf, pf, pf))
JointType = ['rot'] * n
Axis = np.column_stack((AxisZ, AxisY, AxisY, AxisX, AxisY, -AxisZ))

# Construcción de la matriz de twists (6 x n)
Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

# Hst0 usado para FK/IK coherente con la implementación de ik_robot_puma
Hst0_global = np.array([[0, 0, -1, 0.302], #Aqui se cambiate el valor de 0.462 a 0.302
                        [0, 1,  0, 0.0],
                        [1, 0,  0, 0.63],
                        [0, 0,  0, 1.0]])

# ------------------------------------------------------------------
# IK: función adaptada (devuelve todas las soluciones que calcula)
# ------------------------------------------------------------------
def ik_robot_puma_allsolutions(HstR):
    """
    Versión adaptada de ik_robot_puma que devuelve todas las soluciones intermedias (8 soluciones).
    Entrada:
        HstR : 4x4 homogénea objetivo del efector (matriz)
    Salida:
        Theta_STR1 : array (num_solutions x n) con las soluciones angulares encontradas (8 x 6)
    Observación:
        Asume que Twist, pf, pk, pp y Hst0_global están definidos en el ámbito global.
    """
    Hst0 = Hst0_global.copy()
    noap = HstR.copy()

    # Matriz de soluciones: hasta 8 soluciones (compatibles con tu implementación original)
    Theta_STR1 = np.zeros((8, n))

    # Paso 1: Theta3 por PK3 (devuelve 2 conjuntos * 2 soluciones => 4 + 4 = 8)
    noapHst0if = noap @ np.linalg.inv(Hst0) @ np.append(pf, 1)
    pkp = noapHst0if[:3]
    de = np.linalg.norm(pkp - pk)
    t3 = paden_kahan_three(Twist[:, 2:3], pf, pk, de)   # devuelve dos conjuntos de soluciones
    Theta_STR1[0:4, 2] = t3[0]
    Theta_STR1[4:8, 2] = t3[1]

    # Paso 2: Theta1 y Theta2 por PK2
    # Para cada bloque de 4 soluciones del paso anterior, se obtienen 2x soluciones combinadas
    for i in [0, 4]:
        # para i y siguientes 3 filas
        # uso de Theta_STR1[i,2] como ángulo de joint3 de referencia
        pfpt = expScrew(np.append(Twist[:, 2], Theta_STR1[i, 2])) @ np.append(pf, 1)
        pfp = pfpt[:3]
        t1t2 = paden_kahan_two(Twist[:, 0], Twist[:, 1], pfp, pkp)
        # t1t2 contiene dos alternativas (cada una es par [theta1, theta2])
        Theta_STR1[i, 0:2]     = t1t2[0]
        Theta_STR1[i + 1, 0:2] = t1t2[0]
        Theta_STR1[i + 2, 0:2] = t1t2[1]
        Theta_STR1[i + 3, 0:2] = t1t2[1]

    # Paso 3: Theta4 y Theta5 por PK2 (usando pp) 
    noapHst0ip = noap @ np.linalg.inv(Hst0) @ np.append(pf, 1) #(Se coloca pf como fijo)
    for i in range(0, 8, 2):
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 0], Theta_STR1[i, 0]))) @ noapHst0ip
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 1], Theta_STR1[i, 1]))) @ pk2pt
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 2], Theta_STR1[i, 2]))) @ pk2pt
        pk2p = pk2pt[:3]
        t4t5 = paden_kahan_two(Twist[:, 3], Twist[:, 4], pf, pk2p) #(Se coloca pf como fijo)
        Theta_STR1[i:i+2, 3:5] = t4t5

    # Paso 4: Theta6 por PK1
    noapHst0io = noap @ np.linalg.inv(Hst0) @ np.append(pk, 1)
    for i in range(8):
        pk2pt = noapHst0io.copy()
        for j in range(5):
            pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, j], Theta_STR1[i, j]))) @ pk2pt
        pk3p = pk2pt[:3]
        Theta_STR1[i, 5] = paden_kahan_one(Twist[:, 5:6], po, pk3p)

    return Theta_STR1  # (8 x 6)

# ------------------------------------------------------------------
# EXPERIMENTO: generar muestras aleatorias, resolver IK, medir errores y tiempos
# ------------------------------------------------------------------
def main():
    # Parámetros del experimento
    num_samples = 1000
    np.random.seed(42)

    # Rango articular (6 revolutas típicas: -pi..pi)
    theta_ranges = [(-np.pi, np.pi)] * n
    theta_ranges[2] = (0,0)  # θ3

    # Generar configuraciones articulares aleatorias (num_samples x n)
    thetas_random = np.column_stack([
        np.random.uniform(lo, hi, num_samples) for lo, hi in theta_ranges
    ])

    errors = np.zeros(num_samples)
    ik_times = np.zeros(num_samples)
    failed_cases = []

    # Para reproducibilidad en generación de H_deseada usamos Hst0_global
    Hst0 = Hst0_global

    for k in range(num_samples):
        thetas_k = thetas_random[k, :]

        # FK deseada (pose objetivo)
        try:
            # Construimos la entrada para forward_kinematics_poe como en tu código original:
            TwMagi = np.vstack((Twist, thetas_k))
            H_deseada = forward_kinematics_poe(TwMagi)@ Hst0
            pd = H_deseada[:3, 3]

            # Medición de tiempo de IK
            t_start = time.perf_counter()
            # resolver IK: obtener las 8 soluciones candidatas
            Theta_candidates = ik_robot_puma_allsolutions(H_deseada)  # (8 x 6)
            t_end = time.perf_counter()

            ik_times[k] = t_end - t_start

            # Verificación: evaluar cada candidato por FK y calcular error cartesiano pos.
            best_err = np.inf
            best_theta = None
            for i in range(Theta_candidates.shape[0]):
                try:
                    TwCand = np.vstack((Twist, Theta_candidates[i, :]))
                    Hsol = forward_kinematics_poe(TwCand) @ Hst0
                    err = np.linalg.norm(Hsol[:3, 3] - pd)
                    if err < best_err:
                        best_err = err
                        best_theta = Theta_candidates[i, :].copy()
                except Exception:
                    # No interrumpimos el loop por un fallo en una solución candidata
                    continue

            errors[k] = best_err

            if best_err > 1e-4 or np.isinf(best_err) or np.isnan(best_err):
                failed_cases.append({
                    "index": k,
                    "thetas_original": thetas_k,
                    "best_theta": best_theta,
                    "error": best_err,
                    "position_deseada": pd
                })

        except Exception as e:
            # Si algo falla en la generación de H_deseada o en IK, registramos el caso
            errors[k] = np.nan
            ik_times[k] = np.nan
            failed_cases.append({
                "index": k,
                "thetas_original": thetas_k,
                "error": np.nan,
                "position_deseada": None,
                "exception": str(e)
            })

    # ------------------------------------------------------------------
    # RESULTADOS Y REPORTES
    # ------------------------------------------------------------------
    valid_errors = errors[~np.isnan(errors)]
    valid_times = ik_times[~np.isnan(ik_times)]

    print("====================================")
    print(f"Número total de muestras: {num_samples}")
    print(f"Soluciones válidas: {len(valid_errors)}")
    print(f"Fallidas o con error alto: {len(failed_cases)}")
    print("------------------------------------")
    print(f"Error promedio: {np.nanmean(errors):.2e} m")
    print(f"Error máximo: {np.nanmax(errors):.2e} m")
    print("====================================")

    # Gráfico de errores por muestra
    plt.figure(figsize=(10, 5))
    plt.plot(errors, markersize=3, alpha=0.7)
    plt.xlabel("Índice de muestra")
    plt.ylabel("Error cartesiano [m]")
    plt.title("Error entre posición deseada y obtenida (FK tras IK) — IRB120 IK")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Mostrar primeros fallos (máx 10)
    if failed_cases:
        print("\nCasos con error alto o fallo (primeros 10):")
        for fail in failed_cases[:10]:
            err_val = fail.get('error', np.nan)
            # Si error es NaN, mostrar la excepción si existe
            if np.isnan(err_val):
                exc = fail.get('exception', '')
                print(f" - Índice {fail['index']}: Error = NaN, excepción: {exc}")
            else:
                print(f" - Índice {fail['index']}: Error = {err_val:.2e}")
    else:
        print("\n✅ Todas las configuraciones se resolvieron correctamente.")

    # Estadísticas de tiempo IK
    if len(valid_times) > 0:
        print("\n====================================")
        print("      ANÁLISIS DE TIEMPOS IK        ")
        print("====================================")
        print(f"Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
        print(f"Tiempo máximo:   {np.max(valid_times)*1000:.3f} ms")
        print(f"Tiempo mínimo:   {np.min(valid_times)*1000:.3f} ms")
        print("====================================")

        # Gráfico de tiempos por muestra
        plt.figure(figsize=(10, 5))
        plt.plot(valid_times * 1000, alpha=0.6)
        plt.xlabel("Índice de muestra")
        plt.ylabel("Tiempo de resolución IK [ms]")
        plt.title("Tiempo de cómputo por muestra (IK) — IRB120 IK")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    else:
        print("No hay tiempos válidos para mostrar estadísticas.")

    """# ------------------------------------------------------------------
    # GUARDADO DE RESULTADOS EN .MAT
    # ------------------------------------------------------------------
    out_dir = "data_probe/irb120"
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.join(out_dir, f"resultados_IK_IRB120_ECR_th3.mat")

    data_to_save = {
        "errors": errors,
        "ik_times": ik_times,
        "valid_errors": valid_errors,
        "valid_times": valid_times,
        "failed_cases_count": len(failed_cases),
        "num_samples": num_samples,
        "failed_cases_preview": failed_cases[:20]  # guardar pequeño resumen de fallos
    }

    savemat(filename, data_to_save)
    print(f"\n✅ Resultados guardados correctamente en: {filename}")"""


main()