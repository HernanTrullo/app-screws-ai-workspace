#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluación estadística de IK con análisis de MANIPULABILIDAD para robot tipo PUMA/IRB120.

Este script:
1. Genera 1000 configuraciones aleatorias
2. Calcula FK para obtener pose objetivo
3. Resuelve IK obteniendo TODAS las soluciones (8 soluciones)
4. Calcula MANIPULABILIDAD para cada solución
5. Verifica errores cartesianos
6. Guarda resultados en .mat con estructura:
   - theta_all: (1000, 8, 6) todas las soluciones
   - manipulability_all: (1000, 8) manipulabilidad de cada solución
   - errors_all: (1000, 8) error cartesiano de cada solución
   - best_manipulability_idx: (1000,) índice de mejor manipulabilidad

Autor: Hernan Trullo
Fecha: 1 de diciembre de 2025
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.io import savemat

# Agregar path para imports relativos
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))

# Agregar toolbox local (relativo a Screws_ik_version_final)
sys.path.insert(0, parent_dir)
# Agregar raíz del proyecto para importar core
sys.path.insert(0, project_root)

# ------------------------------------------------------------------
# Importar funciones externas
# ------------------------------------------------------------------
from data.Screws_ik_version_final.toolbox.screws_code import forward_kinematics_poe, joint2twist, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_three, paden_kahan_two, paden_kahan_one
from core.algorithms.manipulability import compute_manipulability

# ------------------------------------------------------------------
# CONFIGURACIÓN DEL ROBOT PUMA/IRB120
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

# Hst0 usado para FK/IK
Hst0_global = np.array([[0, 0, -1, 0.302],
                        [0, 1,  0, 0.0],
                        [1, 0,  0, 0.63],
                        [0, 0,  0, 1.0]])

# ------------------------------------------------------------------
# IK: función que devuelve todas las soluciones (8)
# ------------------------------------------------------------------
def ik_robot_puma_allsolutions(HstR):
    """
    Versión adaptada de ik_robot_puma que devuelve todas las soluciones (8).
    
    Entrada:
        HstR : 4x4 homogénea objetivo del efector (matriz)
    Salida:
        Theta_STR1 : array (8 x 6) con las soluciones angulares encontradas
    """
    Hst0 = Hst0_global.copy()
    noap = HstR.copy()
    Theta_STR1 = np.zeros((8, n))

    # Paso 1: Theta3 por PK3
    noapHst0if = noap @ np.linalg.inv(Hst0) @ np.append(pf, 1)
    pkp = noapHst0if[:3]
    de = np.linalg.norm(pkp - pk)
    t3 = paden_kahan_three(Twist[:, 2:3], pf, pk, de)
    Theta_STR1[0:4, 2] = t3[0]
    Theta_STR1[4:8, 2] = t3[1]

    # Paso 2: Theta1 y Theta2 por PK2
    for i in [0, 4]:
        pfpt = expScrew(np.append(Twist[:, 2], Theta_STR1[i, 2])) @ np.append(pf, 1)
        pfp = pfpt[:3]
        t1t2 = paden_kahan_two(Twist[:, 0], Twist[:, 1], pfp, pkp)
        Theta_STR1[i, 0:2]     = t1t2[0]
        Theta_STR1[i + 1, 0:2] = t1t2[0]
        Theta_STR1[i + 2, 0:2] = t1t2[1]
        Theta_STR1[i + 3, 0:2] = t1t2[1]

    # Paso 3: Theta4 y Theta5 por PK2
    noapHst0ip = noap @ np.linalg.inv(Hst0) @ np.append(pf, 1)
    for i in range(0, 8, 2):
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 0], Theta_STR1[i, 0]))) @ noapHst0ip
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 1], Theta_STR1[i, 1]))) @ pk2pt
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 2], Theta_STR1[i, 2]))) @ pk2pt
        pk2p = pk2pt[:3]
        t4t5 = paden_kahan_two(Twist[:, 3], Twist[:, 4], pf, pk2p)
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
# EXPERIMENTO CON MANIPULABILIDAD
# ------------------------------------------------------------------
def main():
    print("="*70)
    print("ANÁLISIS DE MANIPULABILIDAD - ROBOT PUMA/IRB120")
    print("Método: Teoría de Screws (Paden-Kahan)")
    print("="*70)
    
    # Parámetros del experimento
    num_samples = 1000
    num_solutions = 8  # PUMA tiene 8 soluciones posibles
    np.random.seed(42)

    # Rango articular
    theta_ranges = [(-np.pi, np.pi)] * n
    theta_ranges[2] = (0, 0)  # θ3 fijo

    # Generar configuraciones aleatorias
    thetas_random = np.column_stack([
        np.random.uniform(lo, hi, num_samples) for lo, hi in theta_ranges
    ])

    # Matrices para almacenar resultados
    theta_all = np.zeros((num_samples, num_solutions, n))  # (1000, 8, 6)
    manipulability_all = np.zeros((num_samples, num_solutions))  # (1000, 8)
    errors_all = np.zeros((num_samples, num_solutions))  # (1000, 8)
    poses_target = np.zeros((num_samples, 6))  # (x, y, z, rx, ry, rz)
    ik_times = np.zeros(num_samples)
    num_valid_solutions = np.zeros(num_samples, dtype=int)
    
    Hst0 = Hst0_global

    print(f"\nProcesando {num_samples} configuraciones...")
    print(f"Cada configuración genera hasta {num_solutions} soluciones IK")
    
    for k in range(num_samples):
        if (k + 1) % 100 == 0:
            print(f"  Progreso: {k+1}/{num_samples} ({(k+1)/num_samples*100:.1f}%)")
        
        thetas_k = thetas_random[k, :]

        try:
            # FK para obtener pose deseada
            TwMagi = np.vstack((Twist, thetas_k))
            H_deseada = forward_kinematics_poe(TwMagi) @ Hst0
            pd = H_deseada[:3, 3]
            
            # Guardar pose objetivo (simplificado, solo posición por ahora)
            poses_target[k, :3] = pd
            
            # Resolver IK
            t_start = time.perf_counter()
            Theta_candidates = ik_robot_puma_allsolutions(H_deseada)  # (8 x 6)
            t_end = time.perf_counter()
            ik_times[k] = t_end - t_start
            
            # Procesar cada solución candidata
            valid_count = 0
            for i in range(num_solutions):
                try:
                    theta_solution = Theta_candidates[i, :]
                    
                    # Guardar ángulos articulares
                    theta_all[k, i, :] = theta_solution
                    
                    # Calcular manipulabilidad
                    w = compute_manipulability(theta_solution, Twist, method='yoshikawa')
                    manipulability_all[k, i] = w
                    
                    # Verificar error cartesiano
                    TwCand = np.vstack((Twist, theta_solution))
                    Hsol = forward_kinematics_poe(TwCand) @ Hst0
                    error = np.linalg.norm(Hsol[:3, 3] - pd)
                    errors_all[k, i] = error
                    
                    if error < 1e-10:
                        valid_count += 1
                    
                except Exception as e:
                    # Si falla el cálculo de esta solución, marcar como inválida
                    manipulability_all[k, i] = np.nan
                    errors_all[k, i] = np.nan
            
            num_valid_solutions[k] = valid_count
            
        except Exception as e:
            # Si falla completamente la IK para esta configuración
            print(f"\n  ⚠️  Error en configuración {k}: {str(e)}")
            theta_all[k, :, :] = np.nan
            manipulability_all[k, :] = np.nan
            errors_all[k, :] = np.nan
            ik_times[k] = np.nan

    # ------------------------------------------------------------------
    # ANÁLISIS Y ESTADÍSTICAS
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("RESULTADOS DEL ANÁLISIS")
    print("="*70)
    
    # Filtrar soluciones válidas (error < 1e-3)
    valid_mask = errors_all < 1e-10
    valid_manipulabilities = manipulability_all[valid_mask]
    
    print(f"\nTotal de configuraciones procesadas: {num_samples}")
    print(f"Total de soluciones IK generadas: {num_samples * num_solutions}")
    print(f"Soluciones ultra precisas (error < 1e-10 m): {np.sum(valid_mask)}")
    print(f"Configuraciones sin soluciones válidas: {np.sum(num_valid_solutions == 0)}")
    
    # Estadísticas de manipulabilidad
    if len(valid_manipulabilities) > 0:
        print(f"\n--- MANIPULABILIDAD (solo soluciones ultra precisas) ---")
        print(f"  Media:    {np.nanmean(valid_manipulabilities):.6f}")
        print(f"  Mediana:  {np.nanmedian(valid_manipulabilities):.6f}")
        print(f"  Desv.Est: {np.nanstd(valid_manipulabilities):.6f}")
        print(f"  Mínima:   {np.nanmin(valid_manipulabilities):.6f}")
        print(f"  Máxima:   {np.nanmax(valid_manipulabilities):.6f}")
        
        # Detectar configuraciones cercanas a singularidad
        singular_count = np.sum(valid_manipulabilities < 0.01)
        print(f"\n  Configuraciones cerca de singularidad (w < 0.01): {singular_count}")
        print(f"  Porcentaje: {singular_count/len(valid_manipulabilities)*100:.2f}%")
    
    # Estadísticas de error
    valid_errors = errors_all[valid_mask]
    if len(valid_errors) > 0:
        print(f"\n--- ERROR CARTESIANO (solo soluciones ultra precisas) ---")
        print(f"  Error promedio: {np.mean(valid_errors):.2e} m")
        print(f"  Error máximo:   {np.max(valid_errors):.2e} m")
    
    # Estadísticas de tiempo
    valid_times = ik_times[~np.isnan(ik_times)]
    if len(valid_times) > 0:
        print(f"\n--- TIEMPO DE CÓMPUTO ---")
        print(f"  Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
        print(f"  Tiempo máximo:   {np.max(valid_times)*1000:.3f} ms")
        print(f"  Tiempo mínimo:   {np.min(valid_times)*1000:.3f} ms")
    
    # Encontrar índice de mejor manipulabilidad por configuración
    best_manipulability_idx = np.nanargmax(manipulability_all, axis=1)
    
    # ------------------------------------------------------------------
    # GUARDAR RESULTADOS EN .MAT
    # ------------------------------------------------------------------
    out_dir = os.path.join(project_root, "data", "Screws_ik_version_final", 
                           "tornillos_data_probe", "puma")
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.join(out_dir, "resultados_manipulabilidad.mat")
    
    data_to_save = {
        # Datos principales
        'theta_all': theta_all,                          # (1000, 8, 6)
        'manipulability_all': manipulability_all,        # (1000, 8)
        'errors_all': errors_all,                        # (1000, 8)
        'poses_target': poses_target,                    # (1000, 6)
        
        # Índices y contadores
        'best_manipulability_idx': best_manipulability_idx,  # (1000,)
        'num_valid_solutions': num_valid_solutions,      # (1000,)
        
        # Tiempos
        'ik_times': ik_times,                            # (1000,)
        
        # Metadatos
        'num_samples': num_samples,
        'num_solutions_per_pose': num_solutions,
        'robot_name': 'PUMA_IRB120',
        'method': 'Screws_PadenKahan',
        'manipulability_method': 'Yoshikawa',
        
        # Configuración del robot
        'Twist': Twist,
        'Hst0': Hst0_global,
    }
    
    savemat(filename, data_to_save)
    print(f"\n✅ Resultados guardados en: {filename}")
    
    # ------------------------------------------------------------------
    # GRÁFICOS
    # ------------------------------------------------------------------
    print("\nGenerando gráficos...")
    
    # 1. Histograma de manipulabilidad
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(valid_manipulabilities, bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel("Manipulabilidad")
    plt.ylabel("Frecuencia")
    plt.title("Distribución de Manipulabilidad\n(Solo soluciones válidas)")
    plt.grid(True, alpha=0.3)
    
    # 2. Relación manipulabilidad vs error
    plt.subplot(1, 2, 2)
    plt.scatter(valid_manipulabilities, valid_errors, alpha=0.3, s=10)
    plt.xlabel("Manipulabilidad")
    plt.ylabel("Error cartesiano [m]")
    plt.title("Manipulabilidad vs Error")
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "manipulabilidad_analisis.png"), dpi=150)
    plt.show()
    
    print("\n" + "="*70)
    print("✅ ANÁLISIS COMPLETADO")
    print("="*70)


if __name__ == "__main__":
    main()
