#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluación estadística de IK con análisis de MANIPULABILIDAD para robot R700.

Robot: R700 - 5 DOF
Soluciones IK: 8 soluciones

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
sys.path.insert(0, parent_dir)
sys.path.insert(0, project_root)

# Importar funciones externas
from data.Screws_ik_version_final.toolbox.screws_code import joint2twist, forward_kinematics_poe, expScrew
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_one, paden_kahan_two
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_seven
from core.algorithms.manipulability import compute_manipulability

# =====================================================
# CONFIGURACIÓN DEL ROBOT R700
# =====================================================
n = 5
D3 = 0.45
D4 = 0.45

po = np.array([0, 0, 0])
pf = np.array([0, 0, D3])
pp = np.array([0, 0, D3+D4])

AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])
Point = np.column_stack([po, po, pf, pp, pp])

JointType = ['rot'] * 5
Axis = np.column_stack([AxisZ, AxisY, AxisY, AxisY, AxisZ])

Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

Hst0 = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 1, D3+D4],
                 [0, 0, 0, 1]])

# =====================================================
# FUNCIÓN DE CINEMÁTICA INVERSA R700 (devuelve 8 soluciones)
# =====================================================
def ik_robot_r700(H_deseada):
    ThSTR = np.zeros((8, 5))

    # Paso 1: Calcular θ1, θ2, θ3 usando PG7
    pkp = H_deseada @ np.linalg.inv(Hst0) @ np.append(pp, 1)
    Theta123 = pardos_gotor_seven(Twist[:, 0], Twist[:, 1], Twist[:, 2], pp, pkp[0:3])
    
    if Theta123 is not None:
        ThSTR[:4, :3] = Theta123
    
    # Paso 2: Calcular θ4 y θ5 usando PK2
    noapHst0ip = H_deseada @ np.linalg.inv(Hst0) @ np.append(pp, 1)
    for i in range(0, 8, 2):
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 0], ThSTR[i, 0]))) @ noapHst0ip
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 1], ThSTR[i, 1]))) @ pk2pt
        pk2pt = np.linalg.inv(expScrew(np.append(Twist[:, 2], ThSTR[i, 2]))) @ pk2pt
        pk2p = pk2pt[:3]
        t4t5 = paden_kahan_two(Twist[:, 3], Twist[:, 4], pp, pk2p)
        ThSTR[i:i+2, 3:5] = t4t5

    return ThSTR


# =====================================================
# EXPERIMENTO CON MANIPULABILIDAD
# =====================================================
def main():
    print("="*70)
    print("ANÁLISIS DE MANIPULABILIDAD - ROBOT R700")
    print("Método: Teoría de Screws")
    print("="*70)
    
    num_samples = 1000
    num_solutions = 8
    np.random.seed(42)

    theta_ranges = [
        (-np.pi, np.pi),
        (-np.pi, np.pi),
        (-np.pi, np.pi),
        (-np.pi, np.pi),
        (-np.pi, np.pi)
    ]

    thetas_random = np.column_stack([
        np.random.uniform(lo, hi, num_samples) for lo, hi in theta_ranges
    ])

    theta_all = np.zeros((num_samples, num_solutions, n))
    manipulability_all = np.zeros((num_samples, num_solutions))
    errors_all = np.zeros((num_samples, num_solutions))
    poses_target = np.zeros((num_samples, 6))
    ik_times = np.zeros(num_samples)
    num_valid_solutions = np.zeros(num_samples, dtype=int)
    
    print(f"\nProcesando {num_samples} configuraciones...")
    
    for k in range(num_samples):
        if (k + 1) % 100 == 0:
            print(f"  Progreso: {k+1}/{num_samples} ({(k+1)/num_samples*100:.1f}%)")
        
        thetas_k = thetas_random[k, :]

        try:
            TwMagi = np.vstack((Twist, thetas_k))
            H_deseada = forward_kinematics_poe(TwMagi) @ Hst0
            pd = H_deseada[:3, 3]
            poses_target[k, :3] = pd
            
            t_start = time.perf_counter()
            Theta_candidates = ik_robot_r700(H_deseada)
            t_end = time.perf_counter()
            ik_times[k] = t_end - t_start
            
            valid_count = 0
            for i in range(num_solutions):
                try:
                    theta_solution = Theta_candidates[i, :]
                    theta_all[k, i, :] = theta_solution
                    
                    w = compute_manipulability(theta_solution, Twist, method='yoshikawa')
                    manipulability_all[k, i] = w
                    
                    TwCand = np.vstack((Twist, theta_solution))
                    Hsol = forward_kinematics_poe(TwCand) @ Hst0
                    error = np.linalg.norm(Hsol[:3, 3] - pd)
                    errors_all[k, i] = error
                    
                    if error < 1e-10:
                        valid_count += 1
                    
                except Exception:
                    manipulability_all[k, i] = np.nan
                    errors_all[k, i] = np.nan
            
            num_valid_solutions[k] = valid_count
            
        except Exception as e:
            print(f"\n  ⚠️  Error en configuración {k}: {str(e)}")
            theta_all[k, :, :] = np.nan
            manipulability_all[k, :] = np.nan
            errors_all[k, :] = np.nan
            ik_times[k] = np.nan

    # ANÁLISIS Y ESTADÍSTICAS
    print("\n" + "="*70)
    print("RESULTADOS DEL ANÁLISIS")
    print("="*70)
    
    valid_mask = errors_all < 1e-10
    valid_manipulabilities = manipulability_all[valid_mask]
    
    print(f"\nTotal de configuraciones procesadas: {num_samples}")
    print(f"Total de soluciones IK generadas: {num_samples * num_solutions}")
    print(f"Soluciones ultra precisas (error < 1e-10 m): {np.sum(valid_mask)}")
    
    if len(valid_manipulabilities) > 0:
        print(f"\n--- MANIPULABILIDAD (solo soluciones ultra precisas) ---")
        print(f"  Media:    {np.nanmean(valid_manipulabilities):.6f}")
        print(f"  Mediana:  {np.nanmedian(valid_manipulabilities):.6f}")
        print(f"  Desv.Est: {np.nanstd(valid_manipulabilities):.6f}")
        print(f"  Mínima:   {np.nanmin(valid_manipulabilities):.6f}")
        print(f"  Máxima:   {np.nanmax(valid_manipulabilities):.6f}")
        
        singular_count = np.sum(valid_manipulabilities < 0.01)
        print(f"\n  Configuraciones cerca de singularidad (w < 0.01): {singular_count}")
        print(f"  Porcentaje: {singular_count/len(valid_manipulabilities)*100:.2f}%")
    
    valid_errors = errors_all[valid_mask]
    if len(valid_errors) > 0:
        print(f"\n--- ERROR CARTESIANO ---")
        print(f"  Error promedio: {np.mean(valid_errors):.2e} m")
        print(f"  Error máximo:   {np.max(valid_errors):.2e} m")
    
    valid_times = ik_times[~np.isnan(ik_times)]
    if len(valid_times) > 0:
        print(f"\n--- TIEMPO DE CÓMPUTO ---")
        print(f"  Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
    
    best_manipulability_idx = np.nanargmax(manipulability_all, axis=1)
    
    # GUARDAR RESULTADOS
    out_dir = os.path.join(project_root, "data", "Screws_ik_version_final", 
                           "tornillos_data_probe", "r700")
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.join(out_dir, "resultados_manipulabilidad.mat")
    
    data_to_save = {
        'theta_all': theta_all,
        'manipulability_all': manipulability_all,
        'errors_all': errors_all,
        'poses_target': poses_target,
        'best_manipulability_idx': best_manipulability_idx,
        'num_valid_solutions': num_valid_solutions,
        'ik_times': ik_times,
        'num_samples': num_samples,
        'num_solutions_per_pose': num_solutions,
        'robot_name': 'R700',
        'method': 'Screws',
        'manipulability_method': 'Yoshikawa',
        'Twist': Twist,
        'Hst0': Hst0,
    }
    
    savemat(filename, data_to_save)
    print(f"\n✅ Resultados guardados en: {filename}")
    
    print("\n" + "="*70)
    print("✅ ANÁLISIS COMPLETADO")
    print("="*70)


if __name__ == "__main__":
    main()
