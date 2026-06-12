#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluación estadística de IK con análisis de MANIPULABILIDAD para robot SCARA.

Robot: SCARA - 4 DOF (3 rot + 1 pri)
Soluciones IK: 2 soluciones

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
from data.Screws_ik_version_final.toolbox.paden_kahan import paden_kahan_one
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_one, pardos_gotor_four
from core.algorithms.manipulability import compute_manipulability

# =====================================================
# CONFIGURACIÓN DEL ROBOT SCARA
# =====================================================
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

# =====================================================
# FUNCIÓN DE CINEMÁTICA INVERSA SCARA (devuelve 2 soluciones)
# =====================================================
def ik_robot_scara(H_deseada):
    ThSTR = np.zeros((2, 4))
    
    # Paso 1: θ3 (prismática)
    pkp = H_deseada @ np.linalg.inv(Hst0) @ np.append(pf, 1)
    ThSTR[0, 2] = pardos_gotor_one(Twist[:, 2:3], pf, pkp[:3])
    ThSTR[1, 2] = ThSTR[0, 2]

    # Paso 2: θ1 y θ2
    pfp = expScrew(np.hstack((Twist[:, 2], ThSTR[0, 2]))) @ np.append(pf, 1)
    th12 = pardos_gotor_four(Twist[:, 0], Twist[:, 1], pfp[:3], pkp[:3])
    ThSTR[0:2, 0:2] = th12

    # Paso 3: θ4
    noapHst0io = H_deseada @ np.linalg.inv(Hst0) @ np.append(po, 1)
    for i in range(2):
        pk3p = np.linalg.inv(expScrew(np.hstack((Twist[:, 0], ThSTR[i, 0])))) @ noapHst0io
        pk3p = np.linalg.inv(expScrew(np.hstack((Twist[:, 1], ThSTR[i, 1])))) @ pk3p
        pk3p = np.linalg.inv(expScrew(np.hstack((Twist[:, 2], ThSTR[i, 2])))) @ pk3p
        ThSTR[i, 3] = paden_kahan_one(Twist[:, 3:4], po, pk3p[:3])

    return ThSTR


# =====================================================
# EXPERIMENTO CON MANIPULABILIDAD
# =====================================================
def main():
    print("="*70)
    print("ANÁLISIS DE MANIPULABILIDAD - ROBOT SCARA")
    print("Método: Teoría de Screws")
    print("="*70)
    
    num_samples = 1000
    num_solutions = 2  # SCARA tiene 2 soluciones
    np.random.seed(42)

    theta_ranges = [
        (-np.pi, np.pi),
        (-np.pi, np.pi),
        (0, 0),  # Prismática fija en 0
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
            TwMagi = np.vstack((Twist[:, :4], thetas_k[:4]))
            H_deseada = forward_kinematics_poe(TwMagi) @ Hst0
            pd = H_deseada[:3, 3]
            poses_target[k, :3] = pd
            
            t_start = time.perf_counter()
            Theta_candidates = ik_robot_scara(H_deseada)
            t_end = time.perf_counter()
            ik_times[k] = t_end - t_start
            
            valid_count = 0
            for i in range(num_solutions):
                try:
                    theta_solution = Theta_candidates[i, :]
                    theta_all[k, i, :] = theta_solution
                    
                    w = compute_manipulability(theta_solution, Twist[:, :4], method='yoshikawa')
                    manipulability_all[k, i] = w
                    
                    TwCand = np.vstack((Twist[:, :4], theta_solution))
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
                           "tornillos_data_probe", "scara")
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
        'robot_name': 'SCARA',
        'method': 'Screws',
        'manipulability_method': 'Yoshikawa',
        'Twist': Twist[:, :4],
        'Hst0': Hst0,
    }
    
    savemat(filename, data_to_save)
    print(f"\n✅ Resultados guardados en: {filename}")
    
    print("\n" + "="*70)
    print("✅ ANÁLISIS COMPLETADO")
    print("="*70)


if __name__ == "__main__":
    main()
