#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluación estadística de IK con análisis de MANIPULABILIDAD para robot UR5.

Este script:
1. Genera 1000 configuraciones aleatorias
2. Calcula FK para obtener pose objetivo
3. Resuelve IK obteniendo TODAS las soluciones (8 soluciones)
4. Calcula MANIPULABILIDAD para cada solución
5. Verifica errores cartesianos
6. Guarda resultados en .mat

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
from data.Screws_ik_version_final.toolbox.pardos_gotor import pardos_gotor_five, pardos_gotor_three, pardos_gotor_eight
from core.algorithms.manipulability import compute_manipulability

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
# EXPERIMENTO CON MANIPULABILIDAD
# =====================================================
def main():
    print("="*70)
    print("ANÁLISIS DE MANIPULABILIDAD - ROBOT UR5")
    print("Método: Teoría de Screws")
    print("="*70)
    
    num_samples = 1000
    num_solutions = 8
    np.random.seed(42)

    theta_ranges = [
        (-np.pi, np.pi),
        (-np.pi/2, np.pi/2),
        (-np.pi, np.pi),
        (0, 0),
        (0, 0),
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
            Theta_candidates = ik_robot_ur(H_deseada)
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
    
    # Usar umbral ultra preciso de 1e-10 m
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
                           "tornillos_data_probe", "ur")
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
        'robot_name': 'UR5',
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
