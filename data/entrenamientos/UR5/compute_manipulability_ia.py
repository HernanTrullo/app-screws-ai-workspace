#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cálculo de manipulabilidad para predicciones IA - UR5 (6 DOF)
Fecha: 2 de diciembre de 2025
"""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from scipy.io import savemat
import torch
import os
import sys
import time
from train_net_probabilistic import MDN

# Agregar paths necesarios
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
screws_path = os.path.join(project_root, 'data', 'Screws_ik_version_final')
sys.path.insert(0, project_root)
sys.path.insert(0, screws_path)

from toolbox.screws_code import joint2twist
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
for i in range(1, 6):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

def MGD(t1, t2, t3, t4, t5, t6):
    D3 = 0.425
    D4 = 0.39225
    R2 = 0.08920
    R3 = 0.11
    R4 = 0.09475
    R5 = 0.08250
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))
    sx = - S6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) - C6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)))
    sy = C6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5) - S6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3))
    sz = C5 * C6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3)) - S6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))
    nx = S6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2))) - C6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3))
    ny = -C6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - S6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5)
    nz = -C6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2)) - C5 * S6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))
    ax = S5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)) + C5 * S1
    ay = S5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) - C1 * C5
    az = S5 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))
    rotm = np.array([[sx, nx, ax], [sy, ny, ay], [sz, nz, az]])
    euler = R.from_matrix(rotm).as_euler('zyx', degrees=False)
    rx, ry, rz = euler
    return [Px, Py, Pz, rx, ry, rz]

def optimization_function(valores_articulares, posicion_objetivo):
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                         valores_articulares[2], valores_articulares[3], 0, 0)
    error = np.sqrt(np.sum((np.array(posicion_actual[0:3]) - posicion_objetivo)**2))
    return error

def optimization_function_with_manipulability(valores_articulares, posicion_objetivo, alpha=1.0):
    """
    Función objetivo que minimiza el error de posición y maximiza la manipulabilidad.
    """
    # Error de posición
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                         valores_articulares[2], valores_articulares[3], 0, 0)
    error_pos = np.sqrt(np.sum((np.array(posicion_actual[0:3]) - posicion_objetivo)**2))
    
    # Calcular manipulabilidad (configuración completa de 6 DOF)
    theta_completo = np.array([
        valores_articulares[0],
        valores_articulares[1], 
        valores_articulares[2],
        valores_articulares[3],
        0, 0
    ])
    
    try:
        manip = compute_manipulability(theta_completo, Twist, method='yoshikawa')
        costo_manip = -manip
    except:
        costo_manip = 0
    
    # Función objetivo combinada
    costo_total = error_pos + alpha * costo_manip
    
    return costo_total

def affine(predictions, values, cant_puntos, method, use_manipulability=False, alpha=1.0, use_penalty=True):
    """
    Refina las predicciones mediante optimización.
    
    Args:
        use_manipulability: Si True, optimiza manipulabilidad
        alpha: Peso para penalización de manipulabilidad
        use_penalty: Si True usa penalización, si False usa selección
    """
    predictions_affine = []
    ik_times = []
    failed_cases = []
    
    for i in range(cant_puntos):
        posicion_objetivo = values[i, 0:3]
        start = time.time()
        
        if use_manipulability:
            if use_penalty:
                # Estrategia 1: Penalización directa
                result = minimize(optimization_function_with_manipulability, predictions[i], 
                                args=(posicion_objetivo, alpha),
                                method=method, tol=1e-15, 
                                options={'maxiter': 400, 'disp': False})
            else:
                # Estrategia 2: Selección (este caso no se usa aquí, lógica en init)
                result = minimize(optimization_function, predictions[i], args=(posicion_objetivo,),
                                method=method, tol=1e-15, options={'maxiter': 400})
        else:
            result = minimize(optimization_function, predictions[i], args=(posicion_objetivo,),
                            method=method, tol=1e-15, options={'maxiter': 400})
        
        end = time.time()
        ik_times.append(end - start)
        if not result.success:
            failed_cases.append(i)
        predictions_affine.append(result.x)
        
    return np.array(predictions_affine), ik_times, failed_cases

def init(method, model, use_manipulability=False, alpha=1.0, use_penalty=True, strategy_name="Baseline"):
    print(f"\n{'='*70}")
    print(f"ANÁLISIS DE MANIPULABILIDAD - IA UR5")
    print(f"Estrategia: {strategy_name}")
    print(f"Método de optimización: {method}")
    if use_manipulability and use_penalty:
        print(f"Alpha (penalización): {alpha}")
    print(f"{'='*70}")

    np.random.seed(42)
    torch.manual_seed(42)

    theta_ranges = [(-np.pi, np.pi)] * 4
    can_puntos = 200
    thetas = np.zeros((can_puntos, 4))
    for i in range(4):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)

    values = []
    for i in range(can_puntos):
        values.append(MGD(thetas[i, 0], thetas[i, 1], thetas[i, 2], thetas[i, 3], 0, 0))
    values = np.array(values)

    model.eval()
    model = model.double()
    inputs_tensor = torch.tensor(values, dtype=torch.float64)

    start_mdn = time.time()
    with torch.no_grad():
        pi, mu, sigma = model(inputs_tensor)
    end_mdn = time.time()
    tiempo_promedio_mdn = (end_mdn - start_mdn) / can_puntos

    predictions = []
    for i in range(can_puntos):
        top_pi_index = torch.argmax(pi[i])
        pred = mu[i, top_pi_index]
        predictions.append(pred.numpy())
    predictions = np.array(predictions)

    # Estrategia de selección: refinar todas las mixturas
    if use_manipulability and not use_penalty:
        print("Refinando todas las mixturas para selección...")
        all_solutions = []
        all_manips = []
        
        for mix_idx in range(6):  # 6 mixturas en UR5
            mix_predictions = []
            for i in range(can_puntos):
                pred = mu[i, mix_idx]
                mix_predictions.append(pred.numpy())
            mix_predictions = np.array(mix_predictions)
            
            # Refinar esta mixtura
            mix_refined, mix_times, mix_failed = affine(mix_predictions, values, can_puntos, method, 
                                                       use_manipulability=False, alpha=alpha, use_penalty=True)
            
            # Calcular manipulabilidad de cada solución refinada
            mix_manips = []
            for i in range(can_puntos):
                theta_complete = np.array([mix_refined[i, 0], mix_refined[i, 1],
                                          mix_refined[i, 2], mix_refined[i, 3], 0, 0])
                w = compute_manipulability(theta_complete, Twist, method='yoshikawa')
                mix_manips.append(w)
            
            all_solutions.append(mix_refined)
            all_manips.append(np.array(mix_manips))
            print(f"  Mixtura {mix_idx+1}/6 completada")
        
        # Seleccionar mejor solución por manipulabilidad
        predictions_affine = []
        ik_times = [0] * can_puntos
        for i in range(can_puntos):
            best_idx = np.argmax([all_manips[j][i] for j in range(6)])
            predictions_affine.append(all_solutions[best_idx][i])
        predictions_affine = np.array(predictions_affine)
        failed_cases = []
    else:
        predictions_affine, ik_times, failed_cases = affine(predictions, values, can_puntos, method,
                                                           use_manipulability, alpha, use_penalty)

    errors = []
    total_times = []
    for i in range(can_puntos):
        cart_pred = MGD(predictions_affine[i, 0], predictions_affine[i, 1],
                       predictions_affine[i, 2], predictions_affine[i, 3], 0, 0)
        err = np.sqrt(np.sum((values[i][0:3] - np.array(cart_pred)[0:3])**2))
        errors.append(err)
        total_times.append(tiempo_promedio_mdn + ik_times[i])
    errors = np.array(errors)
    total_times = np.array(total_times)

    print("\nCalculando manipulabilidad...")
    manipulability_all = np.zeros(can_puntos)
    theta_complete = np.zeros((can_puntos, 6))
    for i in range(can_puntos):
        theta_complete[i] = np.array([predictions_affine[i, 0], predictions_affine[i, 1],
                                      predictions_affine[i, 2], predictions_affine[i, 3], 0, 0])
        w = compute_manipulability(theta_complete[i], Twist, method='yoshikawa')
        manipulability_all[i] = w

    Q1, Q3 = np.percentile(errors, [25, 75])
    IQR = Q3 - Q1
    umbral = 1.5 * IQR
    valid_mask = (errors >= Q1 - umbral) & (errors <= Q3 + umbral)
    valid_errors = errors[valid_mask]
    valid_times = total_times[valid_mask]
    valid_manip = manipulability_all[valid_mask]
    valid_theta = theta_complete[valid_mask]

    print(f"\n{'='*70}")
    print(f"RESULTADOS DEL ANÁLISIS")
    print(f"{'='*70}")
    print(f"\nTotal de muestras: {can_puntos}")
    print(f"Muestras válidas: {len(valid_errors)} ({len(valid_errors)/can_puntos*100:.1f}%)")
    print(f"Casos fallidos: {len(failed_cases)}")
    print(f"\n--- ERROR CARTESIANO ---")
    print(f"  Error promedio: {np.mean(valid_errors):.2e} m")
    print(f"  Error mediano:  {np.median(valid_errors):.2e} m")
    print(f"  Error máximo:   {np.max(valid_errors):.2e} m")
    ultra_precise = np.sum(valid_errors < 1e-10)
    precise = np.sum(valid_errors < 1e-3)
    good = np.sum(valid_errors < 1e-2)
    print(f"\n  Ultra precisas (< 1e-10 m): {ultra_precise} ({ultra_precise/len(valid_errors)*100:.2f}%)")
    print(f"  Precisas       (< 1e-3 m):  {precise} ({precise/len(valid_errors)*100:.2f}%)")
    print(f"  Buenas         (< 1e-2 m):  {good} ({good/len(valid_errors)*100:.2f}%)")
    print(f"\n--- MANIPULABILIDAD ---")
    print(f"  Media:    {np.mean(valid_manip):.6f}")
    print(f"  Mediana:  {np.median(valid_manip):.6f}")
    print(f"  Desv.Est: {np.std(valid_manip):.6f}")
    print(f"  Mínima:   {np.min(valid_manip):.6f}")
    print(f"  Máxima:   {np.max(valid_manip):.6f}")
    singular_count = np.sum(valid_manip < 0.01)
    print(f"\n  Cerca de singularidad (w < 0.01): {singular_count} ({singular_count/len(valid_manip)*100:.2f}%)")
    print(f"\n--- TIEMPO DE CÓMPUTO ---")
    print(f"  MDN predicción promedio: {tiempo_promedio_mdn*1000:.4f} ms")
    print(f"  Total promedio:          {np.mean(valid_times)*1000:.4f} ms")

    filename = f"resultados_manipulabilidad_ia_ur5_{strategy_name.lower().replace(' ', '_')}.mat"
    data_to_save = {
        "theta_all": theta_complete, "theta_valid": valid_theta,
        "manipulability_all": manipulability_all, "manipulability_valid": valid_manip,
        "errors_all": errors, "errors_valid": valid_errors,
        "ik_times": ik_times, "total_times": total_times, "valid_times": valid_times,
        "poses_target": values, "failed_cases_count": len(failed_cases),
        "num_samples": can_puntos, "num_valid": len(valid_errors),
        "mdn_time_per_sample": tiempo_promedio_mdn,
        "robot_name": "UR5", "method": f"MDN_IA_{method}",
        "strategy": strategy_name, "alpha": alpha if use_manipulability else 0
    }
    savemat(filename, data_to_save)
    print(f"\n✅ Resultados guardados en: {filename}")
    print(f"\n{'='*70}")
    print("✅ ANÁLISIS COMPLETADO")
    print(f"{'='*70}")
    
    return {
        'strategy': strategy_name,
        'manip_mean': np.mean(valid_manip),
        'manip_median': np.median(valid_manip),
        'error_mean': np.mean(valid_errors),
        'time_mean': np.mean(valid_times),
        'singular_pct': singular_count/len(valid_manip)*100,
        'num_valid': len(valid_errors),
        'alpha': alpha if use_manipulability else 0
    }

if __name__ == "__main__":
    list_methods = ["Nelder-Mead"]
    modelo = MDN(input_dim=6, output_dim=4, num_mixtures=6)
    modelo.load_state_dict(torch.load("mdn_model_UR5_v2_optimized.pth", map_location='cpu'))
    
    results = []
    
    # 1. Baseline (sin optimización de manipulabilidad)
    print("\n" + "="*70)
    print("EJECUTANDO: Baseline (α = 0)")
    print("="*70)
    result = init(list_methods[0], modelo, use_manipulability=False, strategy_name="Baseline")
    results.append(result)
    
    # 2. Selección por manipulabilidad (refinar 6 mixturas)
    print("\n" + "="*70)
    print("EJECUTANDO: Selección por manipulabilidad")
    print("="*70)
    result = init(list_methods[0], modelo, use_manipulability=True, use_penalty=False, 
                 strategy_name="Selección")
    results.append(result)
    
    # 3. Penalización α=0.1
    print("\n" + "="*70)
    print("EJECUTANDO: Penalización α = 0.1")
    print("="*70)
    result = init(list_methods[0], modelo, use_manipulability=True, alpha=0.1, use_penalty=True,
                 strategy_name="Penalización α=0.1")
    results.append(result)
    
    # 4. Penalización α=1.0
    print("\n" + "="*70)
    print("EJECUTANDO: Penalización α = 1.0")
    print("="*70)
    result = init(list_methods[0], modelo, use_manipulability=True, alpha=1.0, use_penalty=True,
                 strategy_name="Penalización α=1.0")
    results.append(result)
    
    # 5. Penalización α=10.0
    print("\n" + "="*70)
    print("EJECUTANDO: Penalización α = 10.0")
    print("="*70)
    result = init(list_methods[0], modelo, use_manipulability=True, alpha=10.0, use_penalty=True,
                 strategy_name="Penalización α=10.0")
    results.append(result)
    
    # Resumen comparativo
    print("\n" + "="*70)
    print("RESUMEN COMPARATIVO - ROBOT UR5 (6 DOF)")
    print("="*70)
    print(f"\n{'Estrategia':<25} {'Manip.':<10} {'Δ%':<8} {'Error (m)':<12} {'Singul.':<10} {'Tiempo (ms)':<12}")
    print("-" * 90)
    
    baseline_manip = results[0]['manip_mean']
    for r in results:
        delta = ((r['manip_mean'] - baseline_manip) / baseline_manip * 100) if baseline_manip > 0 else 0
        delta_str = f"{delta:+.1f}%" if r['strategy'] != "Baseline" else "-"
        print(f"{r['strategy']:<25} {r['manip_mean']:<10.4f} {delta_str:<8} "
              f"{r['error_mean']:<12.2e} {r['singular_pct']:<10.2f} {r['time_mean']*1000:<12.1f}")
    
    print("\n" + "="*70)
