#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cálculo de manipulabilidad para predicciones IA - PUMA

Basado en el flujo de final_mdn_model_puma.py:
1. Genera configuraciones articulares aleatorias
2. Calcula poses con MGD
3. Predice con MDN + refinamiento
4. Calcula manipulabilidad con el módulo core

Autor: Hernan Trullo
Fecha: 2 de diciembre de 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.io import savemat
import torch
import os
import sys
import time
from datetime import datetime
from mdn_precise_train import MDN

# Agregar paths necesarios para manipulabilidad
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
screws_path = os.path.join(project_root, 'data', 'Screws_ik_version_final')
sys.path.insert(0, project_root)
sys.path.insert(0, screws_path)

# Importar módulos para manipulabilidad
from toolbox.screws_code import joint2twist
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


Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, 6):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

# =====================================================
# 1. Cinemática directa (solo 3 articulaciones)
# =====================================================
def MGD(t1, t2, t3, t4=0, t5=0, t6=0):
    """
    Modelo simplificado del PUMA (solo las 3 primeras articulaciones)
    Retorna la posición cartesiana [px, py, pz].
    """
    d3 = 0.45
    r4 = 0.4

    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3

    return [px, py, pz]


# =====================================================
# 2. Función de optimización
# =====================================================
def optimization_function(valores_articulares, posicion_objetivo):
    """
    Minimiza el error entre la posición obtenida y la deseada.
    """
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1], valores_articulares[2])
    error = np.sqrt(np.sum((np.array(posicion_actual) - posicion_objetivo)**2))
    return error


def optimization_function_with_manipulability(valores_articulares, posicion_objetivo, alpha=1000.0):
    """
    Función objetivo que minimiza el error de posición y maximiza la manipulabilidad.
    
    Args:
        valores_articulares: vector de configuración articular [t1, t2, t3]
        posicion_objetivo: posición cartesiana deseada [px, py, pz]
        alpha: peso del término de manipulabilidad (default: 1000.0)
    
    Returns:
        costo combinado: error_posicion - alpha * manipulabilidad
    """
    # Error de posición
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1], valores_articulares[2])
    error_pos = np.sqrt(np.sum((np.array(posicion_actual) - posicion_objetivo)**2))
    
    # Calcular manipulabilidad (con configuración completa)
    theta_completo = np.array([
        valores_articulares[0],
        valores_articulares[1], 
        valores_articulares[2],
        0, 0, 0
    ])
    
    try:
        manip = compute_manipulability(theta_completo, Twist, method='yoshikawa')
        # Penalizar manipulabilidades bajas (maximizamos restando el negativo)
        costo_manip = -manip
    except:
        # Si hay error en el cálculo, penalizar fuertemente
        costo_manip = 0
    
    # Función objetivo combinada
    costo_total = error_pos + alpha * costo_manip
    
    return costo_total


# =====================================================
# 3. Función affine (ajuste fino)
# =====================================================
def affine(predictions, values, cant_puntos, method, use_manipulability=False, alpha=1000.0):
    """
    Refina las predicciones mediante optimización.
    
    Args:
        predictions: predicciones iniciales de la red neuronal
        values: posiciones cartesianas objetivo
        cant_puntos: número de puntos a procesar
        method: método de optimización (e.g., 'Nelder-Mead')
        use_manipulability: si True, optimiza también la manipulabilidad
        alpha: peso para el término de manipulabilidad
    """
    predictions_affine = []
    ik_times = []
    failed_cases = []

    # Seleccionar función objetivo
    if use_manipulability:
        obj_func = optimization_function_with_manipulability
        print(f"  🔧 Optimizando con manipulabilidad (alpha={alpha})")
    else:
        obj_func = optimization_function
        print(f"  🔧 Optimizando solo con error de posición")

    print(f"\n  Progreso de optimización:")
    log_interval = max(1, cant_puntos // 20)  # Mostrar 20 actualizaciones
    
    for i in range(cant_puntos):
        if i % log_interval == 0 or i == cant_puntos - 1:
            print(f"    [{i+1}/{cant_puntos}] procesando... ({(i+1)/cant_puntos*100:.1f}%)")
        
        posicion_objetivo = values[i, 0:3]
        start = time.time()

        if use_manipulability:
            result = minimize(
                obj_func,
                predictions[i],
                args=(posicion_objetivo, alpha),
                tol=1e-15,
                method=method,
                options={'maxiter': 400}
            )
        else:
            result = minimize(
                obj_func,
                predictions[i],
                args=(posicion_objetivo,),
                tol=1e-15,
                method=method,
                options={'maxiter': 400}
            )

        end = time.time()
        ik_times.append(end - start)

        if not result.success:
            failed_cases.append(i)

        predictions_affine.append(result.x)

    return np.array(predictions_affine), np.array(ik_times), failed_cases


# =====================================================
# 4. Función principal init()
# =====================================================
def init(method, model, use_manipulability=False, alpha=1000.0):
    """
    Función principal de análisis.
    
    Args:
        method: método de optimización
        model: modelo MDN entrenado
        use_manipulability: si True, selecciona soluciones por manipulabilidad
        alpha: (no usado en este enfoque, mantenido por compatibilidad)
    """
    opt_type = "CON SELECCIÓN POR MANIPULABILIDAD" if use_manipulability else "SIN OPTIMIZACIÓN DE MANIPULABILIDAD"
    print(f"\n{'='*70}")
    print(f"ANÁLISIS DE MANIPULABILIDAD - IA PUMA")
    print(f"Tipo de optimización: {opt_type}")
    print(f"Método de refinamiento: {method}")
    print(f"{'='*70}")

    # ========================
    # Generar configuraciones articulares aleatorias
    # ========================
    theta_ranges = [
        (-np.pi, np.pi),    # t1
        (-np.pi, np.pi),    # t2
        (0, 0)              # t3 (fijo en 0)
    ]

    can_puntos = 200
    thetas = np.zeros((can_puntos, 3))
    for i in range(3):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)

    # ========================
    # Calcular posiciones cartesianas mediante MGD
    # ========================
    print(f"\n🔄 Generando {can_puntos} poses mediante MGD...")
    values = []
    for i in range(can_puntos):
        values.append(MGD(thetas[i, 0], thetas[i, 1], thetas[i, 2]))
    values = np.array(values)  # (can_puntos, 3)
    print(f"    ✅ Poses generadas")

    # ========================
    # Predicción con el modelo MDN
    # ========================
    print(f"\n🧠 Ejecutando predicción MDN...")
    entradas_tensor = torch.tensor(values, dtype=torch.float64)
    model.eval()
    model = model.double()

    start_mdn = time.time()
    with torch.no_grad():
        pi, mu, sigma = model(entradas_tensor)
    end_mdn = time.time()

    tiempo_total_mdn = end_mdn - start_mdn
    tiempo_promedio_mdn = tiempo_total_mdn / can_puntos

    predictions = []
    for i in range(can_puntos):
        top_pi_index = torch.argmax(pi[i])
        pred = mu[i, top_pi_index]
        predictions.append(pred.numpy())
    predictions = np.array(predictions)
    print(f"    ✅ MDN completado en {tiempo_total_mdn:.3f}s ({tiempo_promedio_mdn*1000:.2f} ms/muestra)")

    # ========================
    # REFINAR TODAS LAS SOLUCIONES DEL MDN
    # ========================
    if use_manipulability:
        print(f"\n🔧 Refinando TODAS las soluciones del MDN...")
        num_mixtures = mu.shape[1]
        
        # Preparar todas las soluciones candidatas
        all_candidates = []
        for mix_idx in range(num_mixtures):
            candidates_mix = []
            for i in range(can_puntos):
                candidates_mix.append(mu[i, mix_idx].numpy())
            all_candidates.append(np.array(candidates_mix))
        
        # Refinar cada conjunto de soluciones
        refined_candidates = []
        refinement_times = []
        
        for mix_idx in range(num_mixtures):
            print(f"\n  Refinando solución #{mix_idx + 1}/{num_mixtures}...")
            refined, times, failed = affine(
                all_candidates[mix_idx], values, can_puntos, method,
                use_manipulability=False, alpha=alpha
            )
            refined_candidates.append(refined)
            refinement_times.append(times)
        
        # ========================
        # SELECCIÓN POR MANIPULABILIDAD después del refinamiento
        # ========================
        print(f"\n🎯 Seleccionando mejor solución refinada por manipulabilidad...")
        predictions_by_manip = []
        
        # Estadísticas de diversidad
        diversity_stats = {
            'angles_std': [],
            'manip_range': [],
            'selection_distribution': [0] * num_mixtures
        }
        
        log_interval = max(1, can_puntos // 20)
        for i in range(can_puntos):
            if i % log_interval == 0 or i == can_puntos - 1:
                print(f"    [{i+1}/{can_puntos}] comparando {num_mixtures} soluciones refinadas... ({(i+1)/can_puntos*100:.1f}%)")
            
            # Evaluar manipulabilidad de todas las soluciones REFINADAS
            candidates_data = []
            for mix_idx in range(num_mixtures):
                candidate = refined_candidates[mix_idx][i]
                
                # Configuración completa
                theta_candidate = np.array([
                    candidate[0], candidate[1], candidate[2],
                    0, 0, 0
                ])
                
                # Calcular manipulabilidad
                try:
                    manip = compute_manipulability(theta_candidate, Twist, method='yoshikawa')
                    candidates_data.append({
                        'solution': candidate,
                        'manip': manip,
                        'mix_idx': mix_idx
                    })
                except:
                    pass
            
            # Analizar diversidad
            if len(candidates_data) >= 2:
                angles_all = np.array([c['solution'] for c in candidates_data])
                manips = [c['manip'] for c in candidates_data]
                
                diversity_stats['angles_std'].append(np.std(angles_all, axis=0).mean())
                diversity_stats['manip_range'].append(max(manips) - min(manips))
            
            # Seleccionar la de mayor manipulabilidad
            if candidates_data:
                best = max(candidates_data, key=lambda x: x['manip'])
                predictions_by_manip.append(best['solution'])
                diversity_stats['selection_distribution'][best['mix_idx']] += 1
            else:
                # Fallback
                predictions_by_manip.append(refined_candidates[0][i])
                diversity_stats['selection_distribution'][0] += 1
        
        predictions_by_manip = np.array(predictions_by_manip)
        avg_times = np.mean(refinement_times, axis=0)
        
        print(f"    ✅ Selección por manipulabilidad completada")
        
        # Mostrar estadísticas de diversidad
        print(f"\n📈 ANÁLISIS DE DIVERSIDAD DE SOLUCIONES REFINADAS:")
        print(f"  Desviación estándar promedio de ángulos: {np.mean(diversity_stats['angles_std']):.6f} rad")
        print(f"  Rango promedio de manipulabilidad: {np.mean(diversity_stats['manip_range']):.6f}")
        print(f"  Distribución de selección por mixtura:")
        for mix_idx in range(num_mixtures):
            count = diversity_stats['selection_distribution'][mix_idx]
            print(f"    Mixtura #{mix_idx + 1}: {count}/{can_puntos} ({count/can_puntos*100:.1f}%)")
        
        # Usar estas predicciones refinadas
        predictions_affine = predictions_by_manip
        ik_times = avg_times
        failed_cases = []
    else:
        # Flujo normal: solo refinar la de mayor probabilidad
        predictions_affine, ik_times, failed_cases = affine(
            predictions, values, can_puntos, method, 
            use_manipulability=False,
            alpha=alpha
        )

    # ========================
    # Calcular errores cartesianos
    # ========================
    errors = []
    total_times = []

    for i in range(can_puntos):
        cart_pred = MGD(predictions_affine[i][0], predictions_affine[i][1], predictions_affine[i][2])
        err = np.sqrt(np.sum((values[i] - np.array(cart_pred))**2))
        errors.append(err)
        total_times.append(tiempo_promedio_mdn + ik_times[i])

    errors = np.array(errors)
    total_times = np.array(total_times)

    # ========================
    # CALCULAR MANIPULABILIDAD
    # ========================
    print("\n📊 Calculando manipulabilidad...")
    manipulability_all = np.zeros(can_puntos)
    theta_complete = np.zeros((can_puntos, 6))
    
    log_interval = max(1, can_puntos // 20)
    for i in range(can_puntos):
        if i % log_interval == 0 or i == can_puntos - 1:
            print(f"    [{i+1}/{can_puntos}] calculando manipulabilidad... ({(i+1)/can_puntos*100:.1f}%)")
        
        # Completar con ceros para t4, t5, t6
        theta_complete[i] = np.array([
            predictions_affine[i, 0],
            predictions_affine[i, 1],
            predictions_affine[i, 2],
            0, 0, 0
        ])
        
        # Calcular manipulabilidad
        w = compute_manipulability(theta_complete[i], Twist, method='yoshikawa')
        manipulability_all[i] = w
    
    print(f"    ✅ Manipulabilidad calculada para todas las muestras")

    # ========================
    # Filtrado de outliers
    # ========================
    Q1, Q3 = np.percentile(errors, [25, 75])
    IQR = Q3 - Q1
    umbral = 1.5 * IQR
    valid_mask = (errors >= Q1 - umbral) & (errors <= Q3 + umbral)
    
    valid_errors = errors[valid_mask]
    valid_times = total_times[valid_mask]
    valid_manip = manipulability_all[valid_mask]
    valid_theta = theta_complete[valid_mask]

    # ========================
    # Resultados
    # ========================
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
    
    # Contar por umbrales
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

    # ========================
    # Guardar resultados .mat
    # ========================
    suffix = "seleccion_manip" if use_manipulability else "sin_manip"
    filename = f"resultados_manipulabilidad_ia_puma_{suffix}.mat"

    data_to_save = {
        "theta_all": theta_complete,
        "theta_valid": valid_theta,
        "manipulability_all": manipulability_all,
        "manipulability_valid": valid_manip,
        "errors_all": errors,
        "errors_valid": valid_errors,
        "ik_times": ik_times,
        "total_times": total_times,
        "valid_times": valid_times,
        "poses_target": values,
        "failed_cases_count": len(failed_cases),
        "num_samples": can_puntos,
        "num_valid": len(valid_errors),
        "mdn_time_per_sample": tiempo_promedio_mdn,
        "robot_name": "PUMA",
        "method": f"MDN_IA_{method}_{'ManipSelect' if use_manipulability else 'Standard'}",
        "use_manipulability_selection": use_manipulability
    }
    savemat(filename, data_to_save)
    print(f"\n✅ Resultados guardados en: {filename}")
    
    print(f"\n{'='*70}")
    print("✅ ANÁLISIS COMPLETADO")
    print(f"{'='*70}")


# =====================================================
# 5. Ejecución principal
# =====================================================
if __name__ == "__main__":
    list_methods = ["Nelder-Mead"]
    modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
    modelo.load_state_dict(torch.load("final_mdn_model_puma.pth", map_location='cpu'))
    
    print("\n" + "="*70)
    print("COMPARACIÓN: SELECCIÓN DE SOLUCIONES POR MANIPULABILIDAD")
    print("="*70)
    
    for method in list_methods:
        # Ejecutar SIN selección por manipulabilidad (baseline)
        print("\n" + "🔵 "*35)
        print("CASO 1: ESTÁNDAR (máxima probabilidad)")
        print("🔵 "*35)
        init(method, modelo, use_manipulability=False)
        
        # Ejecutar CON selección por manipulabilidad
        print("\n" + "🟢 "*35)
        print("CASO 2: SELECCIÓN POR MANIPULABILIDAD")
        print("🟢 "*35)
        init(method, modelo, use_manipulability=True)
