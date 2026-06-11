#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cálculo de manipulabilidad para predicciones IA - SCARA

Basado en el flujo de otros robots:
1. Carga el modelo MDN entrenado
2. Genera configuraciones articulares aleatorias
3. Calcula poses con MGD
4. Predice con MDN + refinamiento
5. Calcula manipulabilidad con el módulo core

Autor: Hernan Trullo
Fecha: Enero 2026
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

# Agregar paths necesarios
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
screws_path = os.path.join(project_root, 'data', 'Screws_ik_version_final')

print(f"Current dir: {current_dir}")
print(f"Project root: {project_root}")
print(f"Screws path: {screws_path}")

sys.path.insert(0, project_root)
sys.path.insert(0, screws_path)

# Importar módulos necesarios
from core.toolbox.IA.src.mdn_architectures import MDN_Base
from toolbox.screws_code import joint2twist
from core.algorithms.manipulability import compute_manipulability

# ------------------------------------------------------------------
# CONFIGURACIÓN DEL ROBOT SCARA
# ------------------------------------------------------------------
n = 4  # 4 DOF: 3 rotacionales + 1 prismática

# Puntos de articulación
po = np.array([0.0, 0.0, 0.0])
pr = np.array([0.4, 0.0, 0.0])
pf = np.array([0.65, 0.0, 0.0])
pp = np.array([0.65, 0.0, 0.125])

# Ejes de rotación
AxisY = np.array([0.0, 1.0, 0.0])
AxisY_neg = np.array([0.0, -1.0, 0.0])

# Matriz de puntos (columnas)
Point = np.column_stack((po, pr, pf, pp))

# Tipos de articulaciones: R, R, P, R
JointType = ['rot', 'rot', 'tra', 'rot']

# Ejes de las articulaciones
Axis = np.column_stack([AxisY, AxisY, AxisY, AxisY_neg])

# Construir matriz de Twists
Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

print("="*70)
print("CONFIGURACIÓN ROBOT SCARA")
print("="*70)
print(f"Número de articulaciones: {n}")
print(f"Tipos de articulación: {JointType}")
print(f"Matriz de Twists shape: {Twist.shape}")
print(f"\nTwist:\n{Twist}")

# =====================================================
# 1. Cinemática directa del SCARA
# =====================================================
def MGD_SCARA(q1, q2, q3, q4):
    """
    Modelo geométrico directo del SCARA.
    
    Parámetros:
    -----------
    q1 : float - Ángulo articulación 1 (rad)
    q2 : float - Ángulo articulación 2 (rad)
    q3 : float - Desplazamiento prismático articulación 3 (m)
    q4 : float - Ángulo articulación 4 (rad)
    
    Retorna:
    --------
    [x, y, z] : list - Posición cartesiana
    """
    D2 = 0.5  # Longitud eslabón 1
    D3 = 0.3  # Longitud eslabón 2
    
    x = D3*np.cos(q1+q2) + D2*np.cos(q1)
    y = D3*np.sin(q1+q2) + D2*np.sin(q1)
    z = q3
    
    return [x, y, z]


# =====================================================
# 2. Cargar modelo MDN
# =====================================================
def load_mdn_model():
    """Carga el modelo MDN entrenado para SCARA"""
    model_path = os.path.join(current_dir, 'mdn_model_scara.pth')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el modelo: {model_path}")
    
    # Arquitectura del SCARA: input=3 (x,y,z), output=4 (q1,q2,q3,q4), mixturas=6
    model = MDN_Base(input_dim=3, output_dim=4, num_mixtures=6, hidden_dim=256)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    print(f"\n✓ Modelo MDN cargado: {os.path.basename(model_path)}")
    print(f"  Arquitectura: input={3}, output={4}, mixturas={6}")
    
    return model


# =====================================================
# 3. Predicción con MDN
# =====================================================
def predict_mdn(model, pose):
    """
    Predice configuraciones articulares desde una pose.
    
    Parameters:
    -----------
    model : MDN_Base
        Modelo entrenado
    pose : array [x, y, z]
        Pose objetivo (posición 3D)
        
    Returns:
    --------
    predictions : array (num_mixtures, 4)
        Predicciones de configuración articular
    """
    with torch.no_grad():
        pose_tensor = torch.FloatTensor(pose).unsqueeze(0)  # (1, 3)
        pi, mu, sigma = model(pose_tensor)
        
        # Extraer todas las mixturas
        num_mixtures = mu.shape[1]
        predictions = mu[0].numpy()  # (num_mixtures, 4)
    
    return predictions


# =====================================================
# 4. Refinamiento con optimización
# =====================================================
def affine(prediction, target_pose, method='Nelder-Mead'):
    """
    Refina una predicción usando optimización numérica.
    
    Parameters:
    -----------
    prediction : array (4,)
        Configuración articular inicial
    target_pose : array (3,)
        Pose objetivo [x, y, z]
    method : str
        Método de optimización
        
    Returns:
    --------
    result : array (4,)
        Configuración articular refinada
    """
    def cost_function(q):
        """Función de costo: error euclidiano"""
        q1, q2, q3, q4 = q
        predicted_pose = MGD_SCARA(q1, q2, q3, q4)
        error = np.linalg.norm(np.array(predicted_pose) - np.array(target_pose))
        return error
    
    # Optimizar
    result = minimize(
        cost_function,
        prediction,
        method=method,
        options={'xatol': 1e-16, 'fatol': 1e-16}
    )
    
    return result.x


# =====================================================
# 5. Inicialización y cálculo de manipulabilidad
# =====================================================
def init(model, method='Nelder-Mead'):
    """
    Genera datos aleatorios, predice con MDN y calcula manipulabilidad.
    
    Parameters:
    -----------
    model : MDN_Base
        Modelo MDN entrenado
    method : str
        Método de refinamiento
        
    Returns:
    --------
    results : dict
        Diccionario con todos los resultados
    """
    np.random.seed(42)
    num_samples = 1000
    
    # Rangos articulares del SCARA
    q1_min, q1_max = -np.pi, np.pi
    q2_min, q2_max = -np.pi/2, np.pi/2
    q3_min, q3_max = 0.0, 0.3  # Rango prismático
    q4_min, q4_max = -np.pi, np.pi
    
    # Almacenamiento
    theta_valid = []
    manipulability_valid = []
    errors_valid = []
    poses_target = []
    computation_times = []
    
    print(f"\n{'='*70}")
    print(f"GENERANDO {num_samples} MUESTRAS ALEATORIAS")
    print(f"{'='*70}")
    
    valid_count = 0
    
    for i in range(num_samples):
        # Generar configuración aleatoria
        q1 = np.random.uniform(q1_min, q1_max)
        q2 = np.random.uniform(q2_min, q2_max)
        q3 = np.random.uniform(q3_min, q3_max)
        q4 = np.random.uniform(q4_min, q4_max)
        
        theta_random = np.array([q1, q2, q3, q4])
        
        # Calcular pose objetivo
        pose_target = MGD_SCARA(q1, q2, q3, q4)
        
        # Predecir con MDN
        start_time = time.time()
        predictions = predict_mdn(model, pose_target)
        
        # Refinar la primera mixtura (podría refinarse todas)
        theta_refined = affine(predictions[0], pose_target, method)
        elapsed_time = time.time() - start_time
        
        # Verificar error
        pose_pred = MGD_SCARA(*theta_refined)
        error = np.linalg.norm(np.array(pose_pred) - np.array(pose_target))
        
        # Solo guardar soluciones válidas (error < 1e-3 m)
        if error < 1e-3:
            # Calcular manipulabilidad
            manip = compute_manipulability(theta_refined, Twist, method='yoshikawa')
            
            theta_valid.append(theta_refined)
            manipulability_valid.append(manip)
            errors_valid.append(error)
            poses_target.append(pose_target)
            computation_times.append(elapsed_time * 1000)  # ms
            
            valid_count += 1
        
        # Progreso
        if (i + 1) % 100 == 0:
            print(f"  Procesado: {i+1}/{num_samples} | Válidas: {valid_count}")
    
    print(f"\n{'='*70}")
    print(f"RESUMEN DE RESULTADOS")
    print(f"{'='*70}")
    print(f"Muestras totales:     {num_samples}")
    print(f"Soluciones válidas:   {valid_count} ({valid_count/num_samples*100:.1f}%)")
    
    # Convertir a arrays
    results = {
        'theta_valid': np.array(theta_valid),
        'manipulability_valid': np.array(manipulability_valid),
        'errors_valid': np.array(errors_valid),
        'poses_target': np.array(poses_target),
        'computation_times': np.array(computation_times),
        'num_samples': num_samples,
        'num_valid': valid_count,
        'Twist': Twist
    }
    
    # Estadísticas de manipulabilidad
    if valid_count > 0:
        print(f"\nManipulabilidad:")
        print(f"  Media:    {np.mean(results['manipulability_valid']):.6f}")
        print(f"  Mediana:  {np.median(results['manipulability_valid']):.6f}")
        print(f"  Std:      {np.std(results['manipulability_valid']):.6f}")
        print(f"  Mín:      {np.min(results['manipulability_valid']):.6f}")
        print(f"  Máx:      {np.max(results['manipulability_valid']):.6f}")
        
        print(f"\nError cartesiano:")
        print(f"  Promedio: {np.mean(results['errors_valid']):.2e} m")
        print(f"  Máximo:   {np.max(results['errors_valid']):.2e} m")
        
        print(f"\nTiempo de cómputo:")
        print(f"  Promedio: {np.mean(results['computation_times']):.2f} ms")
    
    return results


# =====================================================
# 6. Guardar resultados
# =====================================================
def save_results(results):
    """Guarda resultados en archivo .mat"""
    output_dir = os.path.join(project_root, 'data', 'entrenamientos', 'archivos_manipulability')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'resultados_manipulabilidad_ia_scara.mat')
    
    savemat(output_file, {
        'theta_valid': results['theta_valid'],
        'manipulability_valid': results['manipulability_valid'],
        'manipulability_all': results['manipulability_valid'],  # Para compatibilidad
        'errors_valid': results['errors_valid'],
        'poses_target': results['poses_target'],
        'computation_times': results['computation_times'],
        'num_samples': results['num_samples'],
        'num_valid': results['num_valid'],
        'Twist': results['Twist'],
        'robot_name': 'SCARA',
        'method': 'IA_MDN',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })
    
    print(f"\n✓ Resultados guardados en:")
    print(f"  {output_file}")
    
    return output_file


# =====================================================
# MAIN
# =====================================================
def main():
    print("\n" + "="*70)
    print("ANÁLISIS DE MANIPULABILIDAD - ROBOT SCARA (MÉTODO IA)")
    print("="*70)
    
    # 1. Cargar modelo
    model = load_mdn_model()
    
    # 2. Generar datos y calcular manipulabilidad
    results = init(model, method='Nelder-Mead')
    
    # 3. Guardar resultados
    save_results(results)
    
    print(f"\n{'='*70}")
    print("ANÁLISIS COMPLETADO")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
