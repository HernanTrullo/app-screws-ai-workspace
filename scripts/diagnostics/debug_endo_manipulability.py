#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug: Análisis de manipulabilidad ENDO
"""

import numpy as np
import sys
from pathlib import Path

# Permite ejecutar el diagnostico directamente desde cualquier directorio.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.algorithms.manipulability import compute_manipulability
from core.toolbox.ScrewsTheory.scr.screws_utils import geo_jacobian_s, joint2twist

# =====================================================
# CONFIGURACIÓN DEL ROBOT ENDO
# =====================================================
n = 4
D3 = 0.45

po = np.array([0, 0, 0])
pf = np.array([0, -D3, 0])
pp = np.array([0, -D3, D3])

AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])
Point = np.column_stack([po, po, pf, pf])

JointType = ['rot'] * n
JointType[3] = 'tra'
Axis = np.column_stack([AxisZ, AxisY, AxisY, AxisZ])

Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

print("="*70)
print("DEBUG: MANIPULABILIDAD ENDO")
print("="*70)

print("\n--- MATRIZ DE TWISTS ---")
print("Shape:", Twist.shape)
print(Twist)

print("\n--- TIPOS DE ARTICULACIÓN ---")
for i, jt in enumerate(JointType):
    print(f"  Articulación {i+1}: {jt}")

# Probar con 5 configuraciones diferentes
test_configs = [
    np.array([0, 0, 0, 0]),
    np.array([np.pi/4, np.pi/6, -np.pi/3, 0.1]),
    np.array([np.pi/2, 0, np.pi/4, 0.2]),
    np.array([-np.pi/3, np.pi/4, np.pi/6, 0.05]),
    np.array([np.pi/6, -np.pi/4, 0, 0.15]),
]

print("\n" + "="*70)
print("PROBANDO 5 CONFIGURACIONES DIFERENTES")
print("="*70)

for idx, theta in enumerate(test_configs):
    print(f"\n--- Configuración {idx+1} ---")
    print(f"θ = {theta}")
    
    # Construir TwMag
    TwMag = np.vstack([Twist, theta])
    
    # Calcular jacobiano
    jacobian = geo_jacobian_s(TwMag)
    print(f"\nJacobiano shape: {jacobian.shape}")
    print("Jacobiano:")
    print(jacobian)
    
    # Analizar filas activas
    row_norms = np.linalg.norm(jacobian, axis=1)
    print(f"\nNormas de filas: {row_norms}")
    active_rows = row_norms > 1e-10
    print(f"Filas activas: {np.where(active_rows)[0]}")
    
    # Jacobiano reducido
    jacobian_reduced = jacobian[active_rows, :]
    print(f"\nJacobiano reducido shape: {jacobian_reduced.shape}")
    print("Jacobiano reducido:")
    print(jacobian_reduced)
    
    # Valores singulares
    singular_values = np.linalg.svd(jacobian_reduced, compute_uv=False)
    print(f"\nValores singulares: {singular_values}")
    
    # Filtrar no nulos
    nonzero_sv = singular_values[singular_values > 1e-10]
    print(f"Valores singulares no nulos: {nonzero_sv}")
    
    # Calcular manipulabilidad
    if len(nonzero_sv) > 0:
        manipulability = np.prod(nonzero_sv)
    else:
        manipulability = 0.0
    
    print(f"\n>>> Manipulabilidad (producto SV): {manipulability:.10f}")
    
    # Comparar con la función oficial
    manip_official = compute_manipulability(theta, Twist, method='yoshikawa')
    print(f">>> Manipulabilidad (función oficial): {manip_official:.10f}")
    
    print("-"*70)

print("\n" + "="*70)
print("ANÁLISIS COMPLETADO")
print("="*70)
