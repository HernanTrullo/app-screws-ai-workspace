#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test de depuración para verificar el jacobiano reducido

Verifica las dimensiones del jacobiano y el cálculo de manipulabilidad
para robots con diferentes DOF.
"""

import numpy as np
import sys
import os

# Agregar la ruta del proyecto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, project_root)

from core.algorithms.manipulability import compute_manipulability

# ============================================================
# TEST 1: Robot SCARA (4 DOF)
# ============================================================
print("=" * 70)
print("TEST 1: ROBOT SCARA (4 DOF)")
print("=" * 70)

# Configuración SCARA desde el script original
Twist_SCARA = np.array([
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [1, 1, 1, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 1]
])

# Configuración de prueba
theta_test = np.array([0.1, 0.2, 0.05, 0.3])

print(f"\nTwist matrix shape: {Twist_SCARA.shape}")
print(f"Theta shape: {theta_test.shape}")
print(f"Número de DOF: {theta_test.shape[0]}")

# Calcular manipulabilidad con retorno de jacobiano
w, J = compute_manipulability(theta_test, Twist_SCARA, return_jacobian=True)

print(f"\nJacobiano completo shape: {J.shape}")
print(f"Manipulabilidad: {w:.6f}")

# Verificar jacobiano reducido manualmente
n_dof = theta_test.shape[0]
J_reduced = J[:n_dof, :]
print(f"\nJacobiano reducido shape: {J_reduced.shape}")
print(f"Jacobiano reducido:\n{J_reduced}")

# Calcular determinante manualmente
JJT = J_reduced @ J_reduced.T
det_JJT = np.linalg.det(JJT)
w_manual = np.sqrt(np.abs(det_JJT))

print(f"\nJ_reduced * J_reduced^T shape: {JJT.shape}")
print(f"det(J * J^T): {det_JJT:.10e}")
print(f"Manipulabilidad manual: {w_manual:.10e}")

# Verificar valores singulares
singular_values = np.linalg.svd(J_reduced, compute_uv=False)
print(f"\nValores singulares del jacobiano reducido:")
for i, sv in enumerate(singular_values):
    print(f"  σ{i+1}: {sv:.10e}")

# ============================================================
# TEST 2: Robot R700 (5 DOF)
# ============================================================
print("\n" + "=" * 70)
print("TEST 2: ROBOT R700 (5 DOF)")
print("=" * 70)

# Configuración R700 desde el script original
Twist_R700 = np.array([
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0],
    [1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
])

# Configuración de prueba
theta_test_r700 = np.array([0.1, 0.2, 0.15, -0.3, 0.05])

print(f"\nTwist matrix shape: {Twist_R700.shape}")
print(f"Theta shape: {theta_test_r700.shape}")
print(f"Número de DOF: {theta_test_r700.shape[0]}")

# Calcular manipulabilidad con retorno de jacobiano
w_r700, J_r700 = compute_manipulability(theta_test_r700, Twist_R700, return_jacobian=True)

print(f"\nJacobiano completo shape: {J_r700.shape}")
print(f"Manipulabilidad: {w_r700:.6f}")

# Verificar jacobiano reducido manualmente
n_dof_r700 = theta_test_r700.shape[0]
J_reduced_r700 = J_r700[:n_dof_r700, :]
print(f"\nJacobiano reducido shape: {J_reduced_r700.shape}")

# Calcular determinante manualmente
JJT_r700 = J_reduced_r700 @ J_reduced_r700.T
det_JJT_r700 = np.linalg.det(JJT_r700)
w_manual_r700 = np.sqrt(np.abs(det_JJT_r700))

print(f"\nJ_reduced * J_reduced^T shape: {JJT_r700.shape}")
print(f"det(J * J^T): {det_JJT_r700:.10e}")
print(f"Manipulabilidad manual: {w_manual_r700:.10e}")

# Verificar valores singulares
singular_values_r700 = np.linalg.svd(J_reduced_r700, compute_uv=False)
print(f"\nValores singulares del jacobiano reducido:")
for i, sv in enumerate(singular_values_r700):
    print(f"  σ{i+1}: {sv:.10e}")

# ============================================================
# TEST 3: Robot PUMA (6 DOF) - Para comparación
# ============================================================
print("\n" + "=" * 70)
print("TEST 3: ROBOT PUMA (6 DOF) - Comparación")
print("=" * 70)

# Configuración PUMA simplificada
Twist_PUMA = np.array([
    [0, 0, 0, 0, 0, 1],
    [0, 1, 1, 0, 1, 0],
    [1, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, -0.5, 0, 0, 0],
    [0, 0, 0, 0, 0, 0]
])

# Configuración de prueba
theta_test_puma = np.array([0.1, 0.2, 0.15, -0.3, 0.05, 0.1])

print(f"\nTwist matrix shape: {Twist_PUMA.shape}")
print(f"Theta shape: {theta_test_puma.shape}")
print(f"Número de DOF: {theta_test_puma.shape[0]}")

# Calcular manipulabilidad con retorno de jacobiano
w_puma, J_puma = compute_manipulability(theta_test_puma, Twist_PUMA, return_jacobian=True)

print(f"\nJacobiano completo shape: {J_puma.shape}")
print(f"Manipulabilidad: {w_puma:.6f}")

print("\n" + "=" * 70)
print("CONCLUSIONES")
print("=" * 70)
print("Si los valores singulares son todos cero o muy pequeños,")
print("significa que el twist matrix está mal configurado o que")
print("la configuración articular genera una singularidad.")
