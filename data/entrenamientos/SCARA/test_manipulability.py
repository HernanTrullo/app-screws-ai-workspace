#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test simple para verificar la configuración del robot SCARA
y el cálculo de manipulabilidad.
"""

import numpy as np
import sys
import os

# Agregar paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
screws_path = os.path.join(project_root, 'data', 'Screws_ik_version_final')

print(f"Current dir: {current_dir}")
print(f"Project root: {project_root}")

sys.path.insert(0, project_root)
sys.path.insert(0, screws_path)

from toolbox.screws_code import joint2twist
from core.algorithms.manipulability import compute_manipulability

# Configuración del robot SCARA
n = 4

# Puntos
po = np.array([0.0, 0.0, 0.0])
pr = np.array([0.4, 0.0, 0.0])
pf = np.array([0.65, 0.0, 0.0])
pp = np.array([0.65, 0.0, 0.125])

# Ejes
AxisY = np.array([0.0, 1.0, 0.0])
AxisY_neg = np.array([0.0, -1.0, 0.0])

Point = np.column_stack((po, pr, pf, pp))
JointType = ['rot', 'rot', 'tra', 'rot']
Axis = np.column_stack([AxisY, AxisY, AxisY, AxisY_neg])

# Construir Twist
Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

print("\n" + "="*70)
print("CONFIGURACIÓN SCARA")
print("="*70)
print(f"Número de articulaciones: {n}")
print(f"Tipos: {JointType}")
print(f"\nTwist shape: {Twist.shape}")
print(f"Twist:\n{Twist}")

# Probar algunas configuraciones
print("\n" + "="*70)
print("PROBANDO MANIPULABILIDAD EN DIFERENTES CONFIGURACIONES")
print("="*70)

test_configs = [
    np.array([0, 0, 0, 0]),
    np.array([np.pi/4, np.pi/6, 0.1, 0]),
    np.array([np.pi/2, 0, 0.15, np.pi/4]),
]

for idx, theta in enumerate(test_configs):
    print(f"\nConfiguración {idx+1}: {theta}")
    manip = compute_manipulability(theta, Twist, method='yoshikawa')
    print(f"  Manipulabilidad: {manip:.6f}")

print("\n" + "="*70)
print("TEST COMPLETADO")
print("="*70)
