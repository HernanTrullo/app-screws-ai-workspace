#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnóstico de errores cartesianos para ENDO y UR5

Investiga por qué ENDO muestra errores de 10^-5 en lugar de 10^-16
"""

import numpy as np
import sys
import os

# Agregar la ruta del proyecto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
screws_parent = os.path.abspath(os.path.join(current_dir, '..', 'data', 'Screws_ik_version_final'))
sys.path.insert(0, project_root)
sys.path.insert(0, screws_parent)

from toolbox.screws_code import joint2twist, forward_kinematics_poe, expScrew
from toolbox.paden_kahan import paden_kahan_one, paden_kahan_two
from toolbox.pardos_gotor import pardos_gotor_three

# =====================================================
# CONFIGURACIÓN DEL ROBOT ENDO
# =====================================================
print("=" * 70)
print("DIAGNÓSTICO: ROBOT ENDO")
print("=" * 70)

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

Hst0 = np.array([[1, 0, 0, 0],
                 [0, 1, 0, -D3],
                 [0, 0, 1, D3],
                 [0, 0, 0, 1]])

print(f"\nConfiguración ENDO:")
print(f"D3 = {D3}")
print(f"Hst0:\n{Hst0}")

# Función IK
def ik_robot_endo(H_deseada):
    ThSTR = np.zeros((4, 4))
    
    # Paso 1
    pkf = H_deseada @ np.linalg.inv(Hst0) @ np.append(pf, 1)
    Theta4 = pardos_gotor_three(Twist[:, 3:4], pf, po, np.linalg.norm(pkf[0:3] - po))
    ThSTR[0:2, 3] = Theta4[0]
    ThSTR[2:4, 3] = Theta4[1]
    
    # Paso 2
    pkf = H_deseada @ np.linalg.inv(Hst0) @ np.append(pf, 1)
    for i in range(2):
        TwMag_4 = np.hstack((Twist[:, 3], Theta4[i]))
        Hpf = expScrew(TwMag_4) @ np.append(pf, 1)
        pff = Hpf[:3]
        Th1Th2 = paden_kahan_two(Twist[:, 0], Twist[:, 1], pff, pkf[:3])
        ThSTR[2*i, 0:2] = Th1Th2[0]
        ThSTR[2*i+1, 0:2] = Th1Th2[1]
    
    # Paso 3
    noap_if = H_deseada @ np.linalg.inv(Hst0) @ np.append(pp, 1)
    for i in range(4):
        TwMag_4 = np.hstack((Twist[:, 3], ThSTR[i, 3]))
        Hpp = expScrew(TwMag_4) @ np.append(pp, 1)
        pfp = Hpp[:3]
        pkp = np.linalg.inv(expScrew(np.hstack((Twist[:, 0], ThSTR[i, 0])))) @ noap_if
        pkp = np.linalg.inv(expScrew(np.hstack((Twist[:, 1], ThSTR[i, 1])))) @ pkp
        ThSTR[i, 2] = paden_kahan_one(Twist[:, 2:3], pfp, pkp[:3])
    
    return ThSTR

# Test con configuración simple
print("\n" + "-" * 70)
print("TEST 1: Configuración theta = [0.1, 0.2, 0.15, 0.1]")
print("-" * 70)

theta_test = np.array([0.1, 0.2, 0.15, 0.1])

# Forward kinematics con esta theta
TwMag = np.vstack((Twist[:, :4], theta_test))
H_forward = forward_kinematics_poe(TwMag) @ Hst0
pd_forward = H_forward[:3, 3]

print(f"\nTheta test: {theta_test}")
print(f"Posición forward: {pd_forward}")

# Inverse kinematics
theta_solutions = ik_robot_endo(H_forward)

print(f"\nSoluciones IK obtenidas: {theta_solutions.shape[0]}")
print("\nVerificación de cada solución:")

for i, theta_sol in enumerate(theta_solutions):
    # Reconstruir pose
    TwMag_sol = np.vstack((Twist[:, :4], theta_sol))
    H_sol = forward_kinematics_poe(TwMag_sol) @ Hst0
    pd_sol = H_sol[:3, 3]
    
    # Error
    error_pos = np.linalg.norm(pd_sol - pd_forward)
    error_theta = np.linalg.norm(theta_sol - theta_test)
    
    print(f"\nSolución {i+1}:")
    print(f"  Theta: {theta_sol}")
    print(f"  Posición: {pd_sol}")
    print(f"  Error posición: {error_pos:.2e} m")
    print(f"  Error theta: {error_theta:.2e} rad")
    
    # Revisar si es la solución original
    if error_theta < 1e-6:
        print(f"  ✓ Esta es la solución original (error theta < 1e-6)")

# Test con configuración aleatoria
print("\n" + "-" * 70)
print("TEST 2: Configuración aleatoria")
print("-" * 70)

np.random.seed(42)
theta_random = np.random.uniform([-np.pi/2, -np.pi/2, -np.pi/2, 0],
                                 [np.pi/2, np.pi/2, np.pi/2, 0.2],
                                 size=4)

# Forward kinematics
TwMag_rand = np.vstack((Twist[:, :4], theta_random))
H_rand = forward_kinematics_poe(TwMag_rand) @ Hst0
pd_rand = H_rand[:3, 3]

print(f"\nTheta random: {theta_random}")
print(f"Posición forward: {pd_rand}")

# Inverse kinematics
try:
    theta_solutions_rand = ik_robot_endo(H_rand)
    
    print(f"\nSoluciones IK obtenidas: {theta_solutions_rand.shape[0]}")
    
    valid_count = 0
    for i, theta_sol in enumerate(theta_solutions_rand):
        # Reconstruir pose
        TwMag_sol = np.vstack((Twist[:, :4], theta_sol))
        H_sol = forward_kinematics_poe(TwMag_sol) @ Hst0
        pd_sol = H_sol[:3, 3]
        
        # Error
        error_pos = np.linalg.norm(pd_sol - pd_rand)
        
        if error_pos < 1e-3:
            valid_count += 1
            print(f"\nSolución {i+1} (VÁLIDA):")
            print(f"  Theta: {theta_sol}")
            print(f"  Error posición: {error_pos:.2e} m")
            
except Exception as e:
    print(f"\n❌ Error en IK: {str(e)}")

print("\n" + "=" * 70)
print("CONCLUSIÓN")
print("=" * 70)
print("Si el error es 10^-16 para theta_test pero 10^-5 para theta_random,")
print("entonces el problema está en la precisión numérica del IK, no en la FK.")
print("Esto sugiere que el algoritmo IK tiene limitaciones de convergencia.")
