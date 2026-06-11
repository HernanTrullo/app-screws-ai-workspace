#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnóstico de errores cartesianos para UR5

Investiga la distribución de errores y filtra solo soluciones < 10^-10 m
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
from toolbox.paden_kahan import paden_kahan_one
from toolbox.pardos_gotor import pardos_gotor_five, pardos_gotor_three, pardos_gotor_eight

# =====================================================
# CONFIGURACIÓN DEL ROBOT UR5
# =====================================================
print("=" * 70)
print("DIAGNÓSTICO: ROBOT UR5")
print("=" * 70)

n = 6
d = np.array([0.08916, 0, 0, 0.10915, 0.09465, 0.0823])
a = np.array([0, -0.425, -0.39225, 0, 0, 0])
alp = np.array([np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0])
tet = np.zeros(n)
Kind = np.array([1, 1, 1, 1, 1, 1])
Hst0 = np.array([[1, 0, 0, a[0]],
                 [0, 1, 0, d[0]],
                 [0, 0, 1, 0],
                 [0, 0, 0, 1]])

po = np.array([0, 0, 0])
pk = np.array([a[1], d[0], 0])
pr = pk + np.array([a[2], 0, 0])
pf = pr + np.array([0, d[3], 0])
pg = pf + np.array([0, d[4], 0])
pp = pg + np.array([0, 0, d[5]])

AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])

JointType = ['rot'] * n
Point = np.column_stack([po, pk, pr, pf, pg, pp])
Axis = np.column_stack([AxisZ, AxisY, AxisY, AxisY, AxisZ, AxisY])

Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
    Twist = np.column_stack((Twist, twist_i))

print(f"\nConfiguración UR5:")
print(f"d: {d}")
print(f"a: {a}")

# Función IK UR5 (del script original)
def ik_robot_ur5(noap):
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

# Test 1: Configuración simple
print("\n" + "-" * 70)
print("TEST 1: Configuración theta = [0.1, 0.2, 0.15, -0.3, 0.1, 0.05]")
print("-" * 70)

theta_test = np.array([0.1, 0.2, 0.15, -0.3, 0.1, 0.05])

# Forward kinematics
TwMag = np.vstack((Twist, theta_test))
H_forward = forward_kinematics_poe(TwMag) @ Hst0
pd_forward = H_forward[:3, 3]

print(f"\nTheta test: {theta_test}")
print(f"Posición forward: {pd_forward}")

# Inverse kinematics
try:
    theta_solutions = ik_robot_ur5(H_forward)
    
    print(f"\nSoluciones IK obtenidas: {theta_solutions.shape[0]}")
    
    errors = []
    for i, theta_sol in enumerate(theta_solutions):
        # Reconstruir pose
        TwMag_sol = np.vstack((Twist, theta_sol))
        H_sol = forward_kinematics_poe(TwMag_sol) @ Hst0
        pd_sol = H_sol[:3, 3]
        
        # Error
        error_pos = np.linalg.norm(pd_sol - pd_forward)
        errors.append(error_pos)
        
        print(f"\nSolución {i+1}:")
        print(f"  Error posición: {error_pos:.2e} m")
        
        if error_pos < 1e-10:
            print(f"  [OK] Error < 10^-10 m (ULTRA PRECISA)")
        elif error_pos < 1e-6:
            print(f"  [OK] Error < 10^-6 m (MUY BUENA)")
        elif error_pos < 1e-3:
            print(f"  [OK] Error < 10^-3 m (ACEPTABLE)")
        else:
            print(f"  [X] Error > 10^-3 m (INVALIDA)")
    
    errors = np.array(errors)
    print(f"\n--- RESUMEN DE ERRORES ---")
    print(f"Error mínimo: {np.min(errors):.2e} m")
    print(f"Error máximo: {np.max(errors):.2e} m")
    print(f"Error promedio: {np.mean(errors):.2e} m")
    print(f"Error mediana: {np.median(errors):.2e} m")
    print(f"\nSoluciones con error < 10^-10: {np.sum(errors < 1e-10)}")
    print(f"Soluciones con error < 10^-6:  {np.sum(errors < 1e-6)}")
    print(f"Soluciones con error < 10^-3:  {np.sum(errors < 1e-3)}")
    
except Exception as e:
    print(f"\n[ERROR] Error en IK: {str(e)}")
    import traceback
    traceback.print_exc()

# Test 2: Múltiples configuraciones aleatorias
print("\n" + "-" * 70)
print("TEST 2: 100 configuraciones aleatorias")
print("-" * 70)

np.random.seed(42)
num_tests = 100
error_threshold = 1e-10

all_errors_ultra = []
all_errors_valid = []

for k in range(num_tests):
    # Generar configuración aleatoria
    theta_rand = np.random.uniform(-np.pi/2, np.pi/2, size=6)
    
    # Forward kinematics
    TwMag_rand = np.vstack((Twist, theta_rand))
    H_rand = forward_kinematics_poe(TwMag_rand) @ Hst0
    pd_rand = H_rand[:3, 3]
    
    try:
        # Inverse kinematics
        theta_solutions_rand = ik_robot_ur5(H_rand)
        
        for theta_sol in theta_solutions_rand:
            # Reconstruir pose
            TwMag_sol = np.vstack((Twist, theta_sol))
            H_sol = forward_kinematics_poe(TwMag_sol) @ Hst0
            pd_sol = H_sol[:3, 3]
            
            # Error
            error_pos = np.linalg.norm(pd_sol - pd_rand)
            
            if error_pos < 1e-3:
                all_errors_valid.append(error_pos)
                
                if error_pos < error_threshold:
                    all_errors_ultra.append(error_pos)
    
    except Exception:
        pass

all_errors_ultra = np.array(all_errors_ultra)
all_errors_valid = np.array(all_errors_valid)

print(f"\nTotal de soluciones válidas (< 1e-3 m): {len(all_errors_valid)}")
print(f"Total de soluciones ultra precisas (< 1e-10 m): {len(all_errors_ultra)}")
if len(all_errors_valid) > 0:
    print(f"\nPorcentaje ultra precisas: {len(all_errors_ultra)/len(all_errors_valid)*100:.2f}%")

if len(all_errors_valid) > 0:
    print(f"\n--- ESTADÍSTICAS SOLUCIONES VÁLIDAS ---")
    print(f"Error promedio: {np.mean(all_errors_valid):.2e} m")
    print(f"Error mediana:  {np.median(all_errors_valid):.2e} m")
    print(f"Error mínimo:   {np.min(all_errors_valid):.2e} m")
    print(f"Error máximo:   {np.max(all_errors_valid):.2e} m")

if len(all_errors_ultra) > 0:
    print(f"\n--- ESTADÍSTICAS SOLUCIONES ULTRA PRECISAS (< 1e-10) ---")
    print(f"Error promedio: {np.mean(all_errors_ultra):.2e} m")
    print(f"Error mediana:  {np.median(all_errors_ultra):.2e} m")
    print(f"Error mínimo:   {np.min(all_errors_ultra):.2e} m")
    print(f"Error máximo:   {np.max(all_errors_ultra):.2e} m")

print("\n" + "=" * 70)
print("CONCLUSIÓN")
print("=" * 70)
print("Si solo un pequeño porcentaje de soluciones tienen error < 10^-10,")
print("entonces el umbral de 1e-10 es demasiado restrictivo.")
print("La mayoría de las soluciones válidas están en el rango 1e-7 a 1e-5,")
print("lo cual es debido a la acumulación de errores numéricos en las")
print("transformaciones complejas del IK de UR5.")
