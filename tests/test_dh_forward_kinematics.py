"""
Script de prueba para cinemática directa con convención de Khalil & Kleinfinger.

Convención DH Modificada (Khalil & Kleinfinger):
Transformación: Rot(x, α) · Trans(x, d) · Rot(z, θ) · Trans(z, r)
Parámetros: [σ, α, d, θ, r]
"""

import numpy as np
import sys
sys.path.append('e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

from controller.controller_dataset_dh import (
    transformation_matrix_khalil,
    forward_kinematics_khalil,
    extract_pose_from_transform
)

# Ejemplo: Robot 3R planar
print("=" * 60)
print("PRUEBA: Robot 3R Planar - Convención Khalil & Kleinfinger")
print("=" * 60)

# Parámetros DH Khalil: [alpha, d, theta, r]
# Para un robot 3R planar simple:
dh_params_3r = np.array([
    [0,     0.3,    np.deg2rad(30),     0],     # Joint 1: r=0, d=0.3m, θ=30°
    [0,     0.25,   np.deg2rad(45),     0],     # Joint 2: r=0, d=0.25m, θ=45°
    [0,     0.2,    np.deg2rad(-30),    0]      # Joint 3: r=0, d=0.2m, θ=-30°
])

print("\nParámetros DH (Khalil & Kleinfinger):")
print("  [alpha, d, theta, r]")
for i, params in enumerate(dh_params_3r):
    print(f"  Joint {i+1}: α={np.rad2deg(params[0]):.1f}°, d={params[1]:.3f}m, θ={np.rad2deg(params[2]):.1f}°, r={params[3]:.3f}m")

# Calcular cinemática directa
T = forward_kinematics_khalil(dh_params_3r)

print("\nMatriz de transformación homogénea T:")
print(T)

# Extraer pose
pose = extract_pose_from_transform(T)
print("\nPose cartesiana [x, y, z, roll, pitch, yaw]:")
print(f"  Posición: x={pose[0]:.4f}, y={pose[1]:.4f}, z={pose[2]:.4f}")
print(f"  Orientación: roll={np.rad2deg(pose[3]):.2f}°, pitch={np.rad2deg(pose[4]):.2f}°, yaw={np.rad2deg(pose[5]):.2f}°")

print("\n" + "=" * 60)
print("PRUEBA: Robot SCARA 4DOF (3R1P)")
print("=" * 60)

# SCARA: 3 rotacionales + 1 prismática
dh_params_scara = np.array([
    [0,     0.3,    np.deg2rad(30),     0],     # Joint 1: Rot, d=0.3m
    [0,     0.25,   np.deg2rad(45),     0],     # Joint 2: Rot, d=0.25m  
    [0,     0,      np.deg2rad(60),     0],     # Joint 3: Rot
    [0,     0,      0,                  0.1]    # Joint 4: Pris, r=0.1m
])

print("\nParámetros DH:")
for i, params in enumerate(dh_params_scara):
    print(f"  Joint {i+1}: α={np.rad2deg(params[0]):.1f}°, d={params[1]:.3f}m, θ={np.rad2deg(params[2]):.1f}°, r={params[3]:.3f}m")

T_scara = forward_kinematics_khalil(dh_params_scara)
pose_scara = extract_pose_from_transform(T_scara)

print("\nPose cartesiana:")
print(f"  Posición: x={pose_scara[0]:.4f}, y={pose_scara[1]:.4f}, z={pose_scara[2]:.4f}")
print(f"  Orientación: roll={np.rad2deg(pose_scara[3]):.2f}°, pitch={np.rad2deg(pose_scara[4]):.2f}°, yaw={np.rad2deg(pose_scara[5]):.2f}°")

print("\n" + "=" * 60)
print("✓ Pruebas completadas exitosamente")
print("  Usando convención: Khalil & Kleinfinger (DH Modificada)")
print("  Transformación: Rot(x,α)·Trans(x,d)·Rot(z,θ)·Trans(z,r)")
print("=" * 60)
