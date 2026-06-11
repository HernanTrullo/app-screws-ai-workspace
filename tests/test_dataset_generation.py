"""
Script de prueba para generación de datasets con convención Khalil & Kleinfinger.
Prueba la función completa de generación incluyendo parseo y generación aleatoria.
"""

import numpy as np
import sys
sys.path.append('e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

from controller.controller_dataset_dh import (
    generate_dataset_dh_standard,
    save_dataset,
    generate_recommended_filename
)

print("=" * 70)
print("PRUEBA: Generación de Dataset - Robot 3R Planar")
print("=" * 70)

# Configuración 1: Robot 3R con theta simbólicos (variables de articulación)
dh_params_3r = {
    'sigma': {0: 0, 1: 0, 2: 0},  # 3 rotacionales
    'alpha': {0: 0, 1: 0, 2: 0},  # Todos en el plano (alpha=0)
    'd': {0: 0.3, 1: 0.25, 2: 0.2},  # Longitudes fijas en X
    'theta': {0: 'th1', 1: 'th2', 2: 'th3'},  # Variables (simbólicas)
    'r': {0: 0, 1: 0, 2: 0}  # Sin traslación en Z
}

print("\nConfiguración del robot:")
print("  Tipo: 3R Planar (3 rotacionales)")
print("  Parámetros DH:")
for i in range(3):
    print(f"    Joint {i+1}: σ={dh_params_3r['sigma'][i]}, α={dh_params_3r['alpha'][i]}°, "
          f"d={dh_params_3r['d'][i]}m, θ={dh_params_3r['theta'][i]}, r={dh_params_3r['r'][i]}m")

print("\n  Variables simbólicas detectadas: th1, th2, th3")
print("  Rango de variación: -180° a 180° (-π a π rad)")

# Generar dataset pequeño
print("\nGenerando dataset (100 muestras)...")
num_samples = 100

def progress_callback(progress, current, total):
    if current % 20 == 0 or current == total:
        print(f"  Progreso: {current}/{total} ({progress:.1f}%)")

X, Y = generate_dataset_dh_standard(dh_params_3r, num_samples=num_samples, progress_callback=progress_callback)

print(f"\n✓ Dataset generado exitosamente")
print(f"  Shape X (cartesiano): {X.shape} → [samples, [x, y, z, roll, pitch, yaw]]")
print(f"  Shape Y (articular): {Y.shape} → [samples, [q1, q2, q3]]")

# Mostrar estadísticas
print("\nEstadísticas del dataset:")
print("  Espacio Cartesiano (X):")
print(f"    x: min={X[:, 0].min():.4f}, max={X[:, 0].max():.4f}, mean={X[:, 0].mean():.4f}")
print(f"    y: min={X[:, 1].min():.4f}, max={X[:, 1].max():.4f}, mean={X[:, 1].mean():.4f}")
print(f"    z: min={X[:, 2].min():.4f}, max={X[:, 2].max():.4f}, mean={X[:, 2].mean():.4f}")
print(f"    yaw: min={np.rad2deg(X[:, 5]).min():.2f}°, max={np.rad2deg(X[:, 5]).max():.2f}°")

print("\n  Espacio Articular (Y):")
for i in range(Y.shape[1]):
    print(f"    q{i+1}: min={np.rad2deg(Y[:, i]).min():.2f}°, max={np.rad2deg(Y[:, i]).max():.2f}°, "
          f"mean={np.rad2deg(Y[:, i]).mean():.2f}°")

# Mostrar algunas muestras
print("\nPrimeras 5 muestras:")
print("  [q1, q2, q3] (grados) → [x, y, z, yaw] (metros, grados)")
for i in range(min(5, num_samples)):
    q_deg = np.rad2deg(Y[i])
    print(f"  [{q_deg[0]:6.1f}°, {q_deg[1]:6.1f}°, {q_deg[2]:6.1f}°] → "
          f"[{X[i, 0]:6.3f}, {X[i, 1]:6.3f}, {X[i, 2]:6.3f}, {np.rad2deg(X[i, 5]):6.1f}°]")

print("\n" + "=" * 70)
print("PRUEBA: Robot SCARA 4DOF (3R1P)")
print("=" * 70)

# Configuración 2: SCARA con 3 rotacionales + 1 prismática
dh_params_scara = {
    'sigma': {0: 0, 1: 0, 2: 0, 3: 1},  # 3R + 1P
    'alpha': {0: 0, 1: 0, 2: 0, 3: 0},
    'd': {0: 0.3, 1: 0.25, 2: 0, 3: 'D4'},  # D4 es variable (prismática)
    'theta': {0: 'th1', 1: 'th2', 2: 'th3', 3: 0},  # th1,th2,th3 variables
    'r': {0: 0, 1: 0, 2: 0, 3: 0}
}

print("\nConfiguración del robot:")
print("  Tipo: SCARA 4DOF (3R1P)")
print("  Parámetros DH:")
for i in range(4):
    print(f"    Joint {i+1}: σ={dh_params_scara['sigma'][i]}, α={dh_params_scara['alpha'][i]}°, "
          f"d={dh_params_scara['d'][i]}, θ={dh_params_scara['theta'][i]}, r={dh_params_scara['r'][i]}")

print("\n  Variables simbólicas: th1, th2, th3 (rotacionales), D4 (prismática)")
print("  Rangos: θ ∈ [-180°, 180°], d ∈ [0, 500mm]")

print("\nGenerando dataset (100 muestras)...")
X_scara, Y_scara = generate_dataset_dh_standard(dh_params_scara, num_samples=100, progress_callback=progress_callback)

print(f"\n✓ Dataset SCARA generado")
print(f"  Shape: X={X_scara.shape}, Y={Y_scara.shape}")

print("\nEstadísticas:")
print("  Espacio Articular:")
print(f"    q1 (rot): {np.rad2deg(Y_scara[:, 0]).min():.1f}° a {np.rad2deg(Y_scara[:, 0]).max():.1f}°")
print(f"    q2 (rot): {np.rad2deg(Y_scara[:, 1]).min():.1f}° a {np.rad2deg(Y_scara[:, 1]).max():.1f}°")
print(f"    q3 (rot): {np.rad2deg(Y_scara[:, 2]).min():.1f}° a {np.rad2deg(Y_scara[:, 2]).max():.1f}°")
print(f"    q4 (pris): {Y_scara[:, 3].min():.4f}m a {Y_scara[:, 3].max():.4f}m")

print("\n  Espacio Cartesiano:")
print(f"    Alcance x: [{X_scara[:, 0].min():.3f}, {X_scara[:, 0].max():.3f}] m")
print(f"    Alcance y: [{X_scara[:, 1].min():.3f}, {X_scara[:, 1].max():.3f}] m")
print(f"    Alcance z: [{X_scara[:, 2].min():.3f}, {X_scara[:, 2].max():.3f}] m")

# Nombre recomendado
filename_3r = generate_recommended_filename(dh_params_3r)
filename_scara = generate_recommended_filename(dh_params_scara)

print("\n" + "=" * 70)
print("Nombres de archivo recomendados:")
print(f"  3R:    {filename_3r}")
print(f"  SCARA: {filename_scara}")

print("\n" + "=" * 70)
print("✓ Todas las pruebas completadas exitosamente")
print("  Convención: Khalil & Kleinfinger (DH Modificada)")
print("  Parámetros: [σ, α, d, θ, r]")
print("  Transformación: Rot(x,α)·Trans(x,d)·Rot(z,θ)·Trans(z,r)")
print("=" * 70)
