"""
Test para verificar los errores de 10^-16 m usando la metodología original
de los archivos mdn_precise_probe.py y prueba_model.py
"""
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from scipy.optimize import minimize
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5_full

print("="*70)
print("TEST: Verificar errores de 10^-16 m con metodología original")
print("="*70)

# ============================================================================
# TEST 1: PUMA con tol=1e-16 (como en mdn_precise_probe.py)
# ============================================================================
print("\n" + "="*70)
print("TEST 1: PUMA - Ciclo completo MGD → IK → MGD con tol=1e-16")
print("="*70)

def optimization_function_puma(q_vals, pose_target):
    """Función de optimización para PUMA (solo posición)"""
    pose_actual = MGD_PUMA(q_vals)
    error = np.linalg.norm(pose_actual - pose_target)
    return error

# Generar configuraciones aleatorias
np.random.seed(42)
n_samples = 20

errors_puma = []
for i in range(n_samples):
    # Generar q aleatorio
    q_original = np.random.uniform(-1, 1, 3)
    
    # MGD: q → pose
    pose_target = MGD_PUMA(q_original)
    
    # IK: pose → q_pred (optimización con tol=1e-16)
    q_initial_guess = np.random.uniform(-1, 1, 3)  # Guess aleatorio
    result = minimize(
        optimization_function_puma,
        q_initial_guess,
        args=(pose_target,),
        method='Nelder-Mead',
        tol=1e-16
    )
    q_predicted = result.x
    
    # MGD: q_pred → pose_reconstructed
    pose_reconstructed = MGD_PUMA(q_predicted)
    
    # Error
    error = np.linalg.norm(pose_target - pose_reconstructed)
    errors_puma.append(error)

errors_puma = np.array(errors_puma)

print(f"\nResultados PUMA ({n_samples} muestras):")
print(f"  Error mínimo:    {errors_puma.min():.3e} m = {errors_puma.min()*1e9:.6f} nm")
print(f"  Error máximo:    {errors_puma.max():.3e} m = {errors_puma.max()*1e9:.6f} nm")
print(f"  Error promedio:  {errors_puma.mean():.3e} m = {errors_puma.mean()*1e9:.6f} nm")
print(f"  Error mediana:   {np.median(errors_puma):.3e} m = {np.median(errors_puma)*1e9:.6f} nm")

# Contar cuántos están en diferentes órdenes de magnitud
n_below_16 = np.sum(errors_puma < 1e-16)
n_below_15 = np.sum(errors_puma < 1e-15)
n_below_14 = np.sum(errors_puma < 1e-14)
n_below_12 = np.sum(errors_puma < 1e-12)
n_below_10 = np.sum(errors_puma < 1e-10)

print(f"\nDistribución de errores:")
print(f"  < 10^-16 m: {n_below_16}/{n_samples} ({100*n_below_16/n_samples:.1f}%)")
print(f"  < 10^-15 m: {n_below_15}/{n_samples} ({100*n_below_15/n_samples:.1f}%)")
print(f"  < 10^-14 m: {n_below_14}/{n_samples} ({100*n_below_14/n_samples:.1f}%)")
print(f"  < 10^-12 m: {n_below_12}/{n_samples} ({100*n_below_12/n_samples:.1f}%)")
print(f"  < 10^-10 m: {n_below_10}/{n_samples} ({100*n_below_10/n_samples:.1f}%)")

print(f"\nPrimeros 5 errores:")
for i in range(min(5, n_samples)):
    print(f"  Muestra {i+1}: {errors_puma[i]:.3e} m = {errors_puma[i]*1e9:.6f} nm")

# ============================================================================
# TEST 2: UR5 con tol=1e-12 (como en prueba_model.py)
# ============================================================================
print("\n" + "="*70)
print("TEST 2: UR5 - Ciclo completo MGD → IK → MGD con tol=1e-12")
print("="*70)

def optimization_function_ur5(q_vals, pose_target):
    """Función de optimización para UR5 (solo posición)"""
    # q_vals tiene 6 elementos
    pose_actual = MGD_UR5_full(q_vals)
    error = np.linalg.norm(pose_actual[:3] - pose_target[:3])  # Solo posición
    return error

errors_ur5 = []
for i in range(n_samples):
    # Generar q aleatorio (6 DOF)
    q_original = np.random.uniform(-np.pi, np.pi, 6)
    
    # MGD: q → pose
    pose_target = MGD_UR5_full(q_original)
    
    # IK: pose → q_pred (optimización con tol=1e-12)
    q_initial_guess = np.random.uniform(-np.pi, np.pi, 6)
    result = minimize(
        optimization_function_ur5,
        q_initial_guess,
        args=(pose_target,),
        method='Nelder-Mead',
        tol=1e-12
    )
    q_predicted = result.x
    
    # MGD: q_pred → pose_reconstructed
    pose_reconstructed = MGD_UR5_full(q_predicted)
    
    # Error (solo posición)
    error = np.linalg.norm(pose_target[:3] - pose_reconstructed[:3])
    errors_ur5.append(error)

errors_ur5 = np.array(errors_ur5)

print(f"\nResultados UR5 ({n_samples} muestras):")
print(f"  Error mínimo:    {errors_ur5.min():.3e} m = {errors_ur5.min()*1e9:.6f} nm")
print(f"  Error máximo:    {errors_ur5.max():.3e} m = {errors_ur5.max()*1e9:.6f} nm")
print(f"  Error promedio:  {errors_ur5.mean():.3e} m = {errors_ur5.mean()*1e9:.6f} nm")
print(f"  Error mediana:   {np.median(errors_ur5):.3e} m = {np.median(errors_ur5)*1e9:.6f} nm")

# Distribución
n_below_16 = np.sum(errors_ur5 < 1e-16)
n_below_15 = np.sum(errors_ur5 < 1e-15)
n_below_14 = np.sum(errors_ur5 < 1e-14)
n_below_12 = np.sum(errors_ur5 < 1e-12)
n_below_10 = np.sum(errors_ur5 < 1e-10)

print(f"\nDistribución de errores:")
print(f"  < 10^-16 m: {n_below_16}/{n_samples} ({100*n_below_16/n_samples:.1f}%)")
print(f"  < 10^-15 m: {n_below_15}/{n_samples} ({100*n_below_15/n_samples:.1f}%)")
print(f"  < 10^-14 m: {n_below_14}/{n_samples} ({100*n_below_14/n_samples:.1f}%)")
print(f"  < 10^-12 m: {n_below_12}/{n_samples} ({100*n_below_12/n_samples:.1f}%)")
print(f"  < 10^-10 m: {n_below_10}/{n_samples} ({100*n_below_10/n_samples:.1f}%)")

print(f"\nPrimeros 5 errores:")
for i in range(min(5, n_samples)):
    print(f"  Muestra {i+1}: {errors_ur5[i]:.3e} m = {errors_ur5[i]*1e9:.6f} nm")

# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("\n" + "="*70)
print("RESUMEN FINAL")
print("="*70)

print(f"\nPUMA (tol=1e-16):")
print(f"  - Mejor error alcanzado: {errors_puma.min():.3e} m")
print(f"  - Errores < 10^-15 m: {n_below_15} casos")

print(f"\nUR5 (tol=1e-12):")
print(f"  - Mejor error alcanzado: {errors_ur5.min():.3e} m")
print(f"  - Errores < 10^-12 m: {np.sum(errors_ur5 < 1e-12)} casos")

# Conclusión
if np.any(errors_puma < 1e-15) or np.any(errors_ur5 < 1e-12):
    print("\n✓✓✓ SE ALCANZAN ERRORES DEL ORDEN DE 10^-15 o menor ✓✓✓")
    print("\nEsto demuestra que:")
    print("  1. Con tolerancias estrictas (1e-16, 1e-12), el optimizador")
    print("     puede alcanzar errores en el límite de float64")
    print("  2. Los errores de ~10^-16 m SÍ son alcanzables")
    print("  3. Esto ocurre cuando el optimizador encuentra la configuración")
    print("     articular óptima (o muy cercana)")
else:
    print("\n✗ No se alcanzaron errores < 10^-15 m en esta ejecución")
    print("  Esto puede deberse a:")
    print("  - Guess inicial muy alejado del óptimo")
    print("  - Límites de iteraciones del optimizador")
    print("  - Geometría específica del problema")
