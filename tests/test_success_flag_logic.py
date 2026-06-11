"""
Test de la lógica mejorada del success flag.

Verifica que el refinamiento marca como exitosas las predicciones
con error < 0.01 mm, independientemente del flag de scipy.
"""
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from core.toolbox.IA.src.predictor import create_predictor
from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5_4DOF
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from data.entrenamientos.ENDO.mgd_endo import MGD_ENDO_full
from data.entrenamientos.R700.mgd_r700 import MGD_R700

print("\n" + "="*70)
print("TEST LÓGICA SUCCESS FLAG")
print("="*70)
print("\nObjetivo: Verificar que success=True cuando error < 0.01 mm")
print("="*70)

robots_config = {
    'R700': {
        'mgd': MGD_R700,
        'poses': [
            [0.3, 0.3, 0.5],
            [0.4, 0.2, 0.6],
            [0.35, 0.35, 0.55]
        ]
    },
    'PUMA': {
        'mgd': MGD_PUMA,
        'poses': [
            [0.3, 0.3, 0.5],
            [0.4, 0.2, 0.6],
            [0.35, 0.35, 0.55]
        ]
    },
    'ENDO': {
        'mgd': MGD_ENDO_full,
        'poses': [
            [0.1, 0.1, 0.2, 0.0, 0.0, 0.0],
            [0.15, 0.1, 0.25, 0.1, 0.0, 0.0],
            [0.12, 0.12, 0.22, 0.0, 0.1, 0.0]
        ]
    },
    'UR5': {
        'mgd': MGD_UR5_4DOF,
        'poses': [
            [0.3, 0.2, 0.5, 0.0, 0.0, 0.0],
            [0.4, 0.3, 0.6, 0.1, 0.1, 0.0],
            [0.35, 0.25, 0.55, 0.0, 0.1, 0.0]
        ]
    }
}

total_tests = 0
total_success = 0
total_low_error = 0

for robot_name, config in robots_config.items():
    print(f"\n{'='*70}")
    print(f"Robot: {robot_name}")
    print(f"{'='*70}")
    
    predictor = create_predictor(robot_name, config['mgd'], use_refinement=True)
    
    for i, pose in enumerate(config['poses'], 1):
        result = predictor.predict(np.array(pose), return_metrics=True)
        
        error = result['error_final_mm']
        success = result['success']
        
        total_tests += 1
        if success:
            total_success += 1
        if error < 0.01:
            total_low_error += 1
        
        # Verificar coherencia: si error < 0.01 mm, success debe ser True
        is_coherent = (error < 0.01) == success
        status = "✓ COHERENTE" if is_coherent else "✗ INCOHERENTE"
        
        print(f"\n  Test {i}:")
        print(f"    Error: {error:.6f} mm")
        print(f"    Success: {success}")
        print(f"    {status}")
        
        if not is_coherent:
            print(f"    ⚠ PROBLEMA: error={error:.6f}, success={success}")

# Resumen
print("\n" + "="*70)
print("RESUMEN")
print("="*70)
print(f"Total de tests: {total_tests}")
print(f"Tests con error < 0.01 mm: {total_low_error}")
print(f"Tests con success=True: {total_success}")
print(f"Coherencia: {total_low_error}/{total_success}")

if total_low_error == total_success:
    print("\n✓✓✓ LÓGICA SUCCESS FLAG CORRECTA ✓✓✓")
    print("\nTodos los tests con error < 0.01 mm tienen success=True")
    print("El refinamiento funciona como se espera.")
else:
    print("\n✗✗✗ PROBLEMA CON LÓGICA SUCCESS FLAG ✗✗✗")
    print(f"\nDiscrepancia: {abs(total_low_error - total_success)} tests")
    print("Revisar lógica en controller_ia_refiner.py")
