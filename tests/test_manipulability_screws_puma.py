#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test de validación para el análisis de manipulabilidad del robot PUMA.

Valida que el archivo .mat generado contenga la estructura correcta y
que los datos calculados sean consistentes.

Autor: Hernan Trullo
Fecha: 1 de diciembre de 2025
"""

import sys
import os
import numpy as np
from scipy.io import loadmat

# Agregar path del proyecto
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)


def test_puma_manipulability_results():
    """Test de validación del archivo de resultados de manipulabilidad PUMA"""
    
    print("="*70)
    print("TEST: Validación de Resultados de Manipulabilidad - PUMA")
    print("="*70)
    
    # Ruta del archivo
    mat_file = os.path.join(project_root, "data", "Screws_ik_version_final",
                           "tornillos_data_probe", "puma", "resultados_manipulabilidad.mat")
    
    # Verificar que el archivo existe
    print(f"\n[1] Verificando existencia del archivo...")
    assert os.path.exists(mat_file), f"Archivo no encontrado: {mat_file}"
    print(f"✅ Archivo encontrado: {os.path.basename(mat_file)}")
    
    # Cargar datos
    print(f"\n[2] Cargando datos del archivo .mat...")
    data = loadmat(mat_file)
    print(f"✅ Archivo cargado correctamente")
    
    # Verificar claves esperadas
    print(f"\n[3] Verificando estructura de datos...")
    required_keys = [
        'theta_all',
        'manipulability_all',
        'errors_all',
        'poses_target',
        'best_manipulability_idx',
        'num_valid_solutions',
        'ik_times',
        'num_samples',
        'num_solutions_per_pose',
        'Twist',
        'Hst0'
    ]
    
    for key in required_keys:
        assert key in data, f"Falta la clave '{key}' en el archivo .mat"
        print(f"   ✓ {key}")
    
    print(f"✅ Todas las claves requeridas están presentes")
    
    # Verificar dimensiones
    print(f"\n[4] Verificando dimensiones de los datos...")
    
    theta_all = data['theta_all']
    manipulability_all = data['manipulability_all']
    errors_all = data['errors_all']
    poses_target = data['poses_target']
    best_idx = data['best_manipulability_idx']
    num_valid = data['num_valid_solutions']
    ik_times = data['ik_times']
    
    num_samples = int(data['num_samples'][0, 0])
    num_solutions = int(data['num_solutions_per_pose'][0, 0])
    
    print(f"   Num samples: {num_samples}")
    print(f"   Num solutions per pose: {num_solutions}")
    
    # Verificar shapes
    assert theta_all.shape == (num_samples, num_solutions, 6), \
        f"theta_all shape incorrecto: {theta_all.shape}, esperado: ({num_samples}, {num_solutions}, 6)"
    print(f"   ✓ theta_all: {theta_all.shape}")
    
    assert manipulability_all.shape == (num_samples, num_solutions), \
        f"manipulability_all shape incorrecto: {manipulability_all.shape}"
    print(f"   ✓ manipulability_all: {manipulability_all.shape}")
    
    assert errors_all.shape == (num_samples, num_solutions), \
        f"errors_all shape incorrecto: {errors_all.shape}"
    print(f"   ✓ errors_all: {errors_all.shape}")
    
    assert poses_target.shape == (num_samples, 6), \
        f"poses_target shape incorrecto: {poses_target.shape}"
    print(f"   ✓ poses_target: {poses_target.shape}")
    
    # best_idx puede ser (num_samples,) o (1, num_samples) o (num_samples, 1)
    assert best_idx.size == num_samples, \
        f"best_manipulability_idx debe tener {num_samples} elementos, tiene {best_idx.size}"
    print(f"   ✓ best_manipulability_idx: {best_idx.shape}")
    
    print(f"✅ Dimensiones correctas")
    
    # Verificar rangos de valores
    print(f"\n[5] Verificando rangos de valores...")
    
    # Manipulabilidad debe ser no negativa
    valid_manip = manipulability_all[~np.isnan(manipulability_all)]
    assert np.all(valid_manip >= 0), "Manipulabilidad debe ser no negativa"
    print(f"   ✓ Manipulabilidad no negativa")
    print(f"     Rango: [{np.min(valid_manip):.6f}, {np.max(valid_manip):.6f}]")
    
    # Errores deben ser pequeños (soluciones válidas)
    valid_errors = errors_all[~np.isnan(errors_all)]
    assert np.all(valid_errors < 1e-3), "Todos los errores deben ser < 1e-3 m"
    print(f"   ✓ Errores cartesianos válidos (< 1e-3 m)")
    print(f"     Error promedio: {np.mean(valid_errors):.2e} m")
    print(f"     Error máximo: {np.max(valid_errors):.2e} m")
    
    # Tiempos deben ser positivos
    valid_times = ik_times[~np.isnan(ik_times)]
    assert np.all(valid_times > 0), "Tiempos deben ser positivos"
    print(f"   ✓ Tiempos de cómputo positivos")
    print(f"     Tiempo promedio: {np.mean(valid_times)*1000:.3f} ms")
    
    print(f"✅ Rangos de valores correctos")
    
    # Verificar consistencia de índices
    print(f"\n[6] Verificando consistencia de índices...")
    
    best_idx_flat = best_idx.flatten()
    assert np.all(best_idx_flat >= 0) and np.all(best_idx_flat < num_solutions), \
        f"Índices fuera de rango: [{np.min(best_idx_flat)}, {np.max(best_idx_flat)}]"
    print(f"   ✓ Índices de mejor manipulabilidad en rango válido [0, {num_solutions-1}]")
    
    # Verificar que el índice apunta realmente a la mejor manipulabilidad
    for i in range(min(10, num_samples)):  # Verificar primeras 10 muestras
        idx_best = int(best_idx_flat[i])
        manip_at_idx = manipulability_all[i, idx_best]
        max_manip = np.nanmax(manipulability_all[i, :])
        
        # Permitir pequeña diferencia por redondeo
        assert np.isclose(manip_at_idx, max_manip, rtol=1e-10), \
            f"Muestra {i}: índice {idx_best} no apunta a máxima manipulabilidad"
    
    print(f"   ✓ Índices apuntan correctamente a mejor manipulabilidad")
    print(f"✅ Consistencia de índices verificada")
    
    # Verificar configuración del robot
    print(f"\n[7] Verificando configuración del robot...")
    
    Twist = data['Twist']
    Hst0 = data['Hst0']
    
    assert Twist.shape == (6, 6), f"Twist shape incorrecto: {Twist.shape}"
    print(f"   ✓ Twist matrix: {Twist.shape}")
    
    assert Hst0.shape == (4, 4), f"Hst0 shape incorrecto: {Hst0.shape}"
    print(f"   ✓ Hst0 matrix: {Hst0.shape}")
    
    # Verificar que Hst0 es una matriz de transformación homogénea válida
    assert np.isclose(Hst0[3, 0], 0) and np.isclose(Hst0[3, 1], 0) and \
           np.isclose(Hst0[3, 2], 0) and np.isclose(Hst0[3, 3], 1), \
           "Última fila de Hst0 debe ser [0, 0, 0, 1]"
    print(f"   ✓ Hst0 es una matriz homogénea válida")
    
    print(f"✅ Configuración del robot correcta")
    
    # Estadísticas generales
    print(f"\n[8] Estadísticas generales...")
    
    num_valid_total = np.sum(~np.isnan(manipulability_all))
    num_singular = np.sum(valid_manip < 0.01)
    
    print(f"   Total de soluciones válidas: {num_valid_total}/{num_samples * num_solutions}")
    print(f"   Soluciones cerca de singularidad (w < 0.01): {num_singular} ({num_singular/num_valid_total*100:.2f}%)")
    print(f"   Manipulabilidad media: {np.mean(valid_manip):.6f}")
    print(f"   Manipulabilidad mediana: {np.median(valid_manip):.6f}")
    print(f"   Manipulabilidad std: {np.std(valid_manip):.6f}")
    
    # Verificar distribución de soluciones válidas por configuración
    num_valid_per_config = num_valid.flatten()
    print(f"\n   Soluciones válidas por configuración:")
    print(f"     Media: {np.mean(num_valid_per_config):.2f}")
    print(f"     Mínimo: {np.min(num_valid_per_config)}")
    print(f"     Máximo: {np.max(num_valid_per_config)}")
    
    configs_without_solutions = np.sum(num_valid_per_config == 0)
    print(f"     Configuraciones sin soluciones: {configs_without_solutions}")
    
    print(f"✅ Estadísticas calculadas")
    
    print("\n" + "="*70)
    print("✅ TODOS LOS TESTS DE VALIDACIÓN PASARON")
    print("="*70)
    
    return True


if __name__ == "__main__":
    try:
        test_puma_manipulability_results()
        print("\n🎉 Validación exitosa del archivo de manipulabilidad PUMA")
        sys.exit(0)
    except AssertionError as e:
        print(f"\n❌ ERROR DE VALIDACIÓN: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR INESPERADO: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
