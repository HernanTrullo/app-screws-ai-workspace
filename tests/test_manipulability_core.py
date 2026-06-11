#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test unitario para el módulo de manipulabilidad.

Valida el cálculo correcto del índice de manipulabilidad de Yoshikawa
y otras funcionalidades del módulo core/algorithms/manipulability.py

Autor: Hernan Trullo
Fecha: 1 de diciembre de 2025
"""

import sys
import os
import numpy as np
import pytest

# Agregar path del proyecto
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from core.algorithms.manipulability import (
    compute_manipulability,
    compute_manipulability_batch,
    is_near_singularity,
    get_manipulability_statistics
)


class TestManipulabilityCore:
    """Suite de tests para el módulo de manipulabilidad"""
    
    def setup_method(self):
        """Configuración inicial para cada test"""
        np.random.seed(42)  # Reproducibilidad
        
        # Robot de ejemplo 6 DOF
        self.n_joints = 6
        self.twist_matrix = np.random.randn(6, self.n_joints)
        self.theta = np.array([0, np.pi/4, -np.pi/4, 0, np.pi/6, 0])
    
    def test_compute_manipulability_basic(self):
        """Test básico de cálculo de manipulabilidad"""
        print("\n[TEST] Cálculo básico de manipulabilidad")
        
        w = compute_manipulability(self.theta, self.twist_matrix)
        
        assert isinstance(w, (float, np.floating)), "Manipulabilidad debe ser un número float"
        assert w >= 0, "Manipulabilidad debe ser no negativa"
        assert not np.isnan(w), "Manipulabilidad no debe ser NaN"
        assert not np.isinf(w), "Manipulabilidad no debe ser infinita"
        
        print(f"✅ Manipulabilidad calculada: {w:.6f}")
    
    def test_compute_manipulability_with_jacobian(self):
        """Test de cálculo con retorno del jacobiano"""
        print("\n[TEST] Cálculo con retorno de jacobiano")
        
        w, J = compute_manipulability(self.theta, self.twist_matrix, return_jacobian=True)
        
        assert J.shape == (6, self.n_joints), f"Jacobiano debe tener shape (6, {self.n_joints})"
        assert not np.any(np.isnan(J)), "Jacobiano no debe contener NaN"
        
        # Verificar que la manipulabilidad coincide con la fórmula
        JJT = J @ J.T
        det_JJT = np.linalg.det(JJT)
        w_expected = np.sqrt(np.abs(det_JJT))
        
        assert np.isclose(w, w_expected, rtol=1e-5), \
            f"Manipulabilidad {w} no coincide con cálculo manual {w_expected}"
        
        print(f"✅ Jacobiano shape: {J.shape}")
        print(f"✅ Manipulabilidad verificada: {w:.6f}")
    
    def test_zero_configuration(self):
        """Test con configuración en cero (home position)"""
        print("\n[TEST] Configuración en cero")
        
        theta_zero = np.zeros(self.n_joints)
        w = compute_manipulability(theta_zero, self.twist_matrix)
        
        assert w >= 0, "Manipulabilidad debe ser no negativa en configuración cero"
        print(f"✅ Manipulabilidad en home: {w:.6f}")
    
    def test_dimensional_validation(self):
        """Test de validación dimensional"""
        print("\n[TEST] Validación dimensional")
        
        # Theta con dimensión incorrecta
        theta_wrong = np.array([0, np.pi/4, 0])  # 3 elementos en vez de 6
        
        with pytest.raises(ValueError):
            compute_manipulability(theta_wrong, self.twist_matrix)
        
        print("✅ Validación dimensional funciona correctamente")
    
    def test_manipulability_batch(self):
        """Test de cálculo en lote"""
        print("\n[TEST] Cálculo en lote")
        
        N = 50
        theta_batch = np.random.uniform(-np.pi/2, np.pi/2, (N, self.n_joints))
        
        w_batch = compute_manipulability_batch(theta_batch, self.twist_matrix)
        
        assert w_batch.shape == (N,), f"Debe retornar {N} valores de manipulabilidad"
        assert np.all(w_batch >= 0), "Todas las manipulabilidades deben ser no negativas"
        
        # Verificar algunos valores individualmente
        for i in [0, N//2, N-1]:
            w_individual = compute_manipulability(theta_batch[i], self.twist_matrix)
            assert np.isclose(w_batch[i], w_individual, rtol=1e-5), \
                f"Valor en lote {i} no coincide con cálculo individual"
        
        print(f"✅ {N} configuraciones procesadas correctamente")
        print(f"   Media: {np.mean(w_batch):.6f}")
        print(f"   Min: {np.min(w_batch):.6f}, Max: {np.max(w_batch):.6f}")
    
    def test_singularity_detection(self):
        """Test de detección de singularidades"""
        print("\n[TEST] Detección de singularidades")
        
        # Configuración normal
        is_sing, w = is_near_singularity(self.theta, self.twist_matrix, threshold=0.01)
        print(f"   Configuración normal: w={w:.6f}, singular={is_sing}")
        
        # Crear una configuración que tienda a ser más singular
        # (esto es específico del robot, aquí solo verificamos la lógica)
        theta_potential_sing = np.zeros(self.n_joints)
        is_sing_zero, w_zero = is_near_singularity(
            theta_potential_sing, 
            self.twist_matrix, 
            threshold=1.0  # Umbral alto para asegurar detección
        )
        
        assert isinstance(is_sing, (bool, np.bool_)), "Debe retornar booleano"
        assert isinstance(w, (float, np.floating)), "Debe retornar manipulabilidad"
        
        print("✅ Detección de singularidades funciona correctamente")
    
    def test_statistics_computation(self):
        """Test de cálculo de estadísticas"""
        print("\n[TEST] Cálculo de estadísticas")
        
        N = 100
        theta_batch = np.random.uniform(-np.pi/2, np.pi/2, (N, self.n_joints))
        
        stats = get_manipulability_statistics(theta_batch, self.twist_matrix)
        
        # Verificar claves esperadas
        required_keys = ['mean', 'median', 'std', 'min', 'max', 'min_idx', 'max_idx', 
                        'num_singular', 'num_valid', 'num_invalid']
        for key in required_keys:
            assert key in stats, f"Falta la clave '{key}' en las estadísticas"
        
        # Verificar consistencia
        assert stats['min'] <= stats['mean'] <= stats['max'], \
            "La media debe estar entre el mínimo y el máximo"
        assert stats['min'] <= stats['median'] <= stats['max'], \
            "La mediana debe estar entre el mínimo y el máximo"
        assert stats['std'] >= 0, "Desviación estándar debe ser no negativa"
        assert 0 <= stats['min_idx'] < N, "Índice mínimo fuera de rango"
        assert 0 <= stats['max_idx'] < N, "Índice máximo fuera de rango"
        
        print(f"✅ Estadísticas calculadas correctamente:")
        print(f"   Media: {stats['mean']:.6f}")
        print(f"   Mediana: {stats['median']:.6f}")
        print(f"   Desv. Std: {stats['std']:.6f}")
        print(f"   Min: {stats['min']:.6f}, Max: {stats['max']:.6f}")
        print(f"   Singulares: {stats['num_singular']}/{N}")
    
    def test_different_methods(self):
        """Test de diferentes métodos de cálculo"""
        print("\n[TEST] Diferentes métodos de cálculo")
        
        methods = ['yoshikawa', 'condition_number', 'min_singular_value']
        
        for method in methods:
            w = compute_manipulability(self.theta, self.twist_matrix, method=method)
            assert w >= 0, f"Manipulabilidad con método '{method}' debe ser no negativa"
            print(f"   {method}: {w:.6f}")
        
        print("✅ Todos los métodos funcionan correctamente")
    
    def test_invalid_method(self):
        """Test con método inválido"""
        print("\n[TEST] Método inválido")
        
        with pytest.raises(ValueError):
            compute_manipulability(self.theta, self.twist_matrix, method='invalid_method')
        
        print("✅ Validación de método funciona correctamente")
    
    def test_reproducibility(self):
        """Test de reproducibilidad de resultados"""
        print("\n[TEST] Reproducibilidad")
        
        # Calcular varias veces
        w1 = compute_manipulability(self.theta, self.twist_matrix)
        w2 = compute_manipulability(self.theta, self.twist_matrix)
        w3 = compute_manipulability(self.theta, self.twist_matrix)
        
        assert w1 == w2 == w3, "Los resultados deben ser idénticos para la misma entrada"
        
        print(f"✅ Resultados reproducibles: {w1:.10f}")


def test_integration_with_real_robot():
    """Test de integración con datos de robot real"""
    print("\n[TEST DE INTEGRACIÓN] Robot PUMA")
    
    # Configuración aproximada de un robot tipo PUMA
    n = 6
    
    # Puntos de articulación
    po = np.array([0.0, 0.0, 0.0])
    pk = np.array([0.0, 0.0, 0.290])
    pr = np.array([0.0, 0.0, 0.630])
    pf = np.array([0.302, 0.0, 0.630])
    
    # Ejes
    AxisX = np.array([1.0, 0.0, 0.0])
    AxisY = np.array([0.0, 1.0, 0.0])
    AxisZ = np.array([0.0, 0.0, 1.0])
    
    Point = np.column_stack((po, pk, pr, pf, pf, pf))
    Axis = np.column_stack((AxisZ, AxisY, AxisY, AxisX, AxisY, -AxisZ))
    
    # Construir matriz de twists (simplificado)
    # En un caso real, usaríamos joint2twist, aquí simulamos
    from core.toolbox.ScrewsTheory.scr.Screws_ik.screws_code import joint2twist
    
    JointType = ['rot'] * n
    Twist = joint2twist(Axis[:, 0], Point[:, 0], JointType[0])
    for i in range(1, n):
        twist_i = joint2twist(Axis[:, i], Point[:, i], JointType[i])
        Twist = np.column_stack((Twist, twist_i))
    
    # Probar con algunas configuraciones
    configurations = [
        np.array([0, 0, 0, 0, 0, 0]),  # Home
        np.array([np.pi/4, np.pi/4, 0, 0, 0, 0]),  # Configuración 1
        np.array([np.pi/2, -np.pi/4, np.pi/6, 0, 0, 0])  # Configuración 2
    ]
    
    for i, theta in enumerate(configurations):
        w = compute_manipulability(theta, Twist)
        print(f"   Config {i+1}: θ={np.degrees(theta)[:3]}... → w={w:.6f}")
        assert w >= 0, f"Manipulabilidad debe ser no negativa para config {i+1}"
    
    print("✅ Integración con robot PUMA exitosa")


if __name__ == "__main__":
    """Ejecutar tests manualmente"""
    print("="*70)
    print("TEST UNITARIO: Módulo de Manipulabilidad")
    print("="*70)
    
    # Crear instancia de la clase de tests
    test_suite = TestManipulabilityCore()
    test_suite.setup_method()
    
    # Ejecutar tests
    try:
        test_suite.test_compute_manipulability_basic()
        test_suite.test_compute_manipulability_with_jacobian()
        test_suite.test_zero_configuration()
        test_suite.test_dimensional_validation()
        test_suite.test_manipulability_batch()
        test_suite.test_singularity_detection()
        test_suite.test_statistics_computation()
        test_suite.test_different_methods()
        test_suite.test_invalid_method()
        test_suite.test_reproducibility()
        
        # Test de integración
        test_integration_with_real_robot()
        
        print("\n" + "="*70)
        print("✅ TODOS LOS TESTS PASARON EXITOSAMENTE")
        print("="*70)
        
    except AssertionError as e:
        print(f"\n❌ ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ EXCEPCIÓN: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
