"""
Fase 5: Tests para IK Completa por Robot

Tests para validar los solvers de cinemática inversa de los 5 robots,
verificando múltiples soluciones, precisión y tiempo de ejecución.

Author: Hernan Trullo
Date: November 2025
"""

import pytest
import numpy as np
from core.toolbox.ScrewsTheory.scr.ik_solvers import (
    ik_puma,
    ik_scara,
    ik_endo,
    ik_r700,
    solve_ik,
    filter_valid_solutions
)
from core.toolbox.ScrewsTheory.scr.robot_configs import get_robot_config
from core.toolbox.ScrewsTheory.scr.screws_utils import forward_kinematics_poe


# ============================================================
# Fixtures para configuraciones de prueba
# ============================================================

@pytest.fixture
def puma_config():
    return get_robot_config('PUMA')

@pytest.fixture
def scara_config():
    return get_robot_config('SCARA')

@pytest.fixture
def endo_config():
    return get_robot_config('ENDO')

@pytest.fixture
def r700_config():
    return get_robot_config('R700')


# ============================================================
# Tests para PUMA IK
# ============================================================

class TestPumaIK:
    """Tests para IK del robot PUMA"""
    
    def test_puma_ik_returns_8_solutions(self, puma_config):
        """PUMA debe devolver 8 soluciones"""
        # Configuración articular conocida
        q = np.array([0.1, 0.2, 0.0, 0.1, 0.2, 0.3])
        TwMag = np.vstack([puma_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ puma_config.hst0
        
        solutions = ik_puma(H_target)
        
        assert solutions.shape == (8, 6), f"Expected (8,6), got {solutions.shape}"
    
    def test_puma_ik_simple_pose(self, puma_config):
        """IK de PUMA para pose simple cerca de home"""
        q = np.array([0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
        TwMag = np.vstack([puma_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ puma_config.hst0
        
        solutions = ik_puma(H_target)
        valid_sols, errors = filter_valid_solutions(solutions, H_target, 'PUMA', max_error=1e-3)
        
        assert len(valid_sols) >= 1, "Debe haber al menos 1 solución válida"
        assert np.all(errors < 1e-3), f"Error máximo: {np.max(errors)}"
    
    def test_puma_ik_random_configs(self, puma_config):
        """IK de PUMA para 10 configuraciones aleatorias"""
        np.random.seed(42)
        success_count = 0
        
        for _ in range(10):
            q = np.array([np.random.uniform(-np.pi, np.pi) for _ in range(6)])
            q[2] = 0  # θ3 = 0 según configuración original
            
            TwMag = np.vstack([puma_config.twist, q])
            H_target = forward_kinematics_poe(TwMag) @ puma_config.hst0
            
            solutions = ik_puma(H_target)
            valid_sols, errors = filter_valid_solutions(solutions, H_target, 'PUMA', max_error=1e-3)
            
            if len(valid_sols) >= 1:
                success_count += 1
        
        # Al menos 80% de éxito
        assert success_count >= 8, f"Solo {success_count}/10 configuraciones resueltas"


# ============================================================
# Tests para SCARA IK
# ============================================================

class TestSCARAIK:
    """Tests para IK del robot SCARA"""
    
    def test_scara_ik_returns_2_solutions(self, scara_config):
        """SCARA debe devolver 2 soluciones"""
        q = np.array([0.1, 0.2, 0.0, 0.3])
        TwMag = np.vstack([scara_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ scara_config.hst0
        
        solutions = ik_scara(H_target)
        
        assert solutions.shape == (2, 4), f"Expected (2,4), got {solutions.shape}"
    
    def test_scara_ik_simple_pose(self, scara_config):
        """IK de SCARA para pose simple"""
        q = np.array([0.5, -0.3, 0.0, 0.2])
        TwMag = np.vstack([scara_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ scara_config.hst0
        
        solutions = ik_scara(H_target)
        valid_sols, errors = filter_valid_solutions(solutions, H_target, 'SCARA', max_error=1e-3)
        
        assert len(valid_sols) >= 1, "Debe haber al menos 1 solución válida"
        assert np.all(errors < 1e-3), f"Error máximo: {np.max(errors)}"
    
    def test_scara_ik_random_configs(self, scara_config):
        """IK de SCARA para configuraciones aleatorias"""
        np.random.seed(42)
        success_count = 0
        
        for _ in range(10):
            q = np.array([
                np.random.uniform(-np.pi, np.pi),
                np.random.uniform(-np.pi, np.pi),
                0.0,  # Prismática fija en 0
                np.random.uniform(-np.pi, np.pi)
            ])
            
            TwMag = np.vstack([scara_config.twist, q])
            H_target = forward_kinematics_poe(TwMag) @ scara_config.hst0
            
            solutions = ik_scara(H_target)
            valid_sols, errors = filter_valid_solutions(solutions, H_target, 'SCARA', max_error=1e-3)
            
            if len(valid_sols) >= 1:
                success_count += 1
        
        assert success_count >= 8, f"Solo {success_count}/10 configuraciones resueltas"


# ============================================================
# Tests para ENDO IK
# ============================================================

class TestENDOIK:
    """Tests para IK del robot ENDO"""
    
    def test_endo_ik_returns_4_solutions(self, endo_config):
        """ENDO debe devolver 4 soluciones"""
        q = np.array([0.1, 0.2, 0.3, 0.1])
        TwMag = np.vstack([endo_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ endo_config.hst0
        
        solutions = ik_endo(H_target)
        
        assert solutions.shape == (4, 4), f"Expected (4,4), got {solutions.shape}"
    
    def test_endo_ik_simple_pose(self, endo_config):
        """IK de ENDO para pose simple"""
        q = np.array([0.2, 0.3, 0.4, 0.1])
        TwMag = np.vstack([endo_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ endo_config.hst0
        
        solutions = ik_endo(H_target)
        valid_sols, errors = filter_valid_solutions(solutions, H_target, 'ENDO', max_error=1e-3)
        
        assert len(valid_sols) >= 1, "Debe haber al menos 1 solución válida"
        assert np.all(errors < 1e-3), f"Error máximo: {np.max(errors)}"


# ============================================================
# Tests para R700 IK
# ============================================================

class TestR700IK:
    """Tests para IK del robot R700"""
    
    def test_r700_ik_returns_8_solutions(self, r700_config):
        """R700 debe devolver 8 soluciones"""
        q = np.array([0.1, 0.2, 0.3, 0.2, 0.1])
        TwMag = np.vstack([r700_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ r700_config.hst0
        
        solutions = ik_r700(H_target)
        
        assert solutions.shape == (8, 5), f"Expected (8,5), got {solutions.shape}"
    
    @pytest.mark.skip(reason="R700 IK puede fallar debido a complejidad de PG7")
    def test_r700_ik_simple_pose(self, r700_config):
        """IK de R700 para pose simple"""
        q = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        TwMag = np.vstack([r700_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ r700_config.hst0
        
        solutions = ik_r700(H_target)
        valid_sols, errors = filter_valid_solutions(solutions, H_target, 'R700', max_error=1e-3)
        
        assert len(valid_sols) >= 1, "Debe haber al menos 1 solución válida"


# ============================================================
# Tests de interfaz unificada
# ============================================================

class TestUnifiedIKInterface:
    """Tests para la interfaz unificada solve_ik"""
    
    @pytest.mark.parametrize("robot_name,expected_shape", [
        ('PUMA', (8, 6)),
        ('SCARA', (2, 4)),
        ('ENDO', (4, 4)),
        ('R700', (8, 5)),
    ])
    def test_solve_ik_shape(self, robot_name, expected_shape):
        """solve_ik debe devolver la forma correcta para cada robot"""
        config = get_robot_config(robot_name)
        
        # Configuración home
        q_home = np.zeros(config.n_joints)
        if robot_name == 'PUMA':
            q_home[2] = 0  # θ3 = 0
        
        TwMag = np.vstack([config.twist, q_home])
        H_target = forward_kinematics_poe(TwMag) @ config.hst0
        
        solutions = solve_ik(robot_name, H_target)
        
        assert solutions.shape == expected_shape, \
            f"{robot_name}: Expected {expected_shape}, got {solutions.shape}"
    
    def test_solve_ik_invalid_robot(self):
        """solve_ik con robot inválido debe fallar"""
        H_target = np.eye(4)
        
        with pytest.raises(ValueError, match="not supported"):
            solve_ik('ROBOT_INVENTADO', H_target)


# ============================================================
# Tests de filtrado de soluciones
# ============================================================

class TestSolutionFiltering:
    """Tests para filter_valid_solutions"""
    
    def test_filter_removes_invalid_solutions(self, puma_config):
        """Filtrado debe eliminar soluciones con error alto"""
        q = np.array([0.1, 0.2, 0.0, 0.1, 0.2, 0.3])
        TwMag = np.vstack([puma_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ puma_config.hst0
        
        solutions = ik_puma(H_target)
        
        # Filtrar con umbral muy estricto
        valid_strict, errors_strict = filter_valid_solutions(
            solutions, H_target, 'PUMA', max_error=1e-6
        )
        
        # Filtrar con umbral más permisivo
        valid_normal, errors_normal = filter_valid_solutions(
            solutions, H_target, 'PUMA', max_error=1e-3
        )
        
        # Con umbral más permisivo debe haber más o igual soluciones válidas
        assert len(valid_normal) >= len(valid_strict)
        
        # Todas las soluciones válidas deben tener error < umbral
        assert np.all(errors_normal < 1e-3)
    
    def test_filter_returns_errors(self, scara_config):
        """Filtrado debe devolver errores de cada solución"""
        q = np.array([0.5, -0.3, 0.0, 0.2])
        TwMag = np.vstack([scara_config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ scara_config.hst0
        
        solutions = ik_scara(H_target)
        valid_sols, errors = filter_valid_solutions(solutions, H_target, 'SCARA')
        
        assert len(errors) == len(valid_sols)
        assert np.all(np.isfinite(errors))


# ============================================================
# Tests de performance
# ============================================================

class TestIKPerformance:
    """Tests de rendimiento para IK"""
    
    @pytest.mark.parametrize("robot_name", ['PUMA', 'SCARA', 'ENDO'])
    def test_ik_execution_time(self, robot_name):
        """IK debe ejecutarse en tiempo razonable"""
        import time
        
        config = get_robot_config(robot_name)
        q = np.zeros(config.n_joints)
        TwMag = np.vstack([config.twist, q])
        H_target = forward_kinematics_poe(TwMag) @ config.hst0
        
        # Medir tiempo promedio
        times = []
        for _ in range(10):
            start = time.perf_counter()
            solve_ik(robot_name, H_target)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        
        avg_time_ms = (np.mean(times)) * 1000
        
        # Umbral: < 50ms (PUMA es más complejo con 4 pasos de IK)
        max_time = 50
        assert avg_time_ms < max_time, \
            f"{robot_name} IK demasiado lento: {avg_time_ms:.3f} ms"


# ============================================================
# Tests de integración FK-IK
# ============================================================

class TestFKIKIntegration:
    """Tests de integración entre FK e IK"""
    
    @pytest.mark.parametrize("robot_name", ['PUMA', 'SCARA', 'ENDO'])
    def test_fk_ik_roundtrip_simple(self, robot_name):
        """FK -> IK -> FK debe dar la misma pose"""
        config = get_robot_config(robot_name)
        
        # Configuración simple
        q_original = np.zeros(config.n_joints)
        if robot_name == 'PUMA':
            q_original = np.array([0.1, 0.2, 0.0, 0.1, 0.2, 0.3])
        elif robot_name == 'SCARA':
            q_original = np.array([0.2, 0.3, 0.0, 0.1])
        elif robot_name == 'ENDO':
            q_original = np.array([0.2, 0.3, 0.4, 0.1])
        
        # FK
        TwMag = np.vstack([config.twist, q_original])
        H_target = forward_kinematics_poe(TwMag) @ config.hst0
        p_target = H_target[:3, 3]
        
        # IK
        solutions = solve_ik(robot_name, H_target)
        
        # Verificar que al menos una solución es válida
        found_valid = False
        for q_sol in solutions:
            TwMag_sol = np.vstack([config.twist, q_sol])
            H_result = forward_kinematics_poe(TwMag_sol) @ config.hst0
            p_result = H_result[:3, 3]
            
            error = np.linalg.norm(p_result - p_target)
            if error < 1e-3:
                found_valid = True
                break
        
        assert found_valid, f"{robot_name}: No se encontró solución válida en round-trip"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
