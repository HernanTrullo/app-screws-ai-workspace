"""
Test para validar la implementación de ENDO con 5 DOF.

El robot ENDO tiene 5 DOF donde las articulaciones 4 y 5 son prismáticas
y comparten el mismo eje. La solución IK divide el desplazamiento total
equitativamente entre ambas articulaciones.
"""

import pytest
import numpy as np
from core.toolbox.ScrewsTheory.scr.robot_configs import get_robot_config
from core.toolbox.ScrewsTheory.scr.ik_solvers import ik_endo
from core.toolbox.ScrewsTheory.scr.screws_utils import forward_kinematics_poe


class TestENDO5DOF:
    """Test suite para ENDO con 5 DOF (3R2P)"""
    
    def test_config_has_5_joints(self):
        """Verificar que ENDO tiene 5 articulaciones"""
        config = get_robot_config('ENDO')
        assert config.n_joints == 5
        assert len(config.joint_types) == 5
        assert config.twist.shape == (6, 5)
    
    def test_joint_types_3r2p(self):
        """Verificar que ENDO tiene configuración 3R2P"""
        config = get_robot_config('ENDO')
        expected_types = ['R', 'R', 'R', 'P', 'P']
        assert config.joint_types == expected_types
    
    def test_joints_4_and_5_colinear(self):
        """Verificar que articulaciones 4 y 5 comparten el mismo eje (Z)"""
        config = get_robot_config('ENDO')
        
        # Los ejes deben ser idénticos
        axis_4 = config.axes[:, 3]
        axis_5 = config.axes[:, 4]
        np.testing.assert_array_almost_equal(axis_4, axis_5)
        
        # Ambos deben estar en el eje Z
        expected_axis = np.array([0, 0, 1])
        np.testing.assert_array_almost_equal(axis_4, expected_axis)
    
    def test_ik_returns_5_dof(self):
        """Verificar que IK retorna 5 valores por solución"""
        config = get_robot_config('ENDO')
        
        # Crear pose objetivo simple
        q_test = np.array([0.0, 0.0, 0.0, 0.1, 0.1])
        TwMag = np.vstack([config.twist, q_test.reshape(1, -1)])
        H_target = forward_kinematics_poe(TwMag) @ config.hst0
        
        # Resolver IK
        solutions = ik_endo(H_target)
        
        # Debe retornar 4 soluciones con 5 valores cada una
        assert solutions.shape == (4, 5)
    
    def test_ik_splits_prismatic_displacement(self):
        """Verificar que IK divide el desplazamiento prismático entre d4 y d5"""
        config = get_robot_config('ENDO')
        
        # Test con diferentes desplazamientos
        test_cases = [
            np.array([0.2, 0.3, 0.4, 0.05, 0.05]),  # d_total = 0.1
            np.array([0.1, 0.2, 0.3, 0.10, 0.10]),  # d_total = 0.2
            np.array([0.0, 0.0, 0.0, 0.15, 0.15]),  # d_total = 0.3
        ]
        
        for q_test in test_cases:
            total_displacement = q_test[3] + q_test[4]
            
            # Calcular pose objetivo
            TwMag = np.vstack([config.twist, q_test.reshape(1, -1)])
            H_target = forward_kinematics_poe(TwMag) @ config.hst0
            
            # Resolver IK
            solutions = ik_endo(H_target)
            
            # Verificar que cada solución divide el desplazamiento por la mitad
            for sol in solutions:
                d4_ik = sol[3]
                d5_ik = sol[4]
                total_ik = d4_ik + d5_ik
                
                # Los valores individuales deben ser la mitad del total
                assert abs(d4_ik - total_displacement/2) < 1e-6
                assert abs(d5_ik - total_displacement/2) < 1e-6
                
                # El total debe coincidir
                assert abs(total_ik - total_displacement) < 1e-6
    
    def test_fk_with_different_d4_d5_combinations(self):
        """Verificar que FK da el mismo resultado con diferentes combinaciones d4/d5"""
        config = get_robot_config('ENDO')
        
        # Configuraciones con mismo desplazamiento total pero diferente distribución
        q1 = np.array([0.2, 0.3, 0.4, 0.2, 0.0])  # Todo en d4
        q2 = np.array([0.2, 0.3, 0.4, 0.1, 0.1])  # Mitad y mitad
        q3 = np.array([0.2, 0.3, 0.4, 0.0, 0.2])  # Todo en d5
        
        # Todas deben dar la misma pose
        poses = []
        for q in [q1, q2, q3]:
            TwMag = np.vstack([config.twist, q.reshape(1, -1)])
            H = forward_kinematics_poe(TwMag) @ config.hst0
            poses.append(H)
        
        # Las tres poses deben ser idénticas
        np.testing.assert_array_almost_equal(poses[0], poses[1])
        np.testing.assert_array_almost_equal(poses[1], poses[2])
    
    def test_ik_fk_roundtrip(self):
        """Verificar que IK -> FK retorna la pose original"""
        config = get_robot_config('ENDO')
        
        # Configuración de prueba
        q_original = np.array([0.3, 0.4, 0.5, 0.08, 0.08])
        
        # FK para obtener pose objetivo
        TwMag = np.vstack([config.twist, q_original.reshape(1, -1)])
        H_target = forward_kinematics_poe(TwMag) @ config.hst0
        
        # IK para recuperar configuración
        solutions = ik_endo(H_target)
        
        # Verificar todas las soluciones
        for sol in solutions:
            TwMag_sol = np.vstack([config.twist, sol.reshape(1, -1)])
            H_sol = forward_kinematics_poe(TwMag_sol) @ config.hst0
            
            # Las poses deben ser prácticamente idénticas
            np.testing.assert_array_almost_equal(
                H_target[:3, 3], H_sol[:3, 3], decimal=6
            )
    
    def test_prismatic_limits(self):
        """Verificar que los límites prismáticos se respetan"""
        config = get_robot_config('ENDO')
        
        # Test con desplazamiento en el límite
        max_displacement = 0.5  # Basado en código original
        
        q_test = np.array([0.0, 0.0, 0.0, max_displacement/2, max_displacement/2])
        TwMag = np.vstack([config.twist, q_test.reshape(1, -1)])
        H_target = forward_kinematics_poe(TwMag) @ config.hst0
        
        solutions = ik_endo(H_target)
        
        # Cada articulación prismática debe estar dentro del límite
        for sol in solutions:
            assert abs(sol[3]) <= max_displacement
            assert abs(sol[4]) <= max_displacement
            assert abs(sol[3] + sol[4]) <= max_displacement


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
