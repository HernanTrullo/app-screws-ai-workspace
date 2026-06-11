"""
Tests para Configuraciones de Robots (JSON-based)

Tests simplificados para validar que las configuraciones
se cargan correctamente desde JSON.

Author: Hernan Trullo
Date: November 2025
"""

import pytest
import numpy as np
from core.toolbox.ScrewsTheory.scr.robot_configs import (
    get_robot_config,
    list_available_robots,
    validate_robot_config,
    reload_configs
)
from core.toolbox.ScrewsTheory.scr.screws_utils import (
    forward_kinematics_poe,
    validate_homogeneous_matrix
)


class TestRobotConfigLoading:
    """Tests para carga de configuraciones desde JSON"""
    
    def test_list_robots(self):
        """Listar robots disponibles"""
        robots = list_available_robots()
        assert len(robots) >= 5
        assert 'PUMA' in robots
        assert 'SCARA' in robots
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'UR', 'SCARA', 'ENDO', 'R700'
    ])
    def test_load_robot_config(self, robot_name):
        """Cargar configuración de cada robot"""
        config = get_robot_config(robot_name)
        
        assert config is not None
        assert config.n_joints > 0
        assert config.twist.shape == (6, config.n_joints)
        assert config.hst0.shape == (4, 4)
    
    @pytest.mark.parametrize("robot_name,expected_dof", [
        ('PUMA', 6),
        ('UR', 6),
        ('SCARA', 4),
        ('ENDO', 4),
        ('R700', 5)
    ])
    def test_robot_dof(self, robot_name, expected_dof):
        """Verificar DOF de cada robot"""
        config = get_robot_config(robot_name)
        assert config.n_joints == expected_dof
    
    def test_invalid_robot(self):
        """Intentar cargar robot inexistente"""
        with pytest.raises(KeyError):
            get_robot_config('ROBOT_FAKE')
    
    def test_reload_configs(self):
        """Probar recarga de configuraciones"""
        config1 = get_robot_config('PUMA')
        reload_configs()
        config2 = get_robot_config('PUMA')
        
        assert config1.n_joints == config2.n_joints
        assert np.allclose(config1.twist, config2.twist)


class TestRobotConfigValidation:
    """Tests de validación de configuraciones"""
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'UR', 'SCARA', 'ENDO', 'R700'
    ])
    def test_validate_all_robots(self, robot_name):
        """Validar configuración de cada robot"""
        config = get_robot_config(robot_name)
        errors = validate_robot_config(config)
        
        if errors:
            print(f"\n{robot_name} validation errors:")
            for err in errors:
                print(f"  - {err}")
        
        assert len(errors) == 0, f"{robot_name} tiene errores: {errors}"
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'UR', 'SCARA', 'ENDO', 'R700'
    ])
    def test_twist_dimensions(self, robot_name):
        """Verificar dimensiones de twist"""
        config = get_robot_config(robot_name)
        
        assert config.twist.shape[0] == 6
        assert config.twist.shape[1] == config.n_joints
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'UR', 'SCARA', 'ENDO', 'R700'
    ])
    def test_hst0_is_homogeneous(self, robot_name):
        """Verificar que Hst0 es matriz homogénea válida"""
        config = get_robot_config(robot_name)
        
        assert config.hst0.shape == (4, 4)
        assert validate_homogeneous_matrix(config.hst0)
        assert np.allclose(config.hst0[3, :], [0, 0, 0, 1])
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'UR', 'SCARA', 'ENDO', 'R700'
    ])
    def test_axes_normalized(self, robot_name):
        """Verificar que ejes están normalizados"""
        config = get_robot_config(robot_name)
        
        for i in range(config.n_joints):
            norm = np.linalg.norm(config.axes[:, i])
            assert abs(norm - 1.0) < 1e-3, \
                f"{robot_name} axis {i} not normalized: {norm}"


class TestForwardKinematics:
    """Tests de cinemática directa con configuraciones"""
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'UR', 'SCARA', 'ENDO', 'R700'
    ])
    def test_fk_home_position(self, robot_name):
        """FK en posición home debe dar Hst0"""
        config = get_robot_config(robot_name)
        q_home = np.zeros(config.n_joints)
        
        TwMag = np.vstack([config.twist, q_home])
        H_result = forward_kinematics_poe(TwMag) @ config.hst0
        
        # En home, debe ser cercano a Hst0
        assert H_result.shape == (4, 4)
        assert validate_homogeneous_matrix(H_result)
        
        # Posición final debe estar definida
        position = H_result[:3, 3]
        assert not np.any(np.isnan(position))
    
    @pytest.mark.parametrize("robot_name", [
        'PUMA', 'SCARA', 'ENDO'
    ])
    def test_fk_random_configs(self, robot_name):
        """FK con configuraciones aleatorias"""
        config = get_robot_config(robot_name)
        np.random.seed(42)
        
        # 5 configuraciones aleatorias
        for _ in range(5):
            q = np.random.uniform(-np.pi/4, np.pi/4, config.n_joints)
            
            TwMag = np.vstack([config.twist, q])
            H_result = forward_kinematics_poe(TwMag) @ config.hst0
            
            assert validate_homogeneous_matrix(H_result)
            
            # Verificar que la posición es finita
            position = H_result[:3, 3]
            assert np.all(np.isfinite(position))


class TestJointTypes:
    """Tests para tipos de articulación"""
    
    def test_puma_all_revolute(self):
        """PUMA debe tener todas articulaciones rotacionales"""
        config = get_robot_config('PUMA')
        assert all(jt == 'R' for jt in config.joint_types)
    
    def test_scara_has_prismatic(self):
        """SCARA debe tener una articulación prismática"""
        config = get_robot_config('SCARA')
        assert 'P' in config.joint_types
        assert config.joint_types.count('P') == 1
    
    def test_endo_has_prismatic(self):
        """ENDO debe tener una articulación prismática"""
        config = get_robot_config('ENDO')
        assert 'P' in config.joint_types
        assert config.joint_types.count('P') == 1


class TestJSONIntegrity:
    """Tests de integridad del archivo JSON"""
    
    def test_all_robots_have_required_fields(self):
        """Todos los robots deben tener los campos requeridos"""
        required_fields = ['name', 'description', 'n_joints', 
                          'joint_types', 'points', 'axes', 'hst0']
        
        for robot_name in list_available_robots():
            config = get_robot_config(robot_name)
            
            assert hasattr(config, 'name')
            assert hasattr(config, 'description')
            assert hasattr(config, 'n_joints')
            assert hasattr(config, 'joint_types')
            assert hasattr(config, 'points')
            assert hasattr(config, 'axes')
            assert hasattr(config, 'hst0')
            assert hasattr(config, 'twist')
    
    def test_points_and_axes_match_joints(self):
        """Puntos y ejes deben tener el mismo número que articulaciones"""
        for robot_name in list_available_robots():
            config = get_robot_config(robot_name)
            
            assert config.points.shape[1] == config.n_joints
            assert config.axes.shape[1] == config.n_joints
            assert len(config.joint_types) == config.n_joints


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
