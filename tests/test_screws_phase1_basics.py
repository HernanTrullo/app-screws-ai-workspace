"""
Test Fase 1: Funciones Básicas de Screws Theory
==============================================

Tests para validar las funciones fundamentales de la teoría de tornillos:
- forward_kinematics_poe: FK usando Product of Exponentials
- expScrew: Exponencial de un twist
- joint2twist: Generación de twists desde geometría
- axis2skew: Matriz antisimétrica
- intersect_lines_3d: Intersección de líneas 3D
- Validaciones de matrices de rotación y homogéneas

Autor: GitHub Copilot
Fecha: 2025-11-30
"""

import pytest
import numpy as np
from core.toolbox.ScrewsTheory.scr.screws_utils import (
    forward_kinematics_poe,
    expScrew,
    joint2twist,
    axis2skew,
    intersect_lines_3d,
    expAxAng,
    validate_rotation_matrix,
    validate_homogeneous_matrix,
    tform2adjoint,
    geo_jacobian_s
)


class TestAxis2Skew:
    """Tests para la función axis2skew"""
    
    def test_axis2skew_basic(self):
        """Test básico de matriz antisimétrica"""
        w = np.array([1, 0, 0])
        ws = axis2skew(w)
        
        # Debe ser antisimétrica: ws^T = -ws
        assert np.allclose(ws.T, -ws)
        
        # Traza debe ser cero
        assert np.isclose(np.trace(ws), 0)
    
    def test_axis2skew_cross_product_equivalence(self):
        """Verificar que axis2skew(w) @ v = cross(w, v)"""
        w = np.array([1, 0, 0])
        v = np.array([0, 1, 0])
        
        ws = axis2skew(w)
        result_matrix = ws @ v
        result_cross = np.cross(w, v)
        
        assert np.allclose(result_matrix, result_cross)
    
    def test_axis2skew_arbitrary_vector(self):
        """Test con vector arbitrario"""
        w = np.array([1, 2, 3])
        ws = axis2skew(w)
        
        expected = np.array([
            [0, -3, 2],
            [3, 0, -1],
            [-2, 1, 0]
        ])
        
        assert np.allclose(ws, expected)
    
    def test_axis2skew_invalid_input(self):
        """Test con entrada inválida"""
        with pytest.raises(ValueError):
            axis2skew(np.array([1, 2]))  # Vector de 2 elementos


class TestExpAxAng:
    """Tests para la función expAxAng (exponencial eje-ángulo)"""
    
    def test_expAxAng_no_rotation(self):
        """Rotación de 0 grados debe dar identidad"""
        AxAng = np.array([1, 0, 0, 0])  # Eje X, ángulo 0
        R = expAxAng(AxAng)
        
        assert np.allclose(R, np.eye(3))
    
    def test_expAxAng_90deg_z(self):
        """Rotación de 90° en eje Z"""
        AxAng = np.array([0, 0, 1, np.pi/2])
        R = expAxAng(AxAng)
        
        # [1, 0, 0] rotado 90° en Z debe dar [0, 1, 0]
        v = np.array([1, 0, 0])
        v_rotated = R @ v
        
        assert np.allclose(v_rotated, [0, 1, 0], atol=1e-10)
    
    def test_expAxAng_180deg_x(self):
        """Rotación de 180° en eje X"""
        AxAng = np.array([1, 0, 0, np.pi])
        R = expAxAng(AxAng)
        
        # [0, 1, 0] rotado 180° en X debe dar [0, -1, 0]
        v = np.array([0, 1, 0])
        v_rotated = R @ v
        
        assert np.allclose(v_rotated, [0, -1, 0], atol=1e-10)
    
    def test_expAxAng_is_rotation_matrix(self):
        """Verificar que el resultado es una matriz de rotación válida"""
        AxAng = np.array([1, 1, 1, np.pi/3]) / np.sqrt(3)  # Eje normalizado
        AxAng[3] = np.pi/3
        R = expAxAng(AxAng)
        
        assert validate_rotation_matrix(R)


class TestExpScrew:
    """Tests para la función expScrew"""
    
    def test_expScrew_pure_rotation_z(self):
        """Rotación pura en eje Z en el origen"""
        # Twist para rotación en Z: v = 0, w = [0, 0, 1]
        TwMag = np.array([0, 0, 0, 0, 0, 1, np.pi/2])
        H = expScrew(TwMag)
        
        # Debe ser matriz homogénea válida
        assert validate_homogeneous_matrix(H)
        
        # Sin traslación
        assert np.allclose(H[:3, 3], [0, 0, 0])
        
        # Rotación de 90° en Z
        R_expected = expAxAng(np.array([0, 0, 1, np.pi/2]))
        assert np.allclose(H[:3, :3], R_expected)
    
    def test_expScrew_pure_translation(self):
        """Traslación pura"""
        # Twist: v = [1, 0, 0], w = [0, 0, 0]
        TwMag = np.array([1, 0, 0, 0, 0, 0, 2.5])
        H = expScrew(TwMag)
        
        # Rotación debe ser identidad
        assert np.allclose(H[:3, :3], np.eye(3))
        
        # Traslación de 2.5 en X
        assert np.allclose(H[:3, 3], [2.5, 0, 0])
    
    def test_expScrew_rotation_away_from_origin(self):
        """Rotación en eje que no pasa por el origen"""
        # Eje Z que pasa por [1, 0, 0]
        axis = np.array([0, 0, 1])
        point = np.array([1, 0, 0])
        v = -np.cross(axis, point)  # v = [0, -1, 0]
        w = axis
        
        TwMag = np.array([v[0], v[1], v[2], w[0], w[1], w[2], np.pi/2])
        H = expScrew(TwMag)
        
        # Un punto en [2, 0, 0] rotado 90° alrededor de Z en [1,0,0]
        # debe dar [1, 1, 0]
        p_original = np.array([2, 0, 0, 1])
        p_transformed = H @ p_original
        
        assert np.allclose(p_transformed[:3], [1, 1, 0], atol=1e-10)
    
    def test_expScrew_identity(self):
        """Screw con magnitud cero debe dar identidad"""
        TwMag = np.array([1, 2, 3, 4, 5, 6, 0])
        H = expScrew(TwMag)
        
        assert np.allclose(H, np.eye(4))


class TestJoint2Twist:
    """Tests para la función joint2twist"""
    
    def test_joint2twist_revolute_z_origin(self):
        """Articulación rotacional en Z en el origen"""
        axis = np.array([0, 0, 1])
        point = np.array([0, 0, 0])
        twist = joint2twist(axis, point, 'rot')
        
        expected = np.array([[0], [0], [0], [0], [0], [1]])
        assert np.allclose(twist, expected)
    
    def test_joint2twist_revolute_z_offset(self):
        """Articulación rotacional en Z offset"""
        axis = np.array([0, 0, 1])
        point = np.array([1, 0, 0])
        twist = joint2twist(axis, point, 'rot')
        
        # v = -axis × point = -[0,0,1] × [1,0,0] = [0, -1, 0]
        expected = np.array([[0], [-1], [0], [0], [0], [1]])
        assert np.allclose(twist, expected)
    
    def test_joint2twist_prismatic_x(self):
        """Articulación prismática en X"""
        axis = np.array([1, 0, 0])
        point = np.array([0, 0, 0])  # No importa para prismática
        twist = joint2twist(axis, point, 'tra')
        
        expected = np.array([[1], [0], [0], [0], [0], [0]])
        assert np.allclose(twist, expected)
    
    def test_joint2twist_invalid_type(self):
        """Tipo de articulación inválido debe dar ceros"""
        axis = np.array([1, 0, 0])
        point = np.array([0, 0, 0])
        twist = joint2twist(axis, point, 'invalid')
        
        assert np.allclose(twist, np.zeros((6, 1)))


class TestIntersectLines3D:
    """Tests para la función intersect_lines_3d"""
    
    def test_intersect_orthogonal_axes(self):
        """Intersección de ejes X y Y en el origen"""
        axes = np.array([[1, 0],   # Eje X
                        [0, 1],   # Eje Y
                        [0, 0]])
        points = np.array([[0, 0],
                          [0, 0],
                          [0, 0]])
        
        intersection = intersect_lines_3d(axes, points)
        assert np.allclose(intersection, [0, 0, 0])
    
    def test_intersect_parallel_lines(self):
        """Líneas paralelas no se intersectan"""
        axes = np.array([[1, 1],   # Ambas en dirección X
                        [0, 0],
                        [0, 0]])
        points = np.array([[0, 0],
                          [0, 1],  # Offset en Y
                          [0, 0]])
        
        intersection = intersect_lines_3d(axes, points)
        assert np.all(np.isinf(intersection))
    
    def test_intersect_skew_lines_closest_point(self):
        """Líneas alabeadas: debe dar punto más cercano"""
        # Eje Z que pasa por [1, 0, 0]
        # Eje X que pasa por [0, 0, 0]
        axes = np.array([[0, 1],
                        [0, 0],
                        [1, 0]])
        points = np.array([[1, 0],
                          [0, 0],
                          [0, 0]])
        
        intersection = intersect_lines_3d(axes, points)
        
        # Debe estar en algún punto razonable (no infinito)
        assert not np.any(np.isinf(intersection))
        assert not np.any(np.isnan(intersection))


class TestForwardKinematicsPOE:
    """Tests para la función forward_kinematics_poe"""
    
    def test_fk_poe_single_joint_rotation(self):
        """FK con una sola rotación"""
        # Twist para rotación en Z
        twist = np.array([[0], [0], [0], [0], [0], [1]])
        theta = np.pi/2
        TwMag = np.vstack([twist, [[theta]]])
        
        H = forward_kinematics_poe(TwMag)
        
        assert validate_homogeneous_matrix(H)
        
        # Debe coincidir con expScrew
        H_expected = expScrew(TwMag.flatten())
        assert np.allclose(H, H_expected)
    
    def test_fk_poe_two_joint_planar(self):
        """FK de robot planar 2R"""
        L1 = 1.0
        L2 = 1.0
        
        # Twist 1: Rotación en Z en origen
        twist1 = np.array([0, 0, 0, 0, 0, 1])
        
        # Twist 2: Rotación en Z en [L1, 0, 0]
        twist2 = joint2twist([0, 0, 1], [L1, 0, 0], 'rot').flatten()
        
        Twist = np.column_stack([twist1, twist2])
        thetas = np.array([np.pi/2, np.pi/2])
        
        TwMag = np.vstack([Twist, thetas])
        H = forward_kinematics_poe(TwMag)
        
        # Configuración home: TCP en [L1+L2, 0, 0]
        # Con θ1=90°, θ2=90°, debe dar aproximadamente [0, L1+L2, 0]
        # Pero necesitamos Hst0 para resultado exacto
        
        assert validate_homogeneous_matrix(H)
    
    def test_fk_poe_composition(self):
        """Verificar que POE es composición de exponenciales"""
        twist1 = np.array([0, 0, 0, 0, 0, 1])
        twist2 = np.array([0, -1, 0, 0, 0, 1])
        
        Twist = np.column_stack([twist1, twist2])
        thetas = np.array([np.pi/4, np.pi/6])
        
        TwMag = np.vstack([Twist, thetas])
        H_poe = forward_kinematics_poe(TwMag)
        
        # Calcular manualmente
        H1 = expScrew(np.append(twist1, thetas[0]))
        H2 = expScrew(np.append(twist2, thetas[1]))
        H_manual = H1 @ H2
        
        assert np.allclose(H_poe, H_manual)
    
    def test_fk_poe_zero_angles(self):
        """FK con ángulos cero debe dar identidad"""
        twist1 = np.array([0, 0, 0, 0, 0, 1])
        twist2 = np.array([0, -1, 0, 0, 0, 1])
        
        Twist = np.column_stack([twist1, twist2])
        thetas = np.array([0, 0])
        
        TwMag = np.vstack([Twist, thetas])
        H = forward_kinematics_poe(TwMag)
        
        assert np.allclose(H, np.eye(4))


class TestValidationFunctions:
    """Tests para funciones de validación"""
    
    def test_validate_rotation_matrix_identity(self):
        """Identidad es una matriz de rotación válida"""
        assert validate_rotation_matrix(np.eye(3))
    
    def test_validate_rotation_matrix_90deg(self):
        """Rotación de 90° es válida"""
        R = np.array([[0, -1, 0],
                     [1, 0, 0],
                     [0, 0, 1]])
        assert validate_rotation_matrix(R)
    
    def test_validate_rotation_matrix_invalid_det(self):
        """Matriz con determinante -1 (reflexión) no es válida"""
        R = np.array([[1, 0, 0],
                     [0, 1, 0],
                     [0, 0, -1]])
        assert not validate_rotation_matrix(R)
    
    def test_validate_rotation_matrix_not_orthogonal(self):
        """Matriz no ortogonal no es válida"""
        R = np.array([[1, 0.1, 0],
                     [0, 1, 0],
                     [0, 0, 1]])
        assert not validate_rotation_matrix(R)
    
    def test_validate_homogeneous_matrix_identity(self):
        """Identidad 4x4 es válida"""
        assert validate_homogeneous_matrix(np.eye(4))
    
    def test_validate_homogeneous_matrix_with_translation(self):
        """Matriz con traslación es válida"""
        H = np.eye(4)
        H[:3, 3] = [1, 2, 3]
        assert validate_homogeneous_matrix(H)
    
    def test_validate_homogeneous_matrix_invalid_bottom_row(self):
        """Última fila incorrecta"""
        H = np.eye(4)
        H[3, :] = [0, 0, 1, 1]
        assert not validate_homogeneous_matrix(H)


class TestAdjointAndJacobian:
    """Tests para funciones de adjunta y Jacobiano"""
    
    def test_tform2adjoint_identity(self):
        """Adjunta de identidad es identidad 6x6"""
        Ad = tform2adjoint(np.eye(4))
        assert np.allclose(Ad, np.eye(6))
    
    def test_tform2adjoint_pure_translation(self):
        """Adjunta de traslación pura"""
        H = np.eye(4)
        H[:3, 3] = [1, 0, 0]
        Ad = tform2adjoint(H)
        
        # Bloque superior izquierdo debe ser I
        assert np.allclose(Ad[:3, :3], np.eye(3))
        
        # Bloque inferior derecho debe ser I
        assert np.allclose(Ad[3:, 3:], np.eye(3))
    
    def test_geo_jacobian_s_single_joint(self):
        """Jacobiano con una sola articulación"""
        twist = np.array([[0], [0], [0], [0], [0], [1]])
        theta = 0
        TwMag = np.vstack([twist, [[theta]]])
        
        Js = geo_jacobian_s(TwMag)
        
        # Con θ=0, el Jacobiano debe ser el twist original
        assert np.allclose(Js, twist)
    
    def test_geo_jacobian_s_dimensions(self):
        """Verificar dimensiones del Jacobiano"""
        n = 6
        Twist = np.random.rand(6, n)
        thetas = np.random.rand(1, n)
        TwMag = np.vstack([Twist, thetas])
        
        Js = geo_jacobian_s(TwMag)
        
        assert Js.shape == (6, n)


class TestIntegrationScenarios:
    """Tests de integración de múltiples funciones"""
    
    def test_complete_fk_with_hst0(self):
        """Test completo de FK incluyendo Hst0"""
        # Robot 2R planar simple
        L1, L2 = 1.0, 1.0
        
        # Twists
        twist1 = joint2twist([0, 0, 1], [0, 0, 0], 'rot').flatten()
        twist2 = joint2twist([0, 0, 1], [L1, 0, 0], 'rot').flatten()
        
        Twist = np.column_stack([twist1, twist2])
        thetas = np.array([0, 0])  # Configuración home
        
        # Home: TCP en [L1+L2, 0, 0]
        Hst0 = np.eye(4)
        Hst0[:3, 3] = [L1 + L2, 0, 0]
        
        TwMag = np.vstack([Twist, thetas])
        H_result = forward_kinematics_poe(TwMag) @ Hst0
        
        # En configuración home debe dar Hst0
        assert np.allclose(H_result, Hst0)
        
        # Ahora con θ1=90°, θ2=0
        thetas = np.array([np.pi/2, 0])
        TwMag = np.vstack([Twist, thetas])
        H_result = forward_kinematics_poe(TwMag) @ Hst0
        
        # TCP debe estar en [0, L1+L2, 0]
        expected_pos = [0, L1 + L2, 0]
        assert np.allclose(H_result[:3, 3], expected_pos, atol=1e-10)
    
    def test_screw_motion_consistency(self):
        """Verificar consistencia entre expScrew y POE"""
        # Un solo screw
        twist = np.array([1, 2, 3, 0, 0, 1])
        theta = np.pi/3
        
        # Método 1: expScrew directo
        H1 = expScrew(np.append(twist, theta))
        
        # Método 2: POE con un solo twist
        TwMag = np.column_stack([np.append(twist, theta)])
        H2 = forward_kinematics_poe(TwMag)
        
        assert np.allclose(H1, H2)


# ============================================================
# Fixtures y utilidades
# ============================================================

@pytest.fixture
def robot_2r_planar():
    """Fixture para robot 2R planar"""
    L1, L2 = 1.0, 1.0
    
    twist1 = joint2twist([0, 0, 1], [0, 0, 0], 'rot').flatten()
    twist2 = joint2twist([0, 0, 1], [L1, 0, 0], 'rot').flatten()
    
    Twist = np.column_stack([twist1, twist2])
    
    Hst0 = np.eye(4)
    Hst0[:3, 3] = [L1 + L2, 0, 0]
    
    return {
        'Twist': Twist,
        'Hst0': Hst0,
        'L1': L1,
        'L2': L2
    }


def test_robot_2r_planar_fixture(robot_2r_planar):
    """Test usando el fixture de robot 2R"""
    Twist = robot_2r_planar['Twist']
    Hst0 = robot_2r_planar['Hst0']
    
    thetas = np.array([0, 0])
    TwMag = np.vstack([Twist, thetas])
    
    H = forward_kinematics_poe(TwMag) @ Hst0
    
    # En home debe dar Hst0
    assert np.allclose(H, Hst0)


# ============================================================
# Tests de performance
# ============================================================

class TestPerformance:
    """Tests de rendimiento"""
    
    def test_fk_performance_6dof(self):
        """Medir tiempo de FK para robot 6DOF"""
        import time
        
        # Crear robot 6DOF genérico
        Twist = np.random.rand(6, 6)
        thetas = np.random.rand(6)
        TwMag = np.vstack([Twist, thetas])
        
        start = time.perf_counter()
        for _ in range(1000):
            H = forward_kinematics_poe(TwMag)
        end = time.perf_counter()
        
        avg_time = (end - start) / 1000
        
        # Debe ser menor a 1.5ms en promedio (variabilidad del sistema)
        assert avg_time < 0.0015, f"FK demasiado lenta: {avg_time*1000:.3f} ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
