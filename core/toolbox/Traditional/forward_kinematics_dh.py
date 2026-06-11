"""
Forward Kinematics usando la convención ESTÁNDAR de Denavit-Hartenberg.

Convención DH Estándar (Clásica):
- Cada transformación: Rot(z, theta) · Trans(z, d) · Trans(x, a) · Rot(x, alpha)
- Parámetros: [theta, d, a, alpha]

Convención DH Modificada (Khalil & Kleinfinger):
- Cada transformación: Rot(x, alpha) · Trans(x, d) · Rot(z, theta) · Trans(z, r)
- Parámetros: [alpha, d, theta, r]

Este módulo implementa ambas para flexibilidad.
"""

import numpy as np


def dh_standard_transformation(theta, d, a, alpha):
    """
    Calcula la matriz de transformación homogénea usando la convención DH ESTÁNDAR.
    
    Transformación: Rot(z, theta) · Trans(z, d) · Trans(x, a) · Rot(x, alpha)
    
    Parameters:
        theta: ángulo de rotación alrededor del eje Z (radianes)
        d: traslación a lo largo del eje Z (metros)
        a: traslación a lo largo del eje X (metros)
        alpha: ángulo de rotación alrededor del eje X (radianes)
    
    Returns:
        T: matriz 4x4 de transformación homogénea
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    
    T = np.array([
        [ct,    -st*ca,     st*sa,      a*ct],
        [st,     ct*ca,    -ct*sa,      a*st],
        [0,      sa,        ca,         d],
        [0,      0,         0,          1]
    ])
    
    return T


def dh_modified_transformation(alpha, a, d, theta):
    """
    Calcula la matriz de transformación homogénea usando la convención DH MODIFICADA.
    
    Transformación: Rot(x, alpha) · Trans(x, a) · Rot(z, theta) · Trans(z, d)
    
    Parameters:
        alpha: ángulo de rotación alrededor del eje X (radianes)
        a: traslación a lo largo del eje X (metros)
        d: traslación a lo largo del eje Z (metros)
        theta: ángulo de rotación alrededor del eje Z (radianes)
    
    Returns:
        T: matriz 4x4 de transformación homogénea
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    
    T = np.array([
        [ct,        -st,        0,          a],
        [st*ca,     ct*ca,     -sa,        -d*sa],
        [st*sa,     ct*sa,      ca,         d*ca],
        [0,         0,          0,          1]
    ])
    
    return T


def forward_kinematics_dh_standard(dh_params, joint_values):
    """
    Calcula la cinemática directa usando convención DH ESTÁNDAR.
    
    Parameters:
        dh_params: array (n_joints, 4) con parámetros [theta_offset, d_offset, a, alpha]
                   Los offsets se suman a los valores de las articulaciones
        joint_values: array (n_joints,) con valores de las articulaciones
                      Para rot: ángulo en radianes
                      Para pris: distancia en metros
    
    Returns:
        T: matriz 4x4 de transformación homogénea final
    """
    n_joints = len(joint_values)
    T = np.eye(4)
    
    for i in range(n_joints):
        theta_offset, d_offset, a, alpha = dh_params[i]
        
        # Sumar el valor de la articulación al offset correspondiente
        # (asumimos que theta varía para rot, d para pris)
        theta = theta_offset + joint_values[i]
        d = d_offset
        
        T_i = dh_standard_transformation(theta, d, a, alpha)
        T = T @ T_i
    
    return T


def forward_kinematics_dh_modified(dh_params, joint_values, joint_types):
    """
    Calcula la cinemática directa usando convención DH MODIFICADA.
    
    Parameters:
        dh_params: array (n_joints, 4) con parámetros [alpha, a, d_offset, theta_offset]
        joint_values: array (n_joints,) con valores de las articulaciones
        joint_types: array (n_joints,) con tipos [0=rot, 1=pris]
    
    Returns:
        T: matriz 4x4 de transformación homogénea final
    """
    n_joints = len(joint_values)
    T = np.eye(4)
    
    for i in range(n_joints):
        alpha, a, d_offset, theta_offset = dh_params[i]
        
        if joint_types[i] == 0:  # Rotacional
            theta = theta_offset + joint_values[i]
            d = d_offset
        else:  # Prismática
            theta = theta_offset
            d = d_offset + joint_values[i]
        
        T_i = dh_modified_transformation(alpha, a, d, theta)
        T = T @ T_i
    
    return T


def convert_modified_to_standard_dh(modified_params):
    """
    Convierte parámetros DH Modificados a DH Estándar.
    
    Nota: Esta conversión no es directa y depende de la geometría del robot.
    Los parámetros [sigma, alpha, d, theta, r] del proyecto actual 
    corresponden a la convención modificada.
    
    Parameters:
        modified_params: dict con keys ['sigma', 'alpha', 'd', 'theta', 'r']
                        donde cada valor es un dict {index: value}
    
    Returns:
        standard_params: array (n_joints, 4) con [theta_offset, d_offset, a, alpha]
    """
    n_joints = len(modified_params['sigma'])
    standard_params = np.zeros((n_joints, 4))
    
    for i in range(n_joints):
        # Extraer parámetros modificados
        sigma = modified_params['sigma'][i]
        alpha_mod = np.deg2rad(float(modified_params['alpha'][i]))
        d_mod = float(modified_params['d'][i]) if not isinstance(modified_params['d'][i], str) else 0
        theta_mod = np.deg2rad(float(modified_params['theta'][i])) if not isinstance(modified_params['theta'][i], str) else 0
        r_mod = float(modified_params['r'][i]) if not isinstance(modified_params['r'][i], str) else 0
        
        # Conversión aproximada (puede necesitar ajustes según el robot específico)
        # DH Estándar: [theta_offset, d_offset, a, alpha]
        standard_params[i, 0] = theta_mod  # theta_offset
        standard_params[i, 1] = d_mod      # d_offset
        standard_params[i, 2] = r_mod      # a (longitud del enlace)
        standard_params[i, 3] = alpha_mod  # alpha
    
    return standard_params


def rotation_matrix_to_euler_zyx(R):
    """
    Convierte una matriz de rotación a ángulos de Euler (ZYX convention).
    
    Parameters:
        R: Matriz de rotación 3x3
    
    Returns:
        roll, pitch, yaw en radianes
    """
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    
    singular = sy < 1e-6
    
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0
    
    return roll, pitch, yaw


def extract_pose_from_transform(T):
    """
    Extrae posición y orientación (Euler ZYX) de una matriz de transformación homogénea.
    
    Parameters:
        T: matriz 4x4 de transformación homogénea
    
    Returns:
        pose: array [x, y, z, roll, pitch, yaw]
    """
    position = T[0:3, 3]
    rotation = T[0:3, 0:3]
    roll, pitch, yaw = rotation_matrix_to_euler_zyx(rotation)
    
    return np.array([position[0], position[1], position[2], roll, pitch, yaw])
