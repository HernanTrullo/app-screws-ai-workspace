"""
Cinemática Directa (MGD) para el robot PUMA 560.
Robot de 6 DOF (se usan las primeras 3 articulaciones).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def MGD_PUMA(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa del robot PUMA (solo posición, primeras 3 articulaciones).
    
    Args:
        q: configuración articular [t1, t2, t3]
           Todos son ángulos en radianes
    
    Returns:
        pose: [px, py, pz] posición cartesiana en metros
    """
    # Parámetros del robot PUMA
    d3 = 0.45
    r4 = 0.4
    
    t1 = q[0]
    t2 = q[1]
    t3 = q[2]
    t4 = 0  # Fijo para el modelo simplificado
    t5 = 0
    t6 = 0
    
    # Cálculo de las posiciones
    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3
    
    return np.array([px, py, pz])


def MGD_PUMA_full(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa completa del robot PUMA (posición + orientación).
    
    Args:
        q: configuración articular [t1, t2, t3, t4, t5, t6]
           Si solo se proporcionan 3, t4, t5, t6 se asumen 0
    
    Returns:
        pose: [px, py, pz, rx, ry, rz] posición + orientación (Euler ZYX)
    """
    d3 = 0.45
    r4 = 0.4

    t1 = q[0]
    t2 = q[1]
    t3 = q[2]
    t4 = q[3] if len(q) > 3 else 0
    t5 = q[4] if len(q) > 4 else 0
    t6 = q[5] if len(q) > 5 else 0

    # Calcular componentes de la matriz de rotación
    sx = np.cos(t1) * np.cos(t2 + t3 + t4) * np.cos(t5) - \
         np.cos(np.pi / 2) ** 2 * np.cos(t2 + t3 + t4) * np.sin(t1) * np.sin(t5) - \
         np.sin(np.pi / 2) ** 2 * np.sin(t1) * np.sin(t5) - \
         np.cos(np.pi / 2) * np.sin(t2 + t3 + t4) * np.sin(t1 + t5)

    sy = np.cos(t2 + t3 + t4) * np.cos(t5) * np.sin(t1) + \
         np.cos(np.pi / 2) * np.cos(t1 + t5) * np.sin(t2 + t3 + t4) + \
         np.cos(np.pi / 2) ** 2 * np.cos(t1) * np.cos(t2 + t3 + t4) * np.sin(t5) + \
         np.cos(t1) * np.sin(np.pi / 2) ** 2 * np.sin(t5)

    sz = np.cos(t5) * np.sin(np.pi / 2) * np.sin(t2 + t3 + t4) - \
         np.cos(np.pi / 2) * np.sin(np.pi / 2) * np.sin(t5) + \
         np.cos(np.pi / 2) * np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) * np.sin(t5)

    nx = - (np.cos(np.pi / 2) ** 2 * np.cos(t2 + t3 + t4) * np.cos(t5) * np.sin(t1)) - \
         np.cos(t5) * np.sin(np.pi / 2) ** 2 * np.sin(t1) - \
         np.cos(np.pi / 2) * np.cos(t1 + t5) * np.sin(t2 + t3 + t4) - \
         np.cos(t1) * np.cos(t2 + t3 + t4) * np.sin(t5)

    ny = np.cos(np.pi / 2) ** 2 * np.cos(t1) * np.cos(t2 + t3 + t4) * np.cos(t5) + \
         np.cos(t1) * np.cos(t5) * np.sin(np.pi / 2) ** 2 - \
         np.cos(t2 + t3 + t4) * np.sin(t1) * np.sin(t5) - \
         np.cos(np.pi / 2) * np.sin(t2 + t3 + t4) * np.sin(t1 + t5)

    nz = - (np.cos(np.pi / 2) * np.cos(t5) * np.sin(np.pi / 2)) + \
         np.cos(np.pi / 2) * np.cos(t2 + t3 + t4) * np.cos(t5) * np.sin(np.pi / 2) - \
         np.sin(np.pi / 2) * np.sin(t2 + t3 + t4) * np.sin(t5)

    ax = np.cos(np.pi / 2) * np.sin(np.pi / 2) * np.sin(t1) - \
         np.cos(np.pi / 2) * np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) * np.sin(t1) - \
         np.cos(t1) * np.sin(np.pi / 2) * np.sin(t2 + t3 + t4)

    ay = - (np.cos(np.pi / 2) * np.cos(t1) * np.sin(np.pi / 2)) + \
         np.cos(np.pi / 2) * np.cos(t1) * np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) - \
         np.sin(np.pi / 2) * np.sin(t1) * np.sin(t2 + t3 + t4)

    az = np.cos(np.pi / 2) ** 2 + np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) ** 2

    # Cálculo de las posiciones
    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3

    # Crear la matriz de rotación
    rotation_matrix = np.array([[sx, nx, ax],
                                [sy, ny, ay],
                                [sz, nz, az]])

    # Convertir la matriz de rotación a ángulos de Euler
    eulerAngles = R.from_matrix(rotation_matrix).as_euler('ZYX')
    rx, ry, rz = eulerAngles

    return np.array([px, py, pz, rx, ry, rz])
