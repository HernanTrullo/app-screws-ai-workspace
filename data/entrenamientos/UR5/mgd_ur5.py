"""
Cinemática Directa (MGD) para el robot UR5.
Robot de 6 DOF (6 articulaciones rotacionales).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def MGD_UR5(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa del robot UR5 (solo posición).
    
    Args:
        q: configuración articular [t1, t2, t3, t4, t5, t6]
           Todos son ángulos en radianes
    
    Returns:
        pose: [px, py, pz] posición cartesiana en metros
    """
    # Parámetros del robot UR5
    D3 = 0.425
    D4 = 0.39225
    R2 = 0.08920
    R3 = 0.11
    R4 = 0.09475
    R5 = 0.08250

    t1, t2, t3, t4, t5, t6 = q[0], q[1], q[2], q[3], q[4], q[5]
    
    # Cálculo de senos y cosenos
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)

    # Cálculo de la posición
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + \
         S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + \
         S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + \
         S4 * (C2 * S3 + C3 * S2))
    
    return np.array([Px, Py, Pz])


def MGD_UR5_4DOF(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa del robot UR5 con solo 4 DOF (para modelo parcial).
    Las articulaciones 5 y 6 se fijan en 0.
    
    Args:
        q: configuración articular [t1, t2, t3, t4]
           Primeras 4 articulaciones en radianes
    
    Returns:
        pose: [px, py, pz, rx, ry, rz] posición + orientación (Euler ZYX)
    """
    # Completar con articulaciones 5 y 6 en 0
    q_full = np.zeros(6)
    q_full[:4] = q[:4]
    
    # Usar MGD completo
    return MGD_UR5_full(q_full)


def MGD_UR5_full(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa completa del robot UR5 (posición + orientación).
    
    Args:
        q: configuración articular [t1, t2, t3, t4, t5, t6]
    
    Returns:
        pose: [px, py, pz, rx, ry, rz] posición + orientación (Euler ZYX)
    """
    # Parámetros del robot
    D3 = 0.425
    D4 = 0.39225
    R2 = 0.08920
    R3 = 0.11
    R4 = 0.09475
    R5 = 0.08250

    t1, t2, t3, t4, t5, t6 = q[0], q[1], q[2], q[3], q[4], q[5]
    
    # Cálculo de senos y cosenos
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)

    # Cálculo de la posición
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + \
         S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + \
         S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + \
         S4 * (C2 * S3 + C3 * S2))

    # Cálculo de la matriz de rotación
    sx = - S6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) - \
         C6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)))
    
    sy = C6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5) - \
         S6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3))
    
    sz = C5 * C6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3)) - \
         S6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))
    
    nx = S6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2))) - \
         C6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3))
    
    ny = -C6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - \
         S6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5)
    
    nz = -C6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2)) - \
         C5 * S6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))
    
    ax = S5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)) + C5 * S1
    ay = S5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) - C1 * C5
    az = S5 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))

    rotm = np.array([[sx, nx, ax],
                    [sy, ny, ay],
                    [sz, nz, az]])

    # Conversión de matriz de rotación a ángulos de Euler (ZYX)
    euler = R.from_matrix(rotm).as_euler('zyx', degrees=False)
    rx, ry, rz = euler

    return np.array([Px, Py, Pz, rx, ry, rz])
