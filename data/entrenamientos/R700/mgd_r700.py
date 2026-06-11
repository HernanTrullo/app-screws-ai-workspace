"""
Cinemática Directa (MGD) para el robot R700.
Robot de 5 DOF (3 rotacionales + 2 prismáticos).
"""
import numpy as np


def MGD_R700(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa del robot R700.
    
    Args:
        q: configuración articular [t1, t2, t3, t4, t5]
           donde t1, t2, t3 son ángulos (radianes)
           y t4, t5 son desplazamientos prismáticos
    
    Returns:
        pose: [px, py, pz] posición cartesiana en metros
    
    Parámetros DH del robot:
        D3 = 0.4 m
        D4 = 0.45 m
    """
    # Extraer variables articulares
    t1 = q[0]
    t2 = q[1]
    t3 = q[2]
    # Para el cálculo solo usamos las primeras 3 articulaciones
    # t4, t5 pueden estar en q pero no se usan en este MGD simplificado
    
    # Parámetros del robot
    D3 = 0.4
    D4 = 0.45
    
    # Cálculo de la posición cartesiana
    px = D3 * np.cos(t1) * np.cos(t2) + D4 * np.cos(t1) * np.cos(t2 + t3) - \
         D3 * np.cos(np.pi / 2) * np.sin(t1) * np.sin(t2) - \
         D4 * np.cos(np.pi / 2) * np.sin(t1) * np.sin(t2 + t3)

    py = D3 * np.cos(t2) * np.sin(t1) + D4 * np.cos(t2 + t3) * np.sin(t1) + \
         D3 * np.cos(np.pi / 2) * np.cos(t1) * np.sin(t2) + \
         D4 * np.cos(np.pi / 2) * np.cos(t1) * np.sin(t2 + t3)

    pz = D3 * np.sin(np.pi / 2) * np.sin(t2) + D4 * np.sin(np.pi / 2) * np.sin(t2 + t3)
    
    return np.array([px, py, pz])


def MGD_R700_full(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa completa del robot R700 (posición + orientación).
    
    Args:
        q: configuración articular [t1, t2, t3, t4, t5, t6]
    
    Returns:
        pose: [px, py, pz, rx, ry, rz] posición + orientación (Euler ZYX)
    """
    t1, t2, t3, t4, t5, t6 = q[0], q[1], q[2], q[3] if len(q) > 3 else 0, q[4] if len(q) > 4 else 0, q[5] if len(q) > 5 else 0
    
    D3 = 0.4
    D4 = 0.45
    
    # Componentes de la matriz de rotación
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
    
    # Posición
    px = D3 * np.cos(t1) * np.cos(t2) + D4 * np.cos(t1) * np.cos(t2 + t3) - \
         D3 * np.cos(np.pi / 2) * np.sin(t1) * np.sin(t2) - \
         D4 * np.cos(np.pi / 2) * np.sin(t1) * np.sin(t2 + t3)

    py = D3 * np.cos(t2) * np.sin(t1) + D4 * np.cos(t2 + t3) * np.sin(t1) + \
         D3 * np.cos(np.pi / 2) * np.cos(t1) * np.sin(t2) + \
         D4 * np.cos(np.pi / 2) * np.cos(t1) * np.sin(t2 + t3)

    pz = D3 * np.sin(np.pi / 2) * np.sin(t2) + D4 * np.sin(np.pi / 2) * np.sin(t2 + t3)
    
    # Matriz de rotación
    from scipy.spatial.transform import Rotation as R
    rotation_matrix = np.array([[sx, nx, ax],
                                [sy, ny, ay],
                                [sz, nz, az]])
    
    euler_angles = R.from_matrix(rotation_matrix).as_euler('ZYX')
    rx, ry, rz = euler_angles
    
    return np.array([px, py, pz, rx, ry, rz])
