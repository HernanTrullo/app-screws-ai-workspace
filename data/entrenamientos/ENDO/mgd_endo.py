"""
Cinemática Directa (MGD) para el robot Endoscopio (ENDO).
Robot de 5 DOF (3 rotacionales + 2 prismáticos).
"""
import numpy as np
from numpy import sin, cos, sqrt, arctan2 as atan2


def MGD_ENDO(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa del robot ENDO (solo posición).
    
    Args:
        q: configuración articular [t1, t2, t3, r4, r5]
           t1, t2, t3 son ángulos (radianes)
           r4, r5 son desplazamientos prismáticos (metros)
    
    Returns:
        pose: [px, py, pz] posición cartesiana en metros
    """
    t1 = q[0]
    t2 = q[1]
    t3 = q[2]
    r4 = q[3]
    r5 = q[4]
    
    # Cálculo de la posición
    px = (3*cos(t1)*cos(t2))/10 + r4*cos(t3)*sin(t1) + r5*cos(t3)*sin(t1) - \
         r4*cos(t1)*cos(t2)*sin(t3) - r5*cos(t1)*cos(t2)*sin(t3)
    
    py = (3*cos(t2)*sin(t1))/10 - r4*cos(t1)*cos(t3) - r5*cos(t1)*cos(t3) - \
         r4*cos(t2)*sin(t1)*sin(t3) - r5*cos(t2)*sin(t1)*sin(t3)
    
    pz = r4*sin(t2)*sin(t3) - (3*sin(t2))/10 + r5*sin(t2)*sin(t3)
    
    return np.array([px, py, pz])


def MGD_ENDO_full(q: np.ndarray) -> np.ndarray:
    """
    Cinemática directa completa del robot ENDO (posición + orientación).
    
    Args:
        q: configuración articular [t1, t2, t3, r4, r5]
    
    Returns:
        pose: [px, py, pz, rx, ry, rz] posición + orientación (Euler XYZ)
    """
    t1 = q[0]
    t2 = q[1]
    t3 = q[2]
    r4 = q[3]
    r5 = q[4]
    
    # Componentes de la matriz de rotación
    sx = sin(t1)*sin(t3) + cos(t1)*cos(t2)*cos(t3)
    sy = cos(t2)*cos(t3)*sin(t1) - cos(t1)*sin(t3)
    sz = -cos(t3)*sin(t2)

    nx = cos(t1)*sin(t2)
    ny = sin(t1)*sin(t2)
    nz = cos(t2)

    ax = cos(t3)*sin(t1) - cos(t1)*cos(t2)*sin(t3)
    ay = -cos(t1)*cos(t3) - cos(t2)*sin(t1)*sin(t3)
    az = sin(t2)*sin(t3)

    # Posición
    px = (3*cos(t1)*cos(t2))/10 + r4*cos(t3)*sin(t1) + r5*cos(t3)*sin(t1) - \
         r4*cos(t1)*cos(t2)*sin(t3) - r5*cos(t1)*cos(t2)*sin(t3)
    
    py = (3*cos(t2)*sin(t1))/10 - r4*cos(t1)*cos(t3) - r5*cos(t1)*cos(t3) - \
         r4*cos(t2)*sin(t1)*sin(t3) - r5*cos(t2)*sin(t1)*sin(t3)
    
    pz = r4*sin(t2)*sin(t3) - (3*sin(t2))/10 + r5*sin(t2)*sin(t3)

    # Matriz de rotación
    R_matrix = np.array([[sx, nx, ax],
                         [sy, ny, ay],
                         [sz, nz, az]])

    # Ángulos de Euler (XYZ)
    rotx = atan2(R_matrix[2,1], R_matrix[2,2])
    roty = atan2(-R_matrix[2,0], sqrt(R_matrix[2,1]**2 + R_matrix[2,2]**2))
    rotz = atan2(R_matrix[1,0], R_matrix[0,0])

    return np.array([px, py, pz, rotx, roty, rotz])
