import numpy as np
from scipy.spatial.transform import Rotation as R

def MGD_UR5_propio(q):
    # Parámetros del robot
    D3 = 0.425
    D4 = 0.39225
    R2 = 0.08920
    R3 = 0.11
    R4 = 0.09475
    R5 = 0.08250

    t1 = q[0]
    t2 = q[1]
    t3 = q[2]
    t4 = q[3]
    t5 = q[4]
    t6 = q[5]
    
    # Cálculo de senos y cosenos
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)

    # Cálculo de la posición
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))

    # Cálculo de la matriz de rotación
    sx = - S6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) - C6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)))
    sy = C6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5) - S6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3))
    sz = C5 * C6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3)) - S6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))
    nx = S6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2))) - C6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3))
    ny = -C6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - S6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5)
    nz = -C6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2)) - C5 * S6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))
    ax = S5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)) + C5 * S1
    ay = S5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) - C1 * C5
    az = S5 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))

    rotm = np.array([[sx, nx, ax],
                    [sy, ny, ay],
                    [sz, nz, az]])

    # Conversión de matriz de rotación a ángulos de Euler (ZYX)
    euler = R.from_matrix(rotm).as_euler('zyx', degrees=False)
    rx, ry, rz = euler

    # Salida
    salida = [Px, Py, Pz, rx, ry, rz]
    return salida   # primeros 4 ángulos articulares