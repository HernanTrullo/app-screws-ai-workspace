import numpy as np
from scipy.io import savemat
from tqdm import tqdm   # para barra de progreso
from scipy.spatial.transform import Rotation as R

# ---------------------------------------------------------------
# Cinemática directa UR5 (versión simplificada basada en tu función)
# ---------------------------------------------------------------
def MGD_UR5_propio(q):
    D3 = 0.425
    D4 = 0.39225
    R2 = 0.08920
    R3 = 0.11
    R4 = 0.09475
    R5 = 0.08250

    t1, t2, t3, t4, t5, t6 = q
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)

    # Posición
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))

    # Rotación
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

    euler = R.from_matrix(rotm).as_euler('zyx', degrees=False)
    return np.array([Px, Py, Pz, euler[0], euler[1], euler[2]])

# ---------------------------------------------------------------
# Función para generar un dataset
# ---------------------------------------------------------------
def generar_dataset(N, rango, modo='general'):
    """
    N: cantidad de muestras
    rango: tupla (min, max) de valores articulares
    modo: 'general', 'limitado' o 'codo_arriba'
    """
    Y = np.random.uniform(rango[0], rango[1], (N, 6))

    # Restricciones opcionales tipo "codo arriba"
    if modo == 'codo_arriba':
        # el codo arriba implica que t3 (codo) compense a t2, y el brazo esté extendido hacia arriba
        for i in range(N):
            Y[i, 2] = -abs(Y[i, 1])  # t3 inverso a t2
            Y[i, 1] = np.random.uniform(-np.pi/2, 0)  # brazo hacia abajo
            Y[i, 0] = np.random.uniform(-np.pi, np.pi) # base libre

    X = np.zeros((N, 6))
    for i in tqdm(range(N), desc=f"Generando modo {modo}"):
        X[i, :] = MGD_UR5_propio(Y[i, :])

    return X, Y

# ---------------------------------------------------------------
# Generación de los tres conjuntos
# ---------------------------------------------------------------
N = 1000000  # total de muestras (ajustar según memoria disponible)

# Puedes generar por separado si quieres más control
X1, Y1 = generar_dataset(N//3, (-np.pi, np.pi), 'general')
X2, Y2 = generar_dataset(N//3, (-np.pi/2, np.pi/2), 'limitado')
X3, Y3 = generar_dataset(N//3, (-np.pi/2, np.pi/2), 'codo_arriba')

# Combinar los tres
X_total = np.vstack((X1, X2, X3))
Y_total = np.vstack((Y1, Y2, Y3))

# ---------------------------------------------------------------
# Guardar en archivo .mat
# ---------------------------------------------------------------
savemat('UR5_dataset_total.mat', {'X': X1, 'Y': Y1})
savemat('UR5_dataset_limitado.mat', {'X': X2, 'Y': Y2})
savemat('UR5_dataset_codo_arriba.mat', {'X': X3, 'Y': Y3})
print("✅ Archivo 'UR5_dataset.mat' generado correctamente.")
print(f"Total de muestras: {X_total.shape[0]}")
