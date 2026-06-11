from ..scr.utlis import expScrew
import numpy as np
from scipy.spatial.transform import Rotation as R
import sympy as sp

def ForwardKinematicsPOE(TwMag):
    """
    Forward Kinematics using Product Of Exponentials (POE) formula.
    
    Parameters:
        TwMag : ndarray (7, n)
            For each joint/link:
            - first 6 rows: twist vector [v; w]
            - last row: magnitude of motion (theta for rot, d for tra)
    
    Returns:
        HstR : ndarray (4, 4)
            Homogeneous transformation matrix of end-effector pose.
    """
    HstR = expScrew(TwMag[:, 0])
    for i in range(1, TwMag.shape[1]):
        HstR = HstR @ expScrew(TwMag[:, i])
    return HstR

def ForwardKinematicDHParameter(DhParameter):
    """
    Calcula la cinemática directa de un robot serial.

    Parámetros:
    - params: lista o array de n x 5, donde cada fila es [alpha, d, theta, r, omega] de cada eslabón

    Retorna:
    - T_final: matriz 4x4 que representa la transformación final desde la base hasta el efector final
    """
    T0_1 = transformation_matrix(*DhParameter[0])  # Calculamos explícitamente ^0T1
    T_final = T0_1

    for i, joint in enumerate(DhParameter[1:]):  # Iteramos desde el eslabón 2 en adelante
        T_j = transformation_matrix(*joint)
        T_final = T_final @ T_j  # Multiplicación acumulativa

    return T_final

def transformation_matrix(alpha, d, theta, r, omega=0):
    """
    Calcula la matriz de transformación homogénea ^{j-1}T_j basada en los parámetros dados.

    Parámetros:
    - alpha: ángulo de rotación alrededor del eje X (en radianes)
    - d: traslación a lo largo del eje X después de Rot(x, alpha)
    - theta: ángulo de rotación alrededor del eje Z (en radianes)
    - r: traslación adicional a lo largo del eje Z después de Rot(z, theta)

    Retorna:
    - T: matriz 4x4 de transformación homogénea
    """
    # Precalcular senos y cosenos
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ct = np.cos(theta)
    st = np.sin(theta)

    # Definir la matriz homogénea ^{j-1}T_j según la fórmula dada
    T = np.array([
        [ct,       -st,        0,      d],
        [ca*st,    ca*ct,     -sa,  -r*sa],
        [sa*st,    sa*ct,      ca,   r*ca],
        [0,        0,          0,     1]
    ])

    return T

def detect_rotation_axis(R_mat):
    """
    Detección del eje de rotación y cálculo del ángulo usando scipy.
    
    Suposición: 
    - La matriz representa una rotación pura sobre uno de los ejes principales (X, Y o Z).
    - Una fila y columna completas de la matriz serán ceros dependiendo del eje de rotación.
    
    Parámetros:
    - R_mat: numpy.ndarray de tamaño 3x3 que representa la matriz de rotación.
    
    Retorna:
    - eje: 'x', 'y' o 'z' según el eje sobre el cual ocurre la rotación.
    - theta: ángulo de rotación en radianes.
    - theta_deg: ángulo de rotación en grados.
    """
    
    axes = ['x', 'y', 'z']  # Etiquetas de los ejes
    axes_values = [[1,0,0],[0,1,0],[0,0,1]]
        
    for i in range(3):
        row_is_zero = np.allclose(R_mat[i, :], 1e-10)
        col_is_zero = np.allclose(R_mat[:, i], 1e-10)
        if row_is_zero and col_is_zero:
            axis = axes[i]
            # Crear rotación usando scipy
            r = R.from_matrix(R_mat)
            
            # Elegimos el sistema de ángulos según el eje detectado
            if axis == 'z':
                angle = r.as_euler('zxy', degrees=False)[0]
            elif axis == 'y':
                angle = r.as_euler('yxz', degrees=False)[0]
            elif axis == 'x':
                angle = r.as_euler('xyz', degrees=False)[0]
            
            return axes_values[i], angle

    return "Not a pure rotation about X, Y or Z axis", None

def detect_translation_axis(translation_vector):
    """
    Detección del eje de traslación a partir de un vector de traslación [x, y, z].
    
    Suposición:
    - Solo uno de los valores será distinto de cero, los otros serán ceros.
    
    Parámetros:
    - translation_vector: lista o numpy.ndarray de tamaño 3 con [x, y, z]
    
    Retorna:
    - eje: numpy array [1,0,0], [0,1,0] o [0,0,1] según el eje donde ocurre la traslación.
    - valor: el valor de la traslación sobre ese eje.
    """
    
    axes = [np.array([1.0,0.0,0.0]), np.array([0.0,1.0,0.0]), np.array([0.0,0.0,1.0])]
    translation_vector = np.array(translation_vector)
    
    for i in range(3):
        if not np.isclose(translation_vector[i], 1e-10):
            return axes[i], translation_vector[i]
    
    return np.array([0.0, 0.0, 0.0]), None


def extract_twist_parameters(dh_parameters, dh_parameters_init):
    """
    Extrae los puntos (Point), ejes (Axis) y tipos de articulación (Joint) a partir de parámetros DH extendidos.

    Parámetros:
    -----------
    dh_parameters : ndarray (n x 5)
        Matriz donde cada fila representa [alpha, d, theta, r, tipo] para una articulación.

    Retorna:
    --------
    Point : ndarray (3 x n)
        Posición de cada articulación en la configuración inicial.
    
    Axis : ndarray (3 x n)
        Ejes de movimiento (unitarios), ya sea rotación o traslación.
    
    Joint : list of str
        Lista con los tipos de articulación: 'rot' o 'tra'.
    """
    num_articulaciones = dh_parameters.shape[0]

    # Configuración inicial: todas las articulaciones en 0
    #dh_parameters_init = dh_parameters.copy()
    #dh_parameters_init[:, [2, 3]] = 0
    T_init = ForwardKinematicDHParameter(dh_parameters_init)

    # Extraer posiciones de las articulaciones (Point)
    q_points = []
    for i in range(num_articulaciones):
        T_ = ForwardKinematicDHParameter(dh_parameters_init[0:i+1])
        q_points.append(T_[0:3, 3])
    Point = np.column_stack(q_points)

    # Extraer ejes de movimiento (Axis)
    Axis = []
    for i in range(num_articulaciones):
        gama_i = dh_parameters[i, 4]
        dh_param_move = dh_parameters_init.copy()
        if gama_i == 0:  # rotacional
            dh_param_move[i, 2] = dh_parameters[i, 2]
            T_ = ForwardKinematicDHParameter(dh_param_move)
            T_dif = T_ - T_init
            axis, _ = detect_rotation_axis(T_dif[0:3, 0:3])
        else:  # prismática
            dh_param_move[i, 3] = dh_parameters[i, 3]
            T_ = ForwardKinematicDHParameter(dh_param_move)
            T_dif = T_ - T_init
            axis, _ = detect_translation_axis(T_dif[0:3, 3])
        Axis.append(axis)
    Axis = np.column_stack(Axis)

    # Tipos de articulaciones
    Joint = ['rot' if fila[4] == 0 else 'tra' for fila in dh_parameters]

    return Point, Axis, Joint


def transform_matrix_sym(alpha, d, theta, r):
    """
    Matriz de transformación homogénea simbólica basada en la convención:
    Rot(x, alpha) · Trans(x, d) · Rot(z, theta) · Trans(z, r)
    """
    C_theta = sp.cos(theta)
    S_theta = sp.sin(theta)
    C_alpha = sp.cos(alpha)
    S_alpha = sp.sin(alpha)

    T = sp.Matrix([
        [C_theta, -S_theta,         0,        d],
        [C_alpha*S_theta, C_alpha*C_theta, -S_alpha, -r*S_alpha],
        [S_alpha*S_theta, S_alpha*C_theta,  C_alpha,  r*C_alpha],
        [0,                0,               0,         1]
    ])
    return T

def forward_kinematics_from_dh_sym(dh_parameters):
    """
    Calcula la cinemática directa simbólica a partir de la tabla DH modificada (N x 4),
    donde cada fila es: [alpha, d, theta, r]
    
    Parámetros:
        dh_parameters: np.array de forma (n, 4)
    
    Retorna:
        T: Matriz de transformación homogénea simbólica desde 0 hasta n
    """
    T_total = sp.eye(4)

    for i, row in enumerate(dh_parameters):
        alpha_i, d_i, theta_i, r_i = row

        # Convertir a símbolo si es necesario (por ejemplo: Mag[i] = sp.Symbol(f'q{i+1}'))
        alpha_i = deg2rad_symbolic(alpha_i)
        d_i     = sp.sympify(d_i)
        theta_i = deg2rad_symbolic(theta_i)
        r_i     = sp.sympify(r_i)

        T_i = transform_matrix_sym(alpha_i, d_i, theta_i, r_i)
        T_total = T_total * T_i

    return sp.simplify(sp.nsimplify(T_total, rational=True))

def deg2rad_symbolic(value):
    try:
        # Intentar convertir a número primero (float o int)
        num = float(value)
        return sp.nsimplify(sp.rad(num), rational=True)
    except ValueError:
        # Si no se puede convertir, devolver como símbolo
        return sp.sympify(value)