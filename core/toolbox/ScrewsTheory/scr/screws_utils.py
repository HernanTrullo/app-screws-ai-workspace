# Copyright (C) 2025 Hernan Trullo
#
# This file is part of [screws theory toolbox].
#
# [screws ik] is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# [screws ik] is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Screws Theory Utilities - Core Functions
=========================================

Este módulo contiene las funciones fundamentales de la teoría de tornillos
para cinemática de robots, incluyendo:

- Transformaciones de twists y screws
- Exponencial de matrices
- Cinemática directa usando Product of Exponentials (POE)
- Jacobianos geométricos
- Utilidades de conversión

Autor: Hernan Trullo
Fecha: 2025
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def intersect_lines_3d(axes, points):
    """
    Calcula el punto de intersección de dos líneas 3D.
    
    Parámetros:
    -----------
    axes : ndarray (3, 2)
        Vectores de dirección de las dos líneas (columnas son x1 y x2)
    points : ndarray (3, 2)
        Puntos en las dos líneas (columnas son p1 y p2)
    
    Retorna:
    --------
    m : ndarray (3,)
        Punto de intersección o [inf, inf, inf] si las líneas son paralelas
    
    Notas:
    ------
    Usado en subproblemas de Paden-Kahan y Pardos-Gotor para encontrar
    intersecciones entre ejes de articulaciones.
    """
    c = points[:, 0]
    e = axes[:, 0]
    d = points[:, 1]
    f = axes[:, 1]
    
    g = d - c
    cfg = np.cross(f, g)
    cfe = np.cross(f, e)
    
    norm_cfe = np.linalg.norm(cfe)
    
    if norm_cfe == 0:
        return np.array([np.inf, np.inf, np.inf])
    elif np.dot(cfg, cfe) >= 0:
        return c + (np.linalg.norm(cfg) / norm_cfe) * e
    else:
        return c - (np.linalg.norm(cfg) / norm_cfe) * e


def axis2skew(w):
    """
    Genera una matriz antisimétrica desde un vector 3x1.
    
    Parámetros:
    -----------
    w : array-like (3,)
        Vector [a1, a2, a3]
    
    Retorna:
    --------
    ndarray (3, 3)
        Matriz antisimétrica tal que axis2skew(w) @ v = cross(w, v)
    
    Ejemplo:
    --------
    >>> w = np.array([1, 0, 0])
    >>> ws = axis2skew(w)
    >>> # ws @ [0, 1, 0] = [0, 0, 1] = cross([1,0,0], [0,1,0])
    """
    w = np.asarray(w).flatten()
    if w.shape[0] != 3:
        raise ValueError("Input vector must be a 3-element array")

    return np.array([
        [0,     -w[2],  w[1]],
        [w[2],   0,    -w[0]],
        [-w[1],  w[0],  0]
    ])


def expAxAng(AxAng):
    """
    Calcula la exponencial matricial de una representación eje-ángulo.
    
    Parámetros:
    -----------
    AxAng : array-like (4,)
        Vector [x, y, z, theta] donde:
        - [x, y, z] es el eje de rotación (normalizado)
        - theta es el ángulo de rotación en radianes
    
    Retorna:
    --------
    ndarray (3, 3)
        Matriz de rotación usando la fórmula de Rodrigues
    
    Fórmula:
    --------
    R = I + sin(θ)[ω] + (1 - cos(θ))[ω]²
    
    donde [ω] es la matriz antisimétrica del eje.
    """
    AxAng = np.asarray(AxAng).flatten()
    if AxAng.shape[0] != 4:
        raise ValueError("Input must be a 4-element vector [x, y, z, theta]")

    w = AxAng[:3]
    theta = AxAng[3]
    ws = axis2skew(w)

    I = np.eye(3)
    rotm = I + np.sin(theta) * ws + (1 - np.cos(theta)) * (ws @ ws)
    return rotm


def expScrew(TwMag):
    """
    Calcula la exponencial de un tornillo (screw).
    
    Parámetros:
    -----------
    TwMag : ndarray (7,) o (7, 1)
        Vector [v (3,), w (3,), theta] donde:
        - v: componente lineal del twist
        - w: componente angular del twist
        - theta: magnitud del movimiento
    
    Retorna:
    --------
    H : ndarray (4, 4)
        Matriz de transformación homogénea
    
    Casos:
    ------
    1. Si ||w|| = 0: Traslación pura
       H = [I  | v*theta]
           [0  |    1    ]
    
    2. Si ||w|| ≠ 0: Rotación (o screw general)
       H = [R  | p ]
           [0  | 1 ]
       donde R = exp([w]θ) y p = (I - R)(w × v)
    
    Notas:
    ------
    Esta es la función fundamental para FK usando Product of Exponentials.
    """
    TwMag = np.asarray(TwMag).flatten()
    v = TwMag[0:3]      # Componente "vee" del TWIST
    w = TwMag[3:6]      # Componente "omega" del TWIST
    t = TwMag[6]        # Magnitud "theta" del SCREW

    if np.linalg.norm(w) == 0:  # Traslación pura
        r = np.eye(3)
        p = v * t
    else:  # Rotación o screw general
        r = expAxAng(np.concatenate((w, [t])))
        p = (np.eye(3) - r) @ np.cross(w, v)
        # Para screw general (rotación + traslación a lo largo del eje):
        # p = (np.eye(3) - r) @ np.cross(w, v) + np.outer(w, w) @ v * t
        
    H = np.eye(4)
    H[0:3, 0:3] = r
    H[0:3, 3] = p
    return H


def joint2twist(Axis, Point, JointType):
    """
    Genera un twist desde parámetros geométricos de una articulación.
    
    Parámetros:
    -----------
    Axis : array-like (3,)
        Dirección del eje de la articulación (normalizado)
    Point : array-like (3,)
        Un punto en el eje de la articulación
    JointType : str
        'rot' para articulación rotacional
        'tra' para articulación traslacional
    
    Retorna:
    --------
    xi : ndarray (6, 1)
        Vector twist [v; w]
    
    Fórmulas:
    ---------
    - Rotacional: v = -axis × point, w = axis
    - Traslacional: v = axis, w = [0, 0, 0]
    
    Ejemplo:
    --------
    >>> # Articulación rotacional en Z en el origen
    >>> twist = joint2twist([0, 0, 1], [0, 0, 0], 'rot')
    >>> # twist = [[0], [0], [0], [0], [0], [1]]
    """
    Axis = np.asarray(Axis).flatten()
    Point = np.asarray(Point).flatten()

    if JointType == "rot":
        v = -np.cross(Axis, Point)
        w = Axis
        xi = np.concatenate((v, w))
    elif JointType == "tra":
        v = Axis
        w = np.array([0.0, 0.0, 0.0])
        xi = np.concatenate((v, w))
    else:
        xi = np.zeros(6)

    return xi.reshape(-1, 1)


def tform2adjoint(tform):
    """
    Convierte una matriz homogénea 4x4 a su representación adjunta 6x6.
    
    Parámetros:
    -----------
    tform : ndarray (4, 4)
        Matriz de transformación homogénea
    
    Retorna:
    --------
    Ad : ndarray (6, 6)
        Matriz adjunta
    
    Fórmula:
    --------
    Ad = [R      [p]R ]
         [0        R  ]
    
    donde [p] es la matriz antisimétrica de p.
    
    Notas:
    ------
    Usado para transformar twists entre marcos de referencia.
    """
    R = tform[0:3, 0:3]
    p = tform[0:3, 3]
    Ad = np.block([
        [R, axis2skew(p) @ R],
        [np.zeros((3, 3)), R]
    ])
    return Ad


def geo_jacobian_s(TwMag):
    """
    Calcula el Jacobiano geométrico en el marco espacial.
    
    Parámetros:
    -----------
    TwMag : ndarray (7, n)
        Matriz donde cada columna contiene:
        - 6 componentes del twist
        - 1 magnitud escalar (theta)
    
    Retorna:
    --------
    JstS : ndarray (6, n)
        Jacobiano geométrico espacial
    
    Fórmula:
    --------
    J_s = [ξ₁, Ad_{e^{[ξ₁]θ₁}}(ξ₂), Ad_{e^{[ξ₁]θ₁}e^{[ξ₂]θ₂}}(ξ₃), ...]
    
    Notas:
    ------
    El Jacobiano relaciona velocidades articulares con velocidad espacial:
    V_s = J_s * θ̇
    """
    n = TwMag.shape[1]
    JstS = TwMag[0:6, :].copy()
    PoE = expScrew(TwMag[:, 0])  # Primer exponencial

    for i in range(1, n):
        adj = tform2adjoint(PoE)
        JstS[:, i] = adj @ TwMag[0:6, i]
        PoE = PoE @ expScrew(TwMag[:, i])

    return JstS


def tform2eul(T, order='XYZ'):
    """
    Convierte una matriz de transformación a ángulos de Euler.
    
    Parámetros:
    -----------
    T : ndarray (4, 4)
        Matriz de transformación homogénea
    order : str, opcional
        Orden de los ángulos de Euler (default: 'XYZ')
    
    Retorna:
    --------
    ndarray (3,)
        Ángulos de Euler en radianes
    """
    rot = R.from_matrix(T[:3, :3])
    return rot.as_euler(order.lower(), degrees=False)


def forward_kinematics_poe(TwMag):
    """
    Cinemática directa usando Product of Exponentials (POE).
    
    Parámetros:
    -----------
    TwMag : ndarray (7, n)
        Cada columna es un vector twist-magnitud:
        - Primeros 6 elementos: twist (v, w)
        - Último elemento: magnitud (theta)
    
    Retorna:
    --------
    HstR : ndarray (4, 4)
        Matriz de transformación homogénea que representa la pose
        del efector final respecto al marco base
    
    Fórmula:
    --------
    T = e^{[ξ₁]θ₁} * e^{[ξ₂]θ₂} * ... * e^{[ξₙ]θₙ}
    
    Ejemplo:
    --------
    >>> # Robot 3R planar
    >>> Twist = np.array([[0, 0, 0],
    ...                   [0, 0, 0],
    ...                   [0, 0, 0],
    ...                   [0, 0, 0],
    ...                   [0, 0, 0],
    ...                   [1, 1, 1]])  # Todos en eje Z
    >>> thetas = np.array([np.pi/4, np.pi/4, 0])
    >>> TwMag = np.vstack((Twist, thetas))
    >>> T = forward_kinematics_poe(TwMag)
    
    Notas:
    ------
    - Esta función NO incluye la transformación home Hst0
    - Para FK completa: T_final = forward_kinematics_poe(TwMag) @ Hst0
    - Es la base para todos los cálculos de IK analítica
    """
    TwMag = np.atleast_2d(TwMag)
    if TwMag.ndim == 1:
        TwMag = TwMag.reshape(-1, 1)
    
    n = TwMag.shape[1]
    HstR = expScrew(TwMag[:, 0])  # Transformación inicial

    for i in range(1, n):
        HstR = HstR @ expScrew(TwMag[:, i])  # Multiplicación matricial

    return HstR


def validate_rotation_matrix(R, tolerance=1e-6):
    """
    Valida que una matriz sea una matriz de rotación válida.
    
    Parámetros:
    -----------
    R : ndarray (3, 3)
        Matriz a validar
    tolerance : float, opcional
        Tolerancia para las validaciones (default: 1e-6)
    
    Retorna:
    --------
    bool
        True si R es válida, False en caso contrario
    
    Validaciones:
    -------------
    1. R^T * R = I (ortogonalidad)
    2. det(R) = 1 (no reflexiones)
    """
    if R.shape != (3, 3):
        return False
    
    # Verificar ortogonalidad
    should_be_identity = R.T @ R
    if not np.allclose(should_be_identity, np.eye(3), atol=tolerance):
        return False
    
    # Verificar determinante
    if not np.isclose(np.linalg.det(R), 1.0, atol=tolerance):
        return False
    
    return True


def validate_homogeneous_matrix(H, tolerance=1e-6):
    """
    Valida que una matriz sea una transformación homogénea válida.
    
    Parámetros:
    -----------
    H : ndarray (4, 4)
        Matriz a validar
    tolerance : float, opcional
        Tolerancia para las validaciones
    
    Retorna:
    --------
    bool
        True si H es válida, False en caso contrario
    
    Validaciones:
    -------------
    1. Dimensión 4x4
    2. Última fila = [0, 0, 0, 1]
    3. Submatriz de rotación válida
    """
    if H.shape != (4, 4):
        return False
    
    # Verificar última fila
    if not np.allclose(H[3, :], [0, 0, 0, 1], atol=tolerance):
        return False
    
    # Verificar matriz de rotación
    R = H[:3, :3]
    if not validate_rotation_matrix(R, tolerance):
        return False
    
    return True
