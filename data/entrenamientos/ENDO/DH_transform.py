import sympy as sp
from sympy import Matrix, sqrt, symbols, cos, sin, atan2
import numpy as np

def dh_transform(alpha, d, theta, r):
    """
    Calcula la matriz de transformación homogénea usando los parámetros DH.
    """
    Cth = sp.cos(theta)
    Sth = sp.sin(theta)
    Ca = sp.cos(alpha)
    Sa = sp.sin(alpha)

    T = sp.Matrix([
        [Cth, -Sth, 0, d],
        [Ca*Sth, Ca*Cth, -Sa, -r*Sa],
        [Sa*Sth, Sa*Cth, Ca, r*Ca],
        [0, 0, 0, 1]
    ])
    
    return T

def fk_5dof():
    """
    Retorna una función numérica que calcula la posición y orientación (ZYX) del efector final
    de un robot de 5DOF usando FK con DH modificado. D3 se fija como 0.3.
    """
    # Definimos variables simbólicas
    t1, t2, t3, R4, R5 = sp.symbols('t1 t2 t3 R4 R5')
    D3 = 0.3  # fijo

    # Tabla de parámetros DH: alpha, d, theta, r
    g_param = [
        (0,      0,   t1,   0),
        (-sp.pi/2, 0,   t2,   0),
        (-sp.pi/2, D3,  t3,   0),
        (-sp.pi/2, 0,   0,    R4),
        (0,       0,   0,    R5)
    ]

    # Inicializamos transformación total
    T = sp.eye(4)

    # Multiplicamos las transformaciones
    for alpha, d, theta, r in g_param:
        T_i = dh_transform(alpha, d, theta, r)
        T = sp.simplify(T * T_i)

    # Posición
    pos = T[:3, 3]

    # Orientación (ZYX)
    R = T[:3, :3]
    rotz = sp.atan2(R[1, 0], R[0, 0])
    roty = sp.atan2(-R[2, 0], sp.sqrt(R[2,1]**2 + R[2,2]**2))
    rotx = sp.atan2(R[2, 1], R[2, 2])

    # Resultado simbólico
    FK_sym = sp.Matrix([pos[0], pos[1], pos[2], rotx, roty, rotz])

    # Función numérica
    FK_func = sp.lambdify((t1, t2, t3, R4, R5), FK_sym, 'numpy')

    return FK_func

def fk_endo(t1, t2, t3, r4, r5):
    # Expresiones limpias
    sx = sin(t1)*sin(t3) + cos(t1)*cos(t2)*cos(t3)
    sy = cos(t2)*cos(t3)*sin(t1) - cos(t1)*sin(t3)
    sz = -cos(t3)*sin(t2)

    nx = cos(t1)*sin(t2)
    ny = sin(t1)*sin(t2)
    nz = cos(t2)

    ax = cos(t3)*sin(t1) - cos(t1)*cos(t2)*sin(t3)

    ay = -cos(t1)*cos(t3) - cos(t2)*sin(t1)*sin(t3)

    az = sin(t2)*sin(t3)

    px = (3*cos(t1)*cos(t2))/10 + r4*cos(t3)*sin(t1) + r5*cos(t3)*sin(t1) - r4*cos(t1)*cos(t2)*sin(t3) - r5*cos(t1)*cos(t2)*sin(t3)


    py = (3*cos(t2)*sin(t1))/10 - r4*cos(t1)*cos(t3) - r5*cos(t1)*cos(t3) - r4*cos(t2)*sin(t1)*sin(t3) - r5*cos(t2)*sin(t1)*sin(t3)


    pz = r4*sin(t2)*sin(t3) - (3*sin(t2))/10 + r5*sin(t2)*sin(t3)

    # Matriz de rotación: columnas s, n, a
    R = np.array([[sx, nx, ax],
                  [sy, ny, ay],
                  [sz, nz, az]])

    rotx = atan2(R[2,1], R[2,2])
    roty = atan2(-R[2,0], sqrt(R[2,1]**2 + R[2,2]**2))
    rotz = atan2(R[1,0], R[0,0])

    return px, py, pz, rotx, roty, rotz


fk = fk_5dof()

out1 = fk_endo(0.3, 0.3, 0.3, 0.1, 0.1)
out2 = fk(0.3, 0.3, 0.3, 0.1, 0.1)

print(out1)
print(out2)