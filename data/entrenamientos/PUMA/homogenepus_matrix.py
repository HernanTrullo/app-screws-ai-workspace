import sympy as sp

def DH_transform(alpha, d, theta, r):
    """
    DH_transform Calcula la matriz de transformación homogénea
    T = DH_transform(alpha, d, theta, r) devuelve la matriz de
    transformación homogénea usando los parámetros de Denavit-Hartenberg.
    
    Parámetros:
    alpha: Angulo entre z-1, z a lo largo de x-1
    d: Distancia entre z-1, z a lo largo de x-1
    theta: Ángulo entre los ejes x-1, x a lo largo de z (Refleja la presencia de una articulacion rotoide)
    r: Distancia entre los ejes x.1, x a lo largo de z (Refeleja la presencia de una articulacion prismática)
    
    Devuelve:
    T: Matriz de transformación homogénea 4x4
    """
    # Calculamos los términos de la matriz
    Cth = sp.cos(theta)
    Sth = sp.sin(theta)
    Ca = sp.cos(alpha)
    Sa = sp.sin(alpha)
    
    # Definimos la matriz de transformación homogénea
    T = sp.Matrix([  [Cth, -Sth, 0, d],
                    [Ca*Sth, Ca*Cth, -Sa, -r*Sa],
                    [Sa*Sth, Sa*Cth, Ca, r*Ca],
                    [0, 0, 0, 1]])

    return T


def DH_transform_transpose(alpha, d, theta, r):
    """
    DH_transform_transpose_symbolic Calcula la matriz de transformación homogénea con parámetros simbólicos
    T = DH_transform_transpose_symbolic(alpha, d, theta, r) devuelve la matriz de
    transformación homogénea usando los parámetros de Denavit-Hartenberg con variables simbólicas.
    
    Parámetros:
    alpha: Angulo entre z-1, z a lo largo de x-1
    d: Distancia entre z-1, z a lo largo de x-1
    theta: Ángulo entre los ejes x-1, x a lo largo de z (Refleja la presencia de una articulacion rotoide)
    r: Distancia entre los ejes x.1, x a lo largo de z (Refeleja la presencia de una articulacion prismática
    
    Devuelve:
    T: Matriz de transformación homogénea 4x4 simbólica
    """
    # Calculamos los términos de la matriz
    Cth = sp.cos(theta)
    Sth = sp.sin(theta)
    Ca = sp.cos(alpha)
    Sa = sp.sin(alpha)
    
    # Definimos la matriz de rotación
    T = sp.Matrix([[Cth, Ca*Sth, Sa*Sth, -d*Cth],
                    [-Sth, Ca*Cth, Sa*Cth, d*Sth],
                    [0,-Sa , Ca, -r],
                    [0,0,0,1]])
    return T
