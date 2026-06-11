import numpy as np


def mgd_scara(q1, q2, q3, q4):
    """
    Modelo geométrico directo del SCARA de cuatro ejes.
    
    Parámetros:
    -----------
    q1 : float
        Ángulo de la primera articulación (radianes)
    q2 : float
        Ángulo de la segunda articulación (radianes)
    q3 : float
        Ángulo de la tercera articulación (radianes)
    q4 : float
        Desplazamiento prismático de la cuarta articulación
    
    Retorna:
    --------
    x : numpy.ndarray
        Vector [xa, ya, za] con las coordenadas cartesianas del efector final
    """
    
    # Valores constantes:
    D2 = 0.5
    D3 = 0.3
    
    # Matriz de transformación 0T4 (modelo geométrico directo):
    TTT = np.array([
        [np.cos(q1+q2+q3), -np.sin(q1+q2+q3), 0, (D3*np.cos(q1+q2) + D2*np.cos(q1))],
        [np.sin(q1+q2+q3),  np.cos(q1+q2+q3), 0, (D3*np.sin(q1+q2) + D2*np.sin(q1))],
        [0, 0, 1, q4],
        [0, 0, 0, 1]
    ])
    
    # Valores de la cuarta columna:
    xa = TTT[0, 3]
    ya = TTT[1, 3]
    za = TTT[2, 3]
    
    x = np.array([xa, ya, za])
    
    return x
