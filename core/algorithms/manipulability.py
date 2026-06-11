#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo para cálculo de manipulabilidad usando Teoría de Screws

Este módulo implementa el índice de manipulabilidad de Yoshikawa generalizado:

Para robots con 6 DOF completos:
    w = sqrt(det(J * J^T))

Para robots con restricciones de movimiento (< 6 DOF efectivos):
    w = producto de valores singulares no nulos del jacobiano

La segunda formulación se obtiene detectando automáticamente las filas
activas del jacobiano espacial (6 x n) y calculando el producto de los
valores singulares no nulos, lo cual es equivalente a sqrt(det(J*J^T))
para jacobianos cuadrados y full-rank.

Donde J es el jacobiano geométrico espacial del robot.

Autor: Hernan Trullo
Fecha: 1 de diciembre de 2025
"""

import numpy as np
import sys
import os

# Importar funciones de screws
try:
    from core.toolbox.ScrewsTheory.scr.Screws_ik.screws_code import geo_jacobian_s
except ImportError:
    # Fallback para cuando se ejecuta desde otros directorios
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
    sys.path.insert(0, project_root)
    from core.toolbox.ScrewsTheory.scr.Screws_ik.screws_code import geo_jacobian_s


def compute_manipulability(theta, twist_matrix, method='yoshikawa', return_jacobian=False):
    """
    Calcula el índice de manipulabilidad de Yoshikawa para una configuración dada.
    
    El índice de manipulabilidad de Yoshikawa mide la capacidad del robot para moverse
    en todas las direcciones del espacio cartesiano. Un valor alto indica buena 
    destreza, mientras que valores cercanos a cero indican proximidad a singularidades.
    
    Parámetros
    ----------
    theta : np.ndarray
        Vector de ángulos articulares en radianes. Shape: (n,) donde n es el número de articulaciones.
    
    twist_matrix : np.ndarray
        Matriz de twists del robot en el marco espacial. Shape: (6, n).
        Cada columna representa el twist (xi) de una articulación.
    
    method : str, optional (default='yoshikawa')
        Método de cálculo de manipulabilidad:
        - 'yoshikawa': w = sqrt(det(J * J^T))
        - 'condition_number': w = sigma_min / sigma_max (inverso del número de condición)
        - 'min_singular_value': w = sigma_min
    
    return_jacobian : bool, optional (default=False)
        Si True, retorna también el jacobiano geométrico espacial.
    
    Retorna
    -------
    manipulability : float
        Índice de manipulabilidad. Valores típicos:
        - w > 0.5: Buena manipulabilidad
        - 0.1 < w < 0.5: Manipulabilidad moderada
        - w < 0.1: Baja manipulabilidad (cerca de singularidad)
        - w ≈ 0: Configuración singular
    
    jacobian : np.ndarray (opcional)
        Jacobiano geométrico espacial. Shape: (6, n).
        Solo se retorna si return_jacobian=True.
    
    Excepciones
    -----------
    ValueError
        Si las dimensiones de theta y twist_matrix no son consistentes.
    
    Ejemplos
    --------
    >>> theta = np.array([0, np.pi/4, 0, 0, 0, 0])
    >>> twist = np.random.randn(6, 6)  # Matriz de twists del robot
    >>> w = compute_manipulability(theta, twist)
    >>> print(f"Manipulabilidad: {w:.4f}")
    
    >>> # Con retorno del jacobiano
    >>> w, J = compute_manipulability(theta, twist, return_jacobian=True)
    >>> print(f"Manipulabilidad: {w:.4f}, Jacobiano shape: {J.shape}")
    
    Notas
    -----
    - El jacobiano se calcula usando la función geo_jacobian_s() de la toolbox de screws.
    - Para robots con restricciones (movimiento planar, sin ciertos DOF), el módulo
      detecta automáticamente las filas activas del jacobiano y calcula la manipulabilidad
      como el producto de valores singulares no nulos.
    - Este enfoque generaliza el índice de Yoshikawa a robots no completamente actuados.
    - Para robots con articulaciones prismáticas, el twist debe estar correctamente definido.
    - El método de Yoshikawa es invariante a la parametrización del espacio cartesiano.
    
    Referencias
    -----------
    [1] Yoshikawa, T. (1985). Manipulability of robotic mechanisms. 
        The International Journal of Robotics Research, 4(2), 3-9.
    """
    # Validación de entrada
    if theta.shape[0] != twist_matrix.shape[1]:
        raise ValueError(
            f"Inconsistencia dimensional: theta tiene {theta.shape[0]} elementos "
            f"pero twist_matrix tiene {twist_matrix.shape[1]} columnas."
        )
    
    # Construir TwMag: [Twist; theta]
    # TwMag shape: (7, n) donde las primeras 6 filas son el twist y la última es theta
    TwMag = np.vstack([twist_matrix, theta])
    
    # Calcular jacobiano geométrico espacial
    try:
        jacobian = geo_jacobian_s(TwMag)
    except Exception as e:
        raise RuntimeError(f"Error al calcular el jacobiano: {str(e)}")
    
    # Obtener número de DOF
    n_dof = theta.shape[0]
    
    # Determinar filas activas del jacobiano (filas que no son idénticamente cero)
    # Esto es importante para robots con restricciones de movimiento (planares, etc.)
    row_norms = np.linalg.norm(jacobian, axis=1)
    active_rows = row_norms > 1e-10  # Umbral para considerar una fila como activa
    active_indices = np.where(active_rows)[0]
    
    # Usar solo las filas activas del jacobiano
    jacobian_reduced = jacobian[active_indices, :]
    
    # Calcular manipulabilidad según el método seleccionado
    if method == 'yoshikawa':
        # Método de Yoshikawa generalizado para robots con restricciones:
        # w = sqrt(det(J * J^T)) si J es cuadrado
        # w = producto de valores singulares no nulos si J no es cuadrado
        
        # Calcular valores singulares
        singular_values = np.linalg.svd(jacobian_reduced, compute_uv=False)
        
        # Filtrar valores singulares no nulos (umbral numérico)
        nonzero_sv = singular_values[singular_values > 1e-10]
        
        # Manipulabilidad = producto de valores singulares no nulos
        if len(nonzero_sv) > 0:
            manipulability = np.prod(nonzero_sv)
        else:
            manipulability = 0.0
        
    elif method == 'condition_number':
        # Inverso del número de condición: w = sigma_min / sigma_max
        singular_values = np.linalg.svd(jacobian_reduced, compute_uv=False)
        sigma_min = np.min(singular_values)
        sigma_max = np.max(singular_values)
        
        if sigma_max < 1e-10:
            manipulability = 0.0
        else:
            manipulability = sigma_min / sigma_max
            
    elif method == 'min_singular_value':
        # Valor singular mínimo
        singular_values = np.linalg.svd(jacobian_reduced, compute_uv=False)
        manipulability = np.min(singular_values)
        
    else:
        raise ValueError(
            f"Método '{method}' no reconocido. "
            f"Opciones válidas: 'yoshikawa', 'condition_number', 'min_singular_value'"
        )
    
    if return_jacobian:
        return manipulability, jacobian
    else:
        return manipulability


def compute_manipulability_batch(theta_batch, twist_matrix, method='yoshikawa'):
    """
    Calcula la manipulabilidad para un lote de configuraciones.
    
    Parámetros
    ----------
    theta_batch : np.ndarray
        Matriz de ángulos articulares. Shape: (N, n) donde N es el número de 
        configuraciones y n es el número de articulaciones.
    
    twist_matrix : np.ndarray
        Matriz de twists del robot. Shape: (6, n).
    
    method : str, optional (default='yoshikawa')
        Método de cálculo de manipulabilidad (ver compute_manipulability).
    
    Retorna
    -------
    manipulabilities : np.ndarray
        Vector de índices de manipulabilidad. Shape: (N,).
    
    Ejemplos
    --------
    >>> theta_batch = np.random.randn(100, 6)  # 100 configuraciones de 6 DOF
    >>> twist = np.random.randn(6, 6)
    >>> w_batch = compute_manipulability_batch(theta_batch, twist)
    >>> print(f"Manipulabilidad promedio: {np.mean(w_batch):.4f}")
    """
    N = theta_batch.shape[0]
    manipulabilities = np.zeros(N)
    
    for i in range(N):
        try:
            manipulabilities[i] = compute_manipulability(
                theta_batch[i], 
                twist_matrix, 
                method=method, 
                return_jacobian=False
            )
        except Exception as e:
            # En caso de error, asignar NaN
            manipulabilities[i] = np.nan
            print(f"Warning: Error calculando manipulabilidad para configuración {i}: {e}")
    
    return manipulabilities


def is_near_singularity(theta, twist_matrix, threshold=0.01):
    """
    Determina si una configuración está cerca de una singularidad.
    
    Parámetros
    ----------
    theta : np.ndarray
        Vector de ángulos articulares en radianes. Shape: (n,).
    
    twist_matrix : np.ndarray
        Matriz de twists del robot. Shape: (6, n).
    
    threshold : float, optional (default=0.01)
        Umbral de manipulabilidad por debajo del cual se considera singularidad.
    
    Retorna
    -------
    is_singular : bool
        True si la configuración está cerca de una singularidad, False en caso contrario.
    
    manipulability : float
        Valor de manipulabilidad calculado.
    
    Ejemplos
    --------
    >>> theta = np.array([0, np.pi/2, 0, 0, 0, 0])
    >>> twist = np.random.randn(6, 6)
    >>> is_sing, w = is_near_singularity(theta, twist, threshold=0.05)
    >>> if is_sing:
    ...     print(f"¡Configuración singular! w = {w:.6f}")
    """
    manipulability = compute_manipulability(theta, twist_matrix, method='yoshikawa')
    is_singular = manipulability < threshold
    
    return is_singular, manipulability


def get_manipulability_statistics(theta_batch, twist_matrix):
    """
    Calcula estadísticas de manipulabilidad para un conjunto de configuraciones.
    
    Parámetros
    ----------
    theta_batch : np.ndarray
        Matriz de ángulos articulares. Shape: (N, n).
    
    twist_matrix : np.ndarray
        Matriz de twists del robot. Shape: (6, n).
    
    Retorna
    -------
    stats : dict
        Diccionario con estadísticas:
        - 'mean': Media de manipulabilidad
        - 'median': Mediana
        - 'std': Desviación estándar
        - 'min': Valor mínimo
        - 'max': Valor máximo
        - 'min_idx': Índice de la configuración con menor manipulabilidad
        - 'max_idx': Índice de la configuración con mayor manipulabilidad
        - 'num_singular': Número de configuraciones cerca de singularidad (w < 0.01)
    
    Ejemplos
    --------
    >>> theta_batch = np.random.randn(200, 6)
    >>> twist = np.random.randn(6, 6)
    >>> stats = get_manipulability_statistics(theta_batch, twist)
    >>> print(f"Media: {stats['mean']:.4f}, Min: {stats['min']:.4f}, Max: {stats['max']:.4f}")
    """
    manipulabilities = compute_manipulability_batch(theta_batch, twist_matrix)
    
    # Filtrar NaN si existen
    valid_manip = manipulabilities[~np.isnan(manipulabilities)]
    
    stats = {
        'mean': np.mean(valid_manip),
        'median': np.median(valid_manip),
        'std': np.std(valid_manip),
        'min': np.min(valid_manip),
        'max': np.max(valid_manip),
        'min_idx': np.argmin(manipulabilities),
        'max_idx': np.argmax(manipulabilities),
        'num_singular': np.sum(valid_manip < 0.01),
        'num_valid': len(valid_manip),
        'num_invalid': np.sum(np.isnan(manipulabilities))
    }
    
    return stats


if __name__ == "__main__":
    """
    Ejemplo de uso del módulo de manipulabilidad.
    """
    print("="*60)
    print("EJEMPLO DE USO: Módulo de Manipulabilidad")
    print("="*60)
    
    # Crear robot de ejemplo (6 DOF)
    n_joints = 6
    twist_matrix = np.random.randn(6, n_joints)
    
    # Configuración de ejemplo
    theta = np.array([0, np.pi/4, -np.pi/4, 0, np.pi/6, 0])
    
    # Calcular manipulabilidad
    w = compute_manipulability(theta, twist_matrix)
    print(f"\nManipulabilidad (Yoshikawa): {w:.6f}")
    
    # Con jacobiano
    w, J = compute_manipulability(theta, twist_matrix, return_jacobian=True)
    print(f"Jacobiano shape: {J.shape}")
    
    # Verificar singularidad
    is_sing, w = is_near_singularity(theta, twist_matrix, threshold=0.05)
    print(f"\n¿Cerca de singularidad? {is_sing}")
    print(f"Manipulabilidad: {w:.6f}")
    
    # Calcular para lote de configuraciones
    print("\n" + "="*60)
    print("ANÁLISIS DE LOTE")
    print("="*60)
    
    N = 100
    theta_batch = np.random.uniform(-np.pi/2, np.pi/2, (N, n_joints))
    
    stats = get_manipulability_statistics(theta_batch, twist_matrix)
    print(f"\nEstadísticas para {N} configuraciones:")
    print(f"  Media:    {stats['mean']:.6f}")
    print(f"  Mediana:  {stats['median']:.6f}")
    print(f"  Std Dev:  {stats['std']:.6f}")
    print(f"  Mínimo:   {stats['min']:.6f}")
    print(f"  Máximo:   {stats['max']:.6f}")
    print(f"  Singulares (w < 0.01): {stats['num_singular']}")
    
    print("\n" + "="*60)
    print("✅ Módulo de manipulabilidad listo para usar")
    print("="*60)
