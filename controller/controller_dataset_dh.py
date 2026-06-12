"""
Controlador para generación de datasets usando convención de Khalil & Kleinfinger (DH Modificada).

Este módulo genera datasets de configuraciones articulares (espacio de articulaciones)
a poses cartesianas (espacio de tarea) usando la convención modificada de Denavit-Hartenberg
según Khalil & Kleinfinger.

Convención: Rot(x, α) · Trans(x, d) · Rot(z, θ) · Trans(z, r)
Parámetros: [σ, α, d, θ, r] donde σ indica tipo (0=rotacional, 1=prismática)
"""

import numpy as np
import scipy.io as sio
from datetime import datetime
import json
import os
import re

from core.datasets import create_dataset_manifest


def transformation_matrix_khalil(alpha, d, theta, r):
    """
    Matriz de transformación según Khalil & Kleinfinger (DH Modificada).
    
    Transformación: Rot(x, α) · Trans(x, d) · Rot(z, θ) · Trans(z, r)
    
    Parameters:
        alpha: ángulo de rotación alrededor del eje X (radianes)
        d: traslación a lo largo del eje X (metros)
        theta: ángulo de rotación alrededor del eje Z (radianes)
        r: traslación a lo largo del eje Z (metros)
    
    Returns:
        T: matriz 4x4 de transformación homogénea
    """
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ct = np.cos(theta)
    st = np.sin(theta)
    
    T = np.array([
        [ct,       -st,        0,      d],
        [ca*st,    ca*ct,     -sa,  -r*sa],
        [sa*st,    sa*ct,      ca,   r*ca],
        [0,        0,          0,     1]
    ])
    
    return T


def forward_kinematics_khalil(dh_params):
    """
    Calcula la cinemática directa usando convención de Khalil & Kleinfinger.
    
    Parameters:
        dh_params: array (n_joints, 4) con [alpha, d, theta, r] para cada articulación
    
    Returns:
        T: matriz 4x4 de transformación homogénea final
    """
    T = np.eye(4)
    
    for i in range(len(dh_params)):
        alpha, d, theta, r = dh_params[i]
        T_i = transformation_matrix_khalil(alpha, d, theta, r)
        T = T @ T_i
    
    return T


def rotation_matrix_to_euler_zyx(R):
    """
    Convierte matriz de rotación a ángulos de Euler (ZYX convention).
    
    Parameters:
        R: Matriz de rotación 3x3
    
    Returns:
        roll, pitch, yaw en radianes
    """
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    
    singular = sy < 1e-6
    
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0
    
    return roll, pitch, yaw


def extract_pose_from_transform(T):
    """
    Extrae posición y orientación de una matriz de transformación homogénea.
    
    Parameters:
        T: matriz 4x4 de transformación homogénea
    
    Returns:
        pose: array [x, y, z, roll, pitch, yaw]
    """
    position = T[0:3, 3]
    rotation = T[0:3, 0:3]
    roll, pitch, yaw = rotation_matrix_to_euler_zyx(rotation)
    
    return np.array([position[0], position[1], position[2], roll, pitch, yaw])


def parse_dh_parameters(dh_parameters_dict):
    """
    Parsea los parámetros DH desde el diccionario de la GUI.
    Convención Khalil & Kleinfinger: [σ, α, d, θ, r]
    
    Parameters:
        dh_parameters_dict: dict con keys ['sigma', 'alpha', 'd', 'theta', 'r']
    
    Returns:
        dh_params: array (n_joints, 4) con [alpha, d, theta, r]
        joint_types: array (n_joints,) con [0=rot, 1=pris]
        symbolic_info: dict con información sobre variables simbólicas
    """
    n_joints = len(dh_parameters_dict['sigma'])
    
    # Arrays de parámetros DH Khalil: [alpha, d, theta, r]
    dh_params = np.zeros((n_joints, 4))
    joint_types = np.zeros(n_joints, dtype=int)
    
    # Información sobre variables simbólicas
    symbolic_info = {
        'has_symbolic': False,
        'symbolic_joints': [],  # índices de articulaciones con variables simbólicas
        'symbolic_params': {},  # {joint_index: ['d', 'theta', 'r']} qué parámetros son simbólicos
        'ranges': {},           # {var_name: (min, max)} rangos para cada variable
        'var_mapping': {}       # {var_name: (joint_index, param_type)} mapeo de variable a articulación
    }
    
    symbolic_pattern = re.compile(r"^(th|D|r|R)(\d+)$")
    
    for i in range(n_joints):
        # Extraer parámetros desde el diccionario
        sigma = int(dh_parameters_dict['sigma'][i])
        alpha_str = str(dh_parameters_dict['alpha'][i])
        d_str = str(dh_parameters_dict['d'][i])
        theta_str = str(dh_parameters_dict['theta'][i])
        r_str = str(dh_parameters_dict['r'][i])
        
        joint_types[i] = sigma
        
        # Parsear alpha (siempre numérico) - columna 0
        alpha = np.deg2rad(float(alpha_str))
        dh_params[i, 0] = alpha
        
        # Parsear d - columna 1
        d_match = symbolic_pattern.match(d_str)
        if d_match:
            symbolic_info['has_symbolic'] = True
            if i not in symbolic_info['symbolic_joints']:
                symbolic_info['symbolic_joints'].append(i)
            if i not in symbolic_info['symbolic_params']:
                symbolic_info['symbolic_params'][i] = []
            symbolic_info['symbolic_params'][i].append('d')
            # No asignar rango por defecto - se solicitará al usuario
            symbolic_info['var_mapping'][d_str] = (i, 'd')
            dh_params[i, 1] = 0  # Se llenará dinámicamente
        else:
            dh_params[i, 1] = float(d_str)
        
        # Parsear theta - columna 2
        theta_match = symbolic_pattern.match(theta_str)
        if theta_match:
            symbolic_info['has_symbolic'] = True
            if i not in symbolic_info['symbolic_joints']:
                symbolic_info['symbolic_joints'].append(i)
            if i not in symbolic_info['symbolic_params']:
                symbolic_info['symbolic_params'][i] = []
            symbolic_info['symbolic_params'][i].append('theta')
            # No asignar rango por defecto - se solicitará al usuario
            symbolic_info['var_mapping'][theta_str] = (i, 'theta')
            dh_params[i, 2] = 0  # Se llenará dinámicamente
        else:
            dh_params[i, 2] = np.deg2rad(float(theta_str))
        
        # Parsear r - columna 3
        r_match = symbolic_pattern.match(r_str)
        if r_match:
            symbolic_info['has_symbolic'] = True
            if i not in symbolic_info['symbolic_joints']:
                symbolic_info['symbolic_joints'].append(i)
            if i not in symbolic_info['symbolic_params']:
                symbolic_info['symbolic_params'][i] = []
            symbolic_info['symbolic_params'][i].append('r')
            # No asignar rango por defecto - se solicitará al usuario
            symbolic_info['var_mapping'][r_str] = (i, 'r')
            dh_params[i, 3] = 0  # Se llenará dinámicamente
        else:
            dh_params[i, 3] = float(r_str)
    
    return dh_params, joint_types, symbolic_info


def generate_joint_configuration(dh_params_template, joint_types, symbolic_info):
    """
    Genera una configuración articular aleatoria considerando variables simbólicas.
    Convención Khalil: [alpha, d, theta, r]
    
    Parameters:
        dh_params_template: plantilla de parámetros DH [alpha, d, theta, r]
        joint_types: tipos de articulaciones [0=rot, 1=pris]
        symbolic_info: información sobre variables simbólicas
    
    Returns:
        q: configuración articular (n_joints,) - valores que varían
        dh_params_instance: parámetros DH con valores simbólicos asignados
    """
    n_joints = len(joint_types)
    q = np.zeros(n_joints)
    dh_params_instance = dh_params_template.copy()
    
    # Si hay variables simbólicas, generar valores para ellas
    if symbolic_info['has_symbolic']:
        # Generar valores para cada variable simbólica
        symbolic_values = {}
        for var_name, range_or_value in symbolic_info['ranges'].items():
            # Si es tupla, es un rango (min, max); si no, es un valor único
            if isinstance(range_or_value, tuple):
                min_val, max_val = range_or_value
                symbolic_values[var_name] = np.random.uniform(min_val, max_val)
            else:
                # Valor único (usado para variables D)
                symbolic_values[var_name] = range_or_value
        
        # Asignar valores simbólicos a los parámetros DH correspondientes
        # Usar var_mapping para saber dónde va cada variable
        for var_name, (joint_idx, param_type) in symbolic_info['var_mapping'].items():
            value = symbolic_values[var_name]
            if param_type == 'd':
                dh_params_instance[joint_idx, 1] = value
            elif param_type == 'theta':
                dh_params_instance[joint_idx, 2] = value
            elif param_type == 'r':
                dh_params_instance[joint_idx, 3] = value
    
    # Generar configuración articular q[]
    # q[i] es el valor de la variable de articulación i
    for i in range(n_joints):
        if joint_types[i] == 0:  # Rotacional (σ=0)
            # θ es la variable de articulación
            # Si theta es simbólico, q[i] = valor ya generado
            # Si theta NO es simbólico, generar valor aleatorio adicional
            if i in symbolic_info.get('symbolic_params', {}) and 'theta' in symbolic_info['symbolic_params'][i]:
                # theta es simbólico, ya tiene el valor generado
                q[i] = dh_params_instance[i, 2]
            else:
                # theta es numérico (offset fijo), generar variación aleatoria
                q[i] = np.random.uniform(-np.pi, np.pi)
                # El valor final de theta es: offset + q[i]
                # Como no queremos modificar offset, solo guardamos q[i]
                # La FK usará dh_params_instance[i,2] + q[i] NO, solo usará dh_params_instance
                # Entonces necesitamos sumar al valor ya en dh_params_instance
                temp_val = dh_params_instance[i, 2]  # guardar offset
                dh_params_instance[i, 2] = temp_val + q[i]
                q[i] = q[i]  # q almacena la variación
        else:  # Prismática (σ=1)
            # d es la variable de articulación
            if i in symbolic_info.get('symbolic_params', {}) and 'd' in symbolic_info['symbolic_params'][i]:
                # d es simbólico, ya tiene el valor generado
                q[i] = dh_params_instance[i, 1]
            else:
                # d es numérico (offset fijo), generar variación aleatoria
                q[i] = np.random.uniform(0, 0.5)
                temp_val = dh_params_instance[i, 1]
                dh_params_instance[i, 1] = temp_val + q[i]
    
    return q, dh_params_instance


def _build_joint_ranges(joint_types, symbolic_info, custom_ranges):
    joint_ranges = {}
    custom_ranges = custom_ranges or {}

    for i, joint_type in enumerate(joint_types):
        symbolic_names = [
            var_name
            for var_name, (joint_idx, _param_type) in symbolic_info['var_mapping'].items()
            if joint_idx == i
        ]

        if symbolic_names:
            for var_name in symbolic_names:
                joint_ranges[var_name] = custom_ranges[var_name]
        elif joint_type == 0:
            joint_ranges[f"q{i + 1}"] = (-np.pi, np.pi)
        else:
            joint_ranges[f"q{i + 1}"] = (0.0, 0.5)

    return joint_ranges


def generate_dataset_dh_standard(
    dh_parameters_dict,
    num_samples=10000,
    progress_callback=None,
    custom_ranges=None,
    seed=None,
    return_manifest=False,
    robot_id="DH_CUSTOM",
):
    """
    Genera un dataset usando la convención de Khalil & Kleinfinger (DH Modificada).
    
    Parameters:
        dh_parameters_dict: dict con parámetros DH desde la GUI
        num_samples: número de muestras a generar
        progress_callback: función callback para reportar progreso
        custom_ranges: dict opcional con rangos personalizados {var_name: (min, max)}
    
    Returns:
        X: array (num_samples, 6) - Poses cartesianas [x, y, z, roll, pitch, yaw]
        Y: array (num_samples, n_joints) - Configuraciones articulares
    """
    # Parsear parámetros
    dh_params_template, joint_types, symbolic_info = parse_dh_parameters(dh_parameters_dict)
    
    # Si hay variables simbólicas y no se proporcionaron rangos personalizados, lanzar error
    if symbolic_info['has_symbolic']:
        if custom_ranges is None:
            var_names = list(symbolic_info['var_mapping'].keys())
            raise ValueError(
                f"Se detectaron {len(var_names)} variable(s) simbólica(s): {', '.join(var_names)}.\n"
                f"Debe proporcionar el parámetro 'custom_ranges' con los valores/rangos configurados."
            )
        
        # Verificar que custom_ranges tiene todas las variables necesarias
        missing_vars = []
        for var_name in symbolic_info['var_mapping'].keys():
            if var_name not in custom_ranges:
                missing_vars.append(var_name)
        
        if missing_vars:
            raise ValueError(
                f"Faltan valores/rangos para las siguientes variables: {', '.join(missing_vars)}.\n"
                f"custom_ranges proporcionado: {list(custom_ranges.keys())}"
            )
    
    # Asignar rangos personalizados a symbolic_info
    if custom_ranges is not None:
        symbolic_info['ranges'] = custom_ranges
    
    n_joints = len(joint_types)
    
    # Arrays para almacenar datos
    X_cartesian = []
    Y_articular = []

    if seed is not None:
        np.random.seed(seed)
    
    # Generar muestras
    for i in range(num_samples):
        # Generar configuración articular considerando simbólicos
        q, dh_params_instance = generate_joint_configuration(
            dh_params_template, joint_types, symbolic_info
        )
        
        # Calcular cinemática directa con Khalil & Kleinfinger
        T = forward_kinematics_khalil(dh_params_instance)
        
        # Extraer pose cartesiana [x, y, z, roll, pitch, yaw]
        pose = extract_pose_from_transform(T)
        
        # Almacenar datos
        X_cartesian.append(pose)
        Y_articular.append(q)
        
        # Reportar progreso
        if progress_callback and (i + 1) % max(1, num_samples // 100) == 0:
            progress = (i + 1) / num_samples * 100
            progress_callback(progress, i + 1, num_samples)
    
    X = np.array(X_cartesian, dtype=np.float32)
    Y = np.array(Y_articular, dtype=np.float32)
    
    if not return_manifest:
        return X, Y

    manifest = create_dataset_manifest(
        robot_id=robot_id,
        generator="generate_dataset_dh_standard",
        convention="Khalil_Kleinfinger_Modified_DH",
        num_samples=num_samples,
        joint_columns=[f"q{i + 1}" for i in range(n_joints)],
        joint_limits=_build_joint_ranges(joint_types, symbolic_info, custom_ranges),
        seed=seed,
        metadata={
            "symbolic_variables": list(symbolic_info['var_mapping'].keys()),
            "joint_types": joint_types.astype(int).tolist(),
        },
    )
    return X, Y, manifest


def save_dataset(X, Y, filename, project_path="data/data_articular_cartesiano", manifest=None):
    """
    Guarda el dataset en formato .mat en dos ubicaciones.
    
    Parameters:
        X: array de poses cartesianas
        Y: array de configuraciones articulares
        filename: nombre del archivo (sin extensión)
        project_path: ruta relativa en el proyecto
    
    Returns:
        tuple: (ruta_proyecto, ruta_documentos)
    """
    if not filename.endswith('.mat'):
        filename += '.mat'
    
    data = {
        'x': X,
        'y': Y,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'num_samples': X.shape[0],
        'num_joints': Y.shape[1],
        'method': 'Khalil_Kleinfinger_Modified_DH'
    }

    if manifest is not None:
        manifest_dict = manifest.to_dict() if hasattr(manifest, "to_dict") else dict(manifest)
        data['manifest_json'] = json.dumps(manifest_dict, ensure_ascii=False)
    
    # Ruta 1: Proyecto
    project_full_path = os.path.join(project_path, filename)
    os.makedirs(project_path, exist_ok=True)
    sio.savemat(project_full_path, data)
    
    # Ruta 2: Documentos
    documents_path = os.path.join(os.path.expanduser("~"), "Documents", "ScrewsTheory_IA_Datasets")
    os.makedirs(documents_path, exist_ok=True)
    documents_full_path = os.path.join(documents_path, filename)
    sio.savemat(documents_full_path, data)
    
    return project_full_path, documents_full_path


def generate_recommended_filename(dh_parameters_dict):
    """
    Genera un nombre de archivo recomendado basado en la configuración del robot.
    
    Parameters:
        dh_parameters_dict: dict con parámetros DH
    
    Returns:
        str: nombre de archivo recomendado
    """
    n_joints = len(dh_parameters_dict['sigma'])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Contar rotacionales y prismáticas
    n_rot = sum(1 for sigma in dh_parameters_dict['sigma'].values() if int(sigma) == 0)
    n_pris = n_joints - n_rot
    
    robot_type = f"{n_joints}DOF_{n_rot}R"
    if n_pris > 0:
        robot_type += f"{n_pris}P"
    
    filename = f"dataset_DH_{robot_type}_{timestamp}"
    
    return filename


def detect_symbolic_variables(dh_parameters_dict):
    """
    Detecta variables simbólicas en los parámetros DH.
    
    Parameters:
        dh_parameters_dict: dict con parámetros DH desde la GUI
    
    Returns:
        dict: {var_name: (joint_index, param_type)} o {} si no hay variables simbólicas
    """
    symbolic_pattern = re.compile(r"^(th|D|r|R)(\d+)$")
    symbolic_vars = {}
    
    n_joints = len(dh_parameters_dict['sigma'])
    
    for i in range(n_joints):
        # Verificar d
        d_str = str(dh_parameters_dict['d'][i])
        if symbolic_pattern.match(d_str):
            symbolic_vars[d_str] = (i, 'd')
        
        # Verificar theta
        theta_str = str(dh_parameters_dict['theta'][i])
        if symbolic_pattern.match(theta_str):
            symbolic_vars[theta_str] = (i, 'theta')
        
        # Verificar r
        r_str = str(dh_parameters_dict['r'][i])
        if symbolic_pattern.match(r_str):
            symbolic_vars[r_str] = (i, 'r')
    
    return symbolic_vars

