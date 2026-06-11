import numpy as np
import scipy.io as sio
from datetime import datetime
import os
import shutil
from controller.controller_screws import build_dh_array, return_dh_parameter_and_init
from core.toolbox.ScrewsTheory.scr.forward_kinematic import ForwardKinematicsPOE, ForwardKinematicDHParameter, extract_twist_parameters
from core.toolbox.ScrewsTheory.scr.utlis import joint2twist


def generate_dataset(dh_parameters_dict, num_samples=10000, progress_callback=None):
    """
    Genera un dataset de configuraciones articulares y poses cartesianas.
    
    Parameters:
        dh_parameters_dict: Diccionario con parámetros DH del robot
        num_samples: Número de muestras a generar
        progress_callback: Función callback para reportar progreso (opcional)
    
    Returns:
        X: Array (num_samples, 6) - Poses cartesianas [x, y, z, roll, pitch, yaw]
        Y: Array (num_samples, n_joints) - Configuraciones articulares
    """
    # Construir array de parámetros DH
    dh_parameter, mag_variables, _ = build_dh_array(dh_parameters_dict)
    dh_parameter_float, dh_parameter_init, _ = return_dh_parameter_and_init(dh_parameter)
    
    n_joints = len(dh_parameter)
    
    # Extraer información de twist
    Point, Axis, Joint = extract_twist_parameters(dh_parameter_float, dh_parameter_init)
    Hst0 = ForwardKinematicDHParameter(dh_parameter_init)
    
    # Calcular los twists
    Twist = np.zeros((6, n_joints))
    for i in range(n_joints):
        Twist[:, i] = joint2twist(Axis[:, i], Point[:, i], Joint[i])
    
    # Arrays para almacenar datos
    X_cartesian = []
    Y_articular = []
    
    # Generar muestras aleatorias
    for i in range(num_samples):
        # Generar configuración articular aleatoria
        q = np.zeros(n_joints)
        for j in range(n_joints):
            if Joint[j] == 'rot':
                # Articulación rotacional: -π a π
                q[j] = np.random.uniform(-np.pi, np.pi)
            else:
                # Articulación prismática: 0 a 0.5 metros
                q[j] = np.random.uniform(0, 0.5)
        
        # Calcular cinemática directa con Screws Theory
        TwMag = np.vstack((Twist, q))
        HstR = ForwardKinematicsPOE(TwMag)
        pose_final = HstR @ Hst0
        
        # Extraer posición y orientación
        position = pose_final[0:3, 3]  # [x, y, z]
        
        # Extraer ángulos de Euler (roll, pitch, yaw) de la matriz de rotación
        R = pose_final[0:3, 0:3]
        roll, pitch, yaw = rotation_matrix_to_euler(R)
        
        # Almacenar datos
        X_cartesian.append([position[0], position[1], position[2], roll, pitch, yaw])
        Y_articular.append(q)
        
        # Reportar progreso
        if progress_callback and (i + 1) % max(1, num_samples // 100) == 0:
            progress = (i + 1) / num_samples * 100
            progress_callback(progress, i + 1, num_samples)
    
    X = np.array(X_cartesian, dtype=np.float32)
    Y = np.array(Y_articular, dtype=np.float32)
    
    return X, Y


def rotation_matrix_to_euler(R):
    """
    Convierte una matriz de rotación a ángulos de Euler (ZYX convention).
    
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


def save_dataset(X, Y, filename, project_path="data/data_articular_cartesiano"):
    """
    Guarda el dataset en formato .mat en dos ubicaciones:
    1. En la carpeta del proyecto
    2. En Documentos del usuario
    
    Parameters:
        X: Array de poses cartesianas
        Y: Array de configuraciones articulares
        filename: Nombre del archivo (sin extensión)
        project_path: Ruta relativa en el proyecto
    
    Returns:
        tuple: (ruta_proyecto, ruta_documentos)
    """
    # Asegurar que el nombre tenga extensión .mat
    if not filename.endswith('.mat'):
        filename += '.mat'
    
    # Crear diccionario de datos
    data = {
        'x': X,
        'y': Y,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'num_samples': X.shape[0],
        'num_joints': Y.shape[1]
    }
    
    # Ruta 1: Proyecto
    project_full_path = os.path.join(project_path, filename)
    os.makedirs(project_path, exist_ok=True)
    sio.savemat(project_full_path, data)
    
    # Ruta 2: Documentos del usuario
    documents_path = os.path.join(os.path.expanduser("~"), "Documents", "ScrewsTheory_IA_Datasets")
    os.makedirs(documents_path, exist_ok=True)
    documents_full_path = os.path.join(documents_path, filename)
    sio.savemat(documents_full_path, data)
    
    return project_full_path, documents_full_path


def generate_recommended_filename(dh_parameters_dict):
    """
    Genera un nombre de archivo recomendado basado en la configuración del robot.
    
    Parameters:
        dh_parameters_dict: Diccionario con parámetros DH
    
    Returns:
        str: Nombre de archivo recomendado
    """
    n_joints = len(dh_parameters_dict['gama'])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Contar articulaciones rotacionales y prismáticas
    n_rot = sum(1 for g in dh_parameters_dict['gama'].values() if int(g) == 0)
    n_pris = n_joints - n_rot
    
    # Construir nombre
    robot_type = f"{n_joints}DOF_{n_rot}R"
    if n_pris > 0:
        robot_type += f"{n_pris}P"
    
    filename = f"dataset_{robot_type}_{timestamp}"
    
    return filename


def get_dataset_info(mat_file_path):
    """
    Obtiene información de un dataset existente.
    
    Parameters:
        mat_file_path: Ruta al archivo .mat
    
    Returns:
        dict: Información del dataset
    """
    try:
        data = sio.loadmat(mat_file_path)
        info = {
            'num_samples': int(data.get('num_samples', data['x'].shape[0])),
            'num_joints': int(data.get('num_joints', data['y'].shape[1])),
            'timestamp': data.get('timestamp', ['N/A'])[0] if 'timestamp' in data else 'N/A',
            'x_shape': data['x'].shape,
            'y_shape': data['y'].shape
        }
        return info
    except Exception as e:
        return {'error': str(e)}
