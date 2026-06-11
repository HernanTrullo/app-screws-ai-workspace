"""
Controlador para cargar y guardar configuraciones de robots desde/hacia archivos JSON.
"""

import json
import os
from pathlib import Path


ROBOTS_DIR = "data/robots"


def get_available_robots():
    """
    Obtiene la lista de robots disponibles desde el archivo index.json.
    
    Returns:
        list: Lista de diccionarios con información de robots disponibles
    """
    index_path = os.path.join(ROBOTS_DIR, "index.json")
    
    try:
        with open(index_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('robots', [])
    except FileNotFoundError:
        print(f"Archivo index.json no encontrado en {ROBOTS_DIR}")
        return []
    except json.JSONDecodeError as e:
        print(f"Error al decodificar index.json: {e}")
        return []


def load_robot_config(robot_id):
    """
    Carga la configuración completa de un robot desde su archivo JSON.
    
    Parameters:
        robot_id: ID del robot o nombre del archivo (con o sin .json)
    
    Returns:
        dict: Configuración completa del robot o None si no se encuentra
    """
    # Asegurar que el nombre tenga extensión .json
    if not robot_id.endswith('.json'):
        robot_id = f"{robot_id}.json"
    
    robot_path = os.path.join(ROBOTS_DIR, robot_id)
    
    try:
        with open(robot_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            return config
    except FileNotFoundError:
        print(f"Archivo de robot no encontrado: {robot_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"Error al decodificar configuración del robot: {e}")
        return None


def save_robot_config(config, filename):
    """
    Guarda la configuración de un robot en un archivo JSON.
    
    Parameters:
        config: dict con la configuración del robot
        filename: nombre del archivo (sin extensión)
    
    Returns:
        str: Ruta del archivo guardado o None si hay error
    """
    if not filename.endswith('.json'):
        filename = f"{filename}.json"
    
    robot_path = os.path.join(ROBOTS_DIR, filename)
    
    # Crear directorio si no existe
    os.makedirs(ROBOTS_DIR, exist_ok=True)
    
    try:
        with open(robot_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        print(f"Configuración guardada en: {robot_path}")
        return robot_path
    except Exception as e:
        print(f"Error al guardar configuración: {e}")
        return None


def convert_parameters_to_gui_format(config):
    """
    Convierte los parámetros del JSON al formato que espera la GUI.
    
    Parameters:
        config: dict con la configuración del robot desde JSON
    
    Returns:
        dict: Parámetros en formato GUI {param: {index: value}}
    """
    if 'parameters' not in config:
        return None
    
    params = config['parameters']
    
    # Los parámetros ya están en el formato correcto
    # Solo necesitamos asegurar que los índices sean enteros
    gui_params = {}
    for param_name, param_dict in params.items():
        gui_params[param_name] = {int(k): v for k, v in param_dict.items()}
    
    return gui_params


def convert_gui_to_robot_config(gui_params, name, description=""):
    """
    Convierte los parámetros de la GUI a formato de configuración de robot.
    
    Parameters:
        gui_params: dict con parámetros {param: {index: value}}
        name: nombre del robot
        description: descripción del robot
    
    Returns:
        dict: Configuración completa del robot
    """
    n_joints = len(gui_params.get('sigma', {}))
    
    # Contar tipos de articulaciones
    n_rot = sum(1 for v in gui_params['sigma'].values() if int(v) == 0)
    n_pris = n_joints - n_rot
    
    robot_type = f"{n_rot}R"
    if n_pris > 0:
        robot_type += f"{n_pris}P"
    
    config = {
        "name": name,
        "description": description,
        "dof": n_joints,
        "type": robot_type,
        "parameters": {
            "sigma": {str(k): int(v) for k, v in gui_params['sigma'].items()},
            "alpha": {str(k): v for k, v in gui_params['alpha'].items()},
            "d": {str(k): v for k, v in gui_params['d'].items()},
            "theta": {str(k): v for k, v in gui_params['theta'].items()},
            "r": {str(k): v for k, v in gui_params['r'].items()}
        },
        "workspace": {
            "x_min": 0,
            "x_max": 0,
            "y_min": 0,
            "y_max": 0,
            "z_min": 0,
            "z_max": 0
        },
        "notes": ""
    }
    
    return config


def add_robot_to_index(robot_id, robot_info):
    """
    Agrega un nuevo robot al archivo index.json.
    
    Parameters:
        robot_id: ID del robot (nombre del archivo sin extensión)
        robot_info: dict con información básica del robot
    
    Returns:
        bool: True si se agregó exitosamente
    """
    index_path = os.path.join(ROBOTS_DIR, "index.json")
    
    try:
        # Leer índice actual
        if os.path.exists(index_path):
            with open(index_path, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
        else:
            index_data = {"robots": []}
        
        # Verificar si ya existe
        robots = index_data.get('robots', [])
        if not any(r['id'] == robot_id for r in robots):
            robots.append({
                "id": robot_id,
                "file": f"{robot_id}.json",
                **robot_info
            })
            index_data['robots'] = robots
            
            # Guardar índice actualizado
            with open(index_path, 'w', encoding='utf-8') as f:
                json.dump(index_data, f, indent=2, ensure_ascii=False)
            
            return True
        
        return False
    except Exception as e:
        print(f"Error al actualizar índice: {e}")
        return False
