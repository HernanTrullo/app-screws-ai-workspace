"""
Robot Configurations for Screw Theory IK (JSON-based)

This module loads kinematic parameters for different robot manipulators
from JSON configuration files using the Product of Exponentials (POE) 
formulation with screw theory.

Configuration file: data/robots/robot_configs.json

Author: Hernan Trullo
License: GNU Lesser General Public License v3.0
Date: November 2025
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import json
from pathlib import Path
from .screws_utils import joint2twist


@dataclass
class RobotConfig:
    """
    Configuration parameters for a robot manipulator.
    
    Attributes
    ----------
    name : str
        Robot identifier (e.g., "PUMA", "UR5", "SCARA")
    description : str
        Brief description of the robot
    n_joints : int
        Number of joints
    joint_types : List[str]
        Type of each joint: 'R' for revolute, 'P' for prismatic
    axes : np.ndarray, shape (3, n_joints)
        Axis direction for each joint
    points : np.ndarray, shape (3, n_joints)
        Point on each joint axis
    twist : np.ndarray, shape (6, n_joints)
        Twist matrix for all joints (calculated from axes, points, joint_types)
    hst0 : np.ndarray, shape (4, 4)
        Home configuration transformation matrix
    """
    name: str
    description: str
    n_joints: int
    joint_types: List[str]
    axes: np.ndarray
    points: np.ndarray
    twist: np.ndarray
    hst0: np.ndarray
    
    @property
    def characteristic_points(self) -> dict:
        """
        Extract characteristic points used in IK algorithms.
        
        Returns a dictionary with named points extracted from the points array:
        - PUMA: po, pk, pr, pf (points 0, 1, 2, 3)
        - UR: po, pk, pr, pf, pg, pp (points 0, 1, 2, 3, 4, 5)
        - SCARA: po, pr, pf, pp (points 0, 1, 2, 3)
        - ENDO: po, pf, pp (points 0, 2, 3)
        - R700: po, pf, pp (points 0, 3, 4)
        """
        robot_upper = self.name.upper()
        
        # Check robot type by name pattern (more flexible matching)
        if 'PUMA' in robot_upper:
            return {
                'po': self.points[:, 0],  # Origin
                'pk': self.points[:, 1],  # Point k (joint 1)
                'pr': self.points[:, 2],  # Point r (joint 2)
                'pf': self.points[:, 3],  # Final point (joint 3)
            }
        elif 'UR' in robot_upper:
            return {
                'po': self.points[:, 0],  # Origin
                'pk': self.points[:, 1],  # Point k
                'pr': self.points[:, 2],  # Point r
                'pf': self.points[:, 3],  # Point f
                'pg': self.points[:, 4],  # Point g
                'pp': self.points[:, 5],  # Final point
            }
        elif 'SCARA' in robot_upper:
            return {
                'po': self.points[:, 0],  # Origin
                'pr': self.points[:, 1],  # Point r (joint 1)
                'pf': self.points[:, 2],  # Point f (joint 2)
                'pp': self.points[:, 3],  # Final point
            }
        elif 'ENDO' in robot_upper:
            return {
                'po': self.points[:, 0],  # Origin
                'pf': self.points[:, 2],  # Point f (joint 2)
                'pp': self.points[:, 3],  # Final point
            }
        elif 'R700' in robot_upper or 'R-700' in robot_upper:
            return {
                'po': self.points[:, 0],  # Origin
                'pf': self.points[:, 3],  # Point f
                'pp': self.points[:, 4],  # Final point
            }
        else:
            # Default: return all points by index
            return {f'p{i}': self.points[:, i] for i in range(self.points.shape[1])}


# Cache global para configuraciones cargadas
_CONFIG_CACHE: Dict[str, RobotConfig] = {}
_CONFIG_FILE_PATH: Optional[Path] = None


def _get_config_file_path() -> Path:
    """
    Obtiene la ruta del archivo de configuración JSON.
    Busca en múltiples ubicaciones posibles.
    """
    global _CONFIG_FILE_PATH
    
    if _CONFIG_FILE_PATH is not None and _CONFIG_FILE_PATH.exists():
        return _CONFIG_FILE_PATH
    
    # Posibles ubicaciones del archivo
    current_dir = Path(__file__).parent
    possible_paths = [
        # Ruta relativa desde el módulo
        current_dir.parent.parent.parent.parent / "data" / "robots" / "robot_configs.json",
        # Ruta desde el directorio raíz del proyecto
        Path.cwd() / "data" / "robots" / "robot_configs.json",
        # Ruta absoluta (para tests)
        Path("e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2/data/robots/robot_configs.json"),
    ]
    
    for path in possible_paths:
        if path.exists():
            _CONFIG_FILE_PATH = path
            return path
    
    raise FileNotFoundError(
        f"No se encontró el archivo robot_configs.json. Buscado en:\n" +
        "\n".join(f"  - {p}" for p in possible_paths)
    )


def load_robot_config_from_json(robot_name: str) -> RobotConfig:
    """
    Carga la configuración de un robot desde el archivo JSON.
    
    Parameters
    ----------
    robot_name : str
        Nombre del robot (ej: 'PUMA', 'UR', 'SCARA', 'ENDO', 'R700')
    
    Returns
    -------
    RobotConfig
        Configuración del robot con todos los parámetros calculados
    
    Raises
    ------
    FileNotFoundError
        Si no se encuentra el archivo de configuración
    KeyError
        Si el robot no está definido en el archivo JSON
    ValueError
        Si los datos del JSON son inválidos
    """
    config_path = _get_config_file_path()
    
    with open(config_path, 'r', encoding='utf-8') as f:
        all_configs = json.load(f)
    
    if robot_name not in all_configs:
        available = ', '.join(all_configs.keys())
        raise KeyError(
            f"Robot '{robot_name}' no encontrado en configuración. "
            f"Disponibles: {available}"
        )
    
    config_data = all_configs[robot_name]
    
    # Validar campos requeridos
    required_fields = ['name', 'description', 'n_joints', 'joint_types', 'points', 'axes', 'hst0']
    missing = [f for f in required_fields if f not in config_data]
    if missing:
        raise ValueError(f"Configuración de {robot_name} incompleta. Faltan: {missing}")
    
    # Convertir listas a numpy arrays
    n_joints = config_data['n_joints']
    
    # Points: list of [x, y, z] -> array (3, n)
    points_list = config_data['points']
    if len(points_list) != n_joints:
        raise ValueError(f"Se esperan {n_joints} puntos, se encontraron {len(points_list)}")
    points = np.array(points_list).T  # Transponer para obtener (3, n)
    
    # Axes: list of [x, y, z] -> array (3, n)
    axes_list = config_data['axes']
    if len(axes_list) != n_joints:
        raise ValueError(f"Se esperan {n_joints} ejes, se encontraron {len(axes_list)}")
    axes = np.array(axes_list).T  # Transponer para obtener (3, n)
    
    # Normalizar ejes
    for i in range(n_joints):
        norm = np.linalg.norm(axes[:, i])
        if norm > 1e-6:
            axes[:, i] /= norm
    
    # Hst0: list of lists (4x4) -> array
    hst0 = np.array(config_data['hst0'])
    if hst0.shape != (4, 4):
        raise ValueError(f"Hst0 debe ser 4x4, es {hst0.shape}")
    
    # Joint types
    joint_types = config_data['joint_types']
    if len(joint_types) != n_joints:
        raise ValueError(f"Se esperan {n_joints} tipos de articulación, se encontraron {len(joint_types)}")
    
    # Calcular twist matrix usando joint2twist
    twist = np.zeros((6, n_joints))
    for i in range(n_joints):
        # Convertir 'R'/'P' a 'rot'/'tra' para joint2twist
        jtype_for_twist = 'rot' if joint_types[i] == 'R' else 'tra'
        tw = joint2twist(axes[:, i], points[:, i], jtype_for_twist)
        twist[:, i] = tw.flatten()  # Aplanar en caso de que sea (6,1)
    
    return RobotConfig(
        name=config_data['name'],
        description=config_data['description'],
        n_joints=n_joints,
        joint_types=joint_types,
        axes=axes,
        points=points,
        twist=twist,
        hst0=hst0
    )


def get_robot_config(robot_name: str) -> RobotConfig:
    """
    Obtiene la configuración de un robot (con caché).
    
    Parameters
    ----------
    robot_name : str
        Nombre del robot (case-insensitive)
    
    Returns
    -------
    RobotConfig
        Configuración del robot
    
    Examples
    --------
    >>> config = get_robot_config('PUMA')
    >>> print(config.n_joints)
    6
    >>> print(config.twist.shape)
    (6, 6)
    """
    robot_name = robot_name.upper()
    
    if robot_name not in _CONFIG_CACHE:
        _CONFIG_CACHE[robot_name] = load_robot_config_from_json(robot_name)
    
    return _CONFIG_CACHE[robot_name]


def list_available_robots() -> List[str]:
    """
    Lista todos los robots disponibles en el archivo de configuración.
    
    Returns
    -------
    List[str]
        Lista de nombres de robots disponibles
    
    Examples
    --------
    >>> robots = list_available_robots()
    >>> print(robots)
    ['PUMA', 'UR', 'SCARA', 'ENDO', 'R700']
    """
    try:
        config_path = _get_config_file_path()
        with open(config_path, 'r', encoding='utf-8') as f:
            all_configs = json.load(f)
        return sorted(all_configs.keys())
    except FileNotFoundError:
        # Fallback si no se encuentra el archivo
        return ['PUMA', 'UR', 'SCARA', 'ENDO', 'R700']


def reload_configs():
    """
    Limpia el caché y recarga las configuraciones desde el archivo.
    Útil si se modifica el archivo JSON durante la ejecución.
    """
    global _CONFIG_CACHE, _CONFIG_FILE_PATH
    _CONFIG_CACHE.clear()
    _CONFIG_FILE_PATH = None


def validate_robot_config(config: RobotConfig) -> List[str]:
    """
    Valida que una configuración de robot sea consistente.
    
    Parameters
    ----------
    config : RobotConfig
        Configuración a validar
    
    Returns
    -------
    List[str]
        Lista de errores encontrados (vacía si todo está bien)
    """
    errors = []
    
    # Validar dimensiones
    if config.axes.shape != (3, config.n_joints):
        errors.append(f"axes shape {config.axes.shape} != (3, {config.n_joints})")
    
    if config.points.shape != (3, config.n_joints):
        errors.append(f"points shape {config.points.shape} != (3, {config.n_joints})")
    
    if config.twist.shape != (6, config.n_joints):
        errors.append(f"twist shape {config.twist.shape} != (6, {config.n_joints})")
    
    if config.hst0.shape != (4, 4):
        errors.append(f"hst0 shape {config.hst0.shape} != (4, 4)")
    
    if len(config.joint_types) != config.n_joints:
        errors.append(f"joint_types length {len(config.joint_types)} != {config.n_joints}")
    
    # Validar tipos de articulación
    for i, jtype in enumerate(config.joint_types):
        if jtype not in ['R', 'P', 'rot', 'tra']:
            errors.append(f"joint_types[{i}] = '{jtype}' inválido (debe ser 'R' o 'P')")
    
    # Validar ejes normalizados
    for i in range(config.n_joints):
        norm = np.linalg.norm(config.axes[:, i])
        if abs(norm - 1.0) > 1e-3:
            errors.append(f"axis[{i}] no está normalizado: norm = {norm}")
    
    # Validar Hst0 como matriz homogénea
    if not np.allclose(config.hst0[3, :], [0, 0, 0, 1]):
        errors.append(f"hst0 última fila debe ser [0,0,0,1], es {config.hst0[3,:]}")
    
    # Validar parte de rotación de Hst0
    R = config.hst0[:3, :3]
    det = np.linalg.det(R)
    if abs(det - 1.0) > 1e-3:
        errors.append(f"hst0 rotation determinant = {det} != 1")
    
    return errors


def print_robot_info(robot_name: str):
    """
    Imprime información detallada sobre un robot.
    
    Parameters
    ----------
    robot_name : str
        Nombre del robot
    """
    config = get_robot_config(robot_name)
    
    print(f"\n{'='*60}")
    print(f"Robot: {config.name}")
    print(f"{'='*60}")
    print(f"Description: {config.description}")
    print(f"DOF: {config.n_joints}")
    print(f"Joint types: {config.joint_types}")
    print(f"\nAxes shape: {config.axes.shape}")
    print(f"Points shape: {config.points.shape}")
    print(f"Twist shape: {config.twist.shape}")
    print(f"Hst0 shape: {config.hst0.shape}")
    
    print(f"\n{'─'*60}")
    print("Axes (normalized):")
    print(config.axes)
    
    print(f"\n{'─'*60}")
    print("Points:")
    print(config.points)
    
    print(f"\n{'─'*60}")
    print("Hst0:")
    print(config.hst0)
    
    # Validación
    errors = validate_robot_config(config)
    if errors:
        print(f"\n{'─'*60}")
        print("⚠️  ERRORES DE VALIDACIÓN:")
        for err in errors:
            print(f"  - {err}")
    else:
        print(f"\n✓ Configuración validada correctamente")
    
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Test básico
    print("Robots disponibles:", list_available_robots())
    
    for robot_name in list_available_robots():
        try:
            print_robot_info(robot_name)
        except Exception as e:
            print(f"Error cargando {robot_name}: {e}")
