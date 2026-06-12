"""
Gestor de modelos MDN pre-entrenados.
Maneja el registro, carga y validación de modelos de diferentes robots.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import torch

# Importar arquitecturas
import sys
sys.path.append(str(Path(__file__).parent.parent))
from core.toolbox.IA.src.mdn_architectures import create_mdn_from_config, get_architecture_info


@dataclass(frozen=True)
class ModelIOContract:
    """Explicit feature and joint mapping for one trained IK model."""

    robot_name: str
    input_features: tuple[str, ...]
    input_units: tuple[str, ...]
    output_joints: tuple[str, ...]
    output_joint_types: tuple[str, ...]
    output_units: tuple[str, ...]
    output_indices: tuple[int, ...]
    canonical_dof: int
    fixed_joints: Dict[int, float]
    orientation_convention: Optional[str] = None
    canonical_mapping_status: str = "unverified"

    @property
    def input_dim(self) -> int:
        return len(self.input_features)

    @property
    def output_dim(self) -> int:
        return len(self.output_joints)

    @property
    def is_partial(self) -> bool:
        return self.output_dim != self.canonical_dof

    @property
    def is_canonical_equivalent(self) -> bool:
        return self.canonical_mapping_status == "validated_equivalent"

    def expand_output(self, model_q) -> np.ndarray:
        """Map model outputs to the canonical robot joint vector."""
        values = np.asarray(model_q, dtype=float).reshape(-1)
        if values.shape != (self.output_dim,):
            raise ValueError(
                f"{self.robot_name}: el modelo devolvio {len(values)} articulaciones; "
                f"se esperaban {self.output_dim}"
            )
        expanded = np.zeros(self.canonical_dof, dtype=float)
        for index, value in self.fixed_joints.items():
            expanded[index] = value
        for source, target in enumerate(self.output_indices):
            expanded[target] = values[source]
        return expanded


def _default_input_features(input_dim: int) -> tuple[str, ...]:
    if input_dim == 3:
        return ("x", "y", "z")
    if input_dim == 6:
        return ("x", "y", "z", "rx", "ry", "rz")
    return tuple(f"x{i + 1}" for i in range(input_dim))


def _default_input_units(features: tuple[str, ...]) -> tuple[str, ...]:
    angular = {"rx", "ry", "rz", "roll", "pitch", "yaw"}
    return tuple("rad" if feature.lower() in angular else "m" for feature in features)


class ModelRegistry:
    """
    Registro central de modelos pre-entrenados.
    Gestiona la carga, validación y acceso a modelos.
    """
    
    def __init__(self, registry_path: Optional[str] = None):
        """
        Inicializa el registro de modelos.
        
        Args:
            registry_path: ruta al archivo JSON de registro.
                          Si no se proporciona, usa la ruta por defecto.
        """
        if registry_path is None:
            # Ruta por defecto relativa a este archivo
            base_path = Path(__file__).parent.parent / "data" / "entrenamientos"
            registry_path = base_path / "robot_models_registry.json"
        
        self.registry_path = Path(registry_path)
        self.base_path = self.registry_path.parent
        self.registry_data = self._load_registry()
    
    def _load_registry(self) -> dict:
        """Carga el archivo JSON de registro."""
        if not self.registry_path.exists():
            raise FileNotFoundError(f"Archivo de registro no encontrado: {self.registry_path}")
        
        with open(self.registry_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def list_available_models(self) -> List[str]:
        """
        Lista los nombres de todos los modelos disponibles.
        
        Returns:
            Lista de nombres de robots
        """
        return list(self.registry_data.get('models', {}).keys())
    
    def get_models_info(self) -> List[Dict]:
        """
        Obtiene información detallada de todos los modelos disponibles.
        
        Returns:
            Lista de diccionarios con información de cada modelo:
            [
                {
                    'name': str,
                    'description': str,
                    'files_valid': bool,
                    'input_dim': int,
                    'output_dim': int,
                    ...
                }
            ]
        """
        models_info = []
        for robot_name in self.list_available_models():
            try:
                config = self.get_model_config(robot_name)
                validation = self.validate_model_files(robot_name)
                contract = self.get_io_contract(robot_name)
                
                models_info.append({
                    'name': robot_name,
                    'description': config.get('description', 'N/A'),
                    'files_valid': validation['all_valid'],
                    'input_dim': config['architecture']['input_dim'],
                    'output_dim': config['architecture']['output_dim'],
                    'num_mixtures': config['architecture']['num_mixtures'],
                    'hidden_dim': config['architecture']['hidden_dim'],
                    'activation': config['architecture'].get('activation', 'ReLU'),
                    'input_features': list(contract.input_features),
                    'output_joints': list(contract.output_joints),
                    'partial_output': contract.is_partial,
                    'kinematics': self.get_kinematics_config(robot_name).get("source"),
                    'canonical_mapping_status': contract.canonical_mapping_status,
                })
            except Exception as e:
                models_info.append({
                    'name': robot_name,
                    'description': 'Error al cargar',
                    'files_valid': False,
                    'error': str(e)
                })
        
        return models_info
    
    def get_model_config(self, robot_name: str) -> dict:
        """
        Obtiene la configuración completa de un robot.
        
        Args:
            robot_name: nombre del robot (e.g., 'R700', 'UR5')
            
        Returns:
            Diccionario con toda la configuración del modelo
            
        Raises:
            KeyError: si el robot no existe en el registro
        """
        models = self.registry_data.get('models', {})
        if robot_name not in models:
            available = ', '.join(self.list_available_models())
            raise KeyError(f"Robot '{robot_name}' no encontrado. Disponibles: {available}")
        
        return models[robot_name]

    def get_io_contract(self, robot_name: str) -> ModelIOContract:
        """Return and validate the trained model input/output contract."""
        config = self.get_model_config(robot_name)
        architecture = config["architecture"]
        io_config = config.get("io_contract", {})
        input_dim = int(architecture["input_dim"])
        output_dim = int(architecture["output_dim"])

        input_features = tuple(io_config.get("input_features", _default_input_features(input_dim)))
        input_units = tuple(io_config.get("input_units", _default_input_units(input_features)))
        output_joints = tuple(
            io_config.get("output_joints", [f"q{i + 1}" for i in range(output_dim)])
        )
        output_joint_types = tuple(
            io_config.get("output_joint_types", ["R"] * output_dim)
        )
        output_units = tuple(
            io_config.get(
                "output_units",
                ["rad" if joint_type == "R" else "m" for joint_type in output_joint_types],
            )
        )
        output_indices = tuple(
            int(index) for index in io_config.get("output_indices", range(output_dim))
        )
        canonical_dof = int(io_config.get("canonical_dof", output_dim))
        fixed_joints = {
            int(index): float(value)
            for index, value in io_config.get("fixed_joints", {}).items()
        }

        if len(input_features) != input_dim or len(input_units) != input_dim:
            raise ValueError(
                f"{robot_name}: contrato de entrada incompatible con input_dim={input_dim}"
            )
        if (
            len(output_joints) != output_dim
            or len(output_joint_types) != output_dim
            or len(output_units) != output_dim
            or len(output_indices) != output_dim
        ):
            raise ValueError(
                f"{robot_name}: contrato de salida incompatible con output_dim={output_dim}"
            )
        if any(joint_type not in {"R", "P"} for joint_type in output_joint_types):
            raise ValueError(f"{robot_name}: output_joint_types contiene tipos invalidos")
        if len(set(output_indices)) != len(output_indices):
            raise ValueError(f"{robot_name}: output_indices contiene indices repetidos")
        if any(index < 0 or index >= canonical_dof for index in output_indices):
            raise ValueError(f"{robot_name}: output_indices fuera del DOF canonico")
        if any(index < 0 or index >= canonical_dof for index in fixed_joints):
            raise ValueError(f"{robot_name}: fixed_joints fuera del DOF canonico")

        return ModelIOContract(
            robot_name=robot_name,
            input_features=input_features,
            input_units=input_units,
            output_joints=output_joints,
            output_joint_types=output_joint_types,
            output_units=output_units,
            output_indices=output_indices,
            canonical_dof=canonical_dof,
            fixed_joints=fixed_joints,
            orientation_convention=io_config.get("orientation_convention"),
            canonical_mapping_status=io_config.get(
                "canonical_mapping_status",
                "unverified",
            ),
        )

    def get_kinematics_config(self, robot_name: str) -> dict:
        """Return the kinematic provenance associated with a checkpoint."""
        config = self.get_model_config(robot_name)
        kinematics = config.get("kinematics")
        if not isinstance(kinematics, dict):
            raise ValueError(f"{robot_name}: no tiene perfil cinematico registrado")
        if kinematics.get("source") != "legacy_identified_poe":
            raise ValueError(
                f"{robot_name}: fuente cinematica no soportada: "
                f"{kinematics.get('source')}"
            )
        return kinematics

    def get_legacy_robot_spec(self, robot_name: str):
        """Return the RobotSpec reproducing the checkpoint training FK."""
        kinematics = self.get_kinematics_config(robot_name)
        profile_id = kinematics.get("profile_id", robot_name)
        from core.robotics import get_legacy_robot_repository

        return get_legacy_robot_repository().get(profile_id)
    
    def get_model_path(self, robot_name: str) -> Path:
        """
        Obtiene la ruta completa al archivo .pth del modelo.
        
        Args:
            robot_name: nombre del robot
            
        Returns:
            Path al archivo del modelo
        """
        config = self.get_model_config(robot_name)
        model_file = config['model_file']
        return self.base_path / model_file
    
    def get_dataset_path(self, robot_name: str) -> Path:
        """
        Obtiene la ruta completa al archivo de dataset.
        
        Args:
            robot_name: nombre del robot
            
        Returns:
            Path al archivo del dataset
        """
        config = self.get_model_config(robot_name)
        dataset_file = config['dataset_file']
        return self.base_path / dataset_file
    
    def validate_model_files(self, robot_name: str) -> Dict[str, bool]:
        """
        Valida la existencia de archivos necesarios para un modelo.
        
        Args:
            robot_name: nombre del robot
            
        Returns:
            Diccionario con resultados de validación:
            {
                'model_exists': bool,
                'dataset_exists': bool,
                'all_valid': bool
            }
        """
        try:
            model_path = self.get_model_path(robot_name)
            dataset_path = self.get_dataset_path(robot_name)
            
            model_exists = model_path.exists()
            dataset_exists = dataset_path.exists()
            
            return {
                'model_exists': model_exists,
                'model_path': str(model_path),
                'dataset_exists': dataset_exists,
                'dataset_path': str(dataset_path),
                'all_valid': model_exists and dataset_exists
            }
        except Exception as e:
            return {
                'model_exists': False,
                'dataset_exists': False,
                'all_valid': False,
                'error': str(e)
            }
    
    def load_model(self, robot_name: str, device: str = 'cpu') -> torch.nn.Module:
        """
        Carga un modelo pre-entrenado.
        
        Args:
            robot_name: nombre del robot
            device: dispositivo ('cpu' o 'cuda')
            
        Returns:
            Modelo MDN cargado y listo para inferencia
            
        Raises:
            FileNotFoundError: si el archivo del modelo no existe
            RuntimeError: si hay error al cargar el modelo
        """
        # Validar archivos
        validation = self.validate_model_files(robot_name)
        if not validation['model_exists']:
            raise FileNotFoundError(f"Archivo de modelo no encontrado: {validation.get('model_path')}")
        
        # Obtener configuración
        config = self.get_model_config(robot_name)
        
        # Crear modelo con arquitectura correcta
        model = create_mdn_from_config(config)
        
        # Cargar pesos
        model_path = self.get_model_path(robot_name)
        try:
            state_dict = torch.load(model_path, map_location=device)
            # strict=False permite cargar modelos con BatchNorm sin running_mean/running_var
            model.load_state_dict(state_dict, strict=False)
            model.to(device)
            model.eval()  # Modo evaluación
            
            return model
        except Exception as e:
            raise RuntimeError(f"Error al cargar modelo desde {model_path}: {str(e)}")
    
    def get_model_info(self, robot_name: str) -> dict:
        """
        Obtiene información completa de un modelo (config + estado de archivos).
        
        Args:
            robot_name: nombre del robot
            
        Returns:
            Diccionario con toda la información del modelo
        """
        config = self.get_model_config(robot_name)
        validation = self.validate_model_files(robot_name)
        
        return {
            'name': robot_name,
            'config': config,
            'validation': validation
        }
    
    def update_performance_metrics(self, robot_name: str, 
                                   avg_error_mm: float, 
                                   avg_time_ms: float) -> None:
        """
        Actualiza las métricas de rendimiento en el registro.
        
        Args:
            robot_name: nombre del robot
            avg_error_mm: error promedio en milímetros
            avg_time_ms: tiempo promedio en milisegundos
        """
        config = self.get_model_config(robot_name)
        config['performance']['avg_error_mm'] = avg_error_mm
        config['performance']['avg_time_ms'] = avg_time_ms
        
        # Guardar registro actualizado
        with open(self.registry_path, 'w', encoding='utf-8') as f:
            json.dump(self.registry_data, f, indent=2, ensure_ascii=False)
    
    def get_summary(self) -> str:
        """
        Genera un resumen legible de todos los modelos.
        
        Returns:
            String con resumen formateado
        """
        models = self.list_available_models()
        lines = [
            f"=== Registro de Modelos MDN ===",
            f"Versión: {self.registry_data.get('version', 'N/A')}",
            f"Total de modelos: {len(models)}",
            ""
        ]
        
        for robot_name in models:
            config = self.get_model_config(robot_name)
            arch = config['architecture']
            validation = self.validate_model_files(robot_name)
            
            status = "✅" if validation['all_valid'] else "❌"
            
            lines.append(f"{status} {robot_name}: {config.get('description', 'N/A')}")
            lines.append(f"   Input: {arch['input_dim']} | Output: {arch['output_dim']} | Mixtures: {arch['num_mixtures']}")
            lines.append(f"   Activación: {arch.get('activation', 'ReLU')} | Hidden: {arch['hidden_dim']}")
            lines.append("")
        
        return "\n".join(lines)


# Instancia global del registro (singleton)
_registry_instance = None

def get_registry() -> ModelRegistry:
    """
    Obtiene la instancia global del registro de modelos.
    
    Returns:
        Instancia de ModelRegistry
    """
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = ModelRegistry()
    return _registry_instance


# Funciones de conveniencia para acceso rápido
def list_models() -> List[str]:
    """Lista todos los modelos disponibles."""
    return get_registry().list_available_models()


def load_model(robot_name: str, device: str = 'cpu') -> torch.nn.Module:
    """Carga un modelo pre-entrenado."""
    return get_registry().load_model(robot_name, device)


def get_config(robot_name: str) -> dict:
    """Obtiene la configuración de un robot."""
    return get_registry().get_model_config(robot_name)


def get_io_contract(robot_name: str) -> ModelIOContract:
    """Return the explicit input/output contract for a registered model."""
    return get_registry().get_io_contract(robot_name)


def get_legacy_robot_spec(robot_name: str):
    """Return the checkpoint-specific legacy RobotSpec."""
    return get_registry().get_legacy_robot_spec(robot_name)


def validate_files(robot_name: str) -> Dict[str, bool]:
    """Valida archivos de un modelo."""
    return get_registry().validate_model_files(robot_name)
