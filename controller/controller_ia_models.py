"""
Gestor de modelos MDN pre-entrenados.
Maneja el registro, carga y validación de modelos de diferentes robots.
"""
import json
import os
from pathlib import Path
from typing import List, Dict, Optional
import torch

# Importar arquitecturas
import sys
sys.path.append(str(Path(__file__).parent.parent))
from core.toolbox.IA.src.mdn_architectures import create_mdn_from_config, get_architecture_info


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
                
                models_info.append({
                    'name': robot_name,
                    'description': config.get('description', 'N/A'),
                    'files_valid': validation['all_valid'],
                    'input_dim': config['architecture']['input_dim'],
                    'output_dim': config['architecture']['output_dim'],
                    'num_mixtures': config['architecture']['num_mixtures'],
                    'hidden_dim': config['architecture']['hidden_dim'],
                    'activation': config['architecture'].get('activation', 'ReLU')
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


def validate_files(robot_name: str) -> Dict[str, bool]:
    """Valida archivos de un modelo."""
    return get_registry().validate_model_files(robot_name)
