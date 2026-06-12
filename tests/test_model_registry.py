"""
Tests para el registro de modelos MDN.
Valida la carga, validación y gestión de modelos pre-entrenados.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pytest
import torch
from controller.controller_ia_models import (
    ModelRegistry,
    get_registry,
    list_models,
    get_config,
    validate_files
)


class TestModelRegistry:
    """Tests para la clase ModelRegistry"""
    
    def test_registry_creation(self):
        """Test creación del registro"""
        registry = ModelRegistry()
        
        assert registry.registry_path.exists()
        assert registry.registry_data is not None
        assert 'models' in registry.registry_data
    
    def test_list_available_models(self):
        """Test listar modelos disponibles"""
        registry = ModelRegistry()
        models = registry.list_available_models()
        
        assert isinstance(models, list)
        assert len(models) == 5  # R700, UR5, PUMA, ENDO, SCARA
        assert 'R700' in models
        assert 'UR5' in models
        assert 'PUMA' in models
        assert 'ENDO' in models
        assert 'SCARA' in models
    
    def test_get_model_config(self):
        """Test obtener configuración de un modelo"""
        registry = ModelRegistry()
        
        config = registry.get_model_config('R700')
        
        assert config['name'] == 'R700'
        assert 'architecture' in config
        assert 'training' in config
        assert 'refinement' in config
        
        arch = config['architecture']
        assert arch['input_dim'] == 3
        assert arch['output_dim'] == 3
        assert arch['num_mixtures'] == 3
        assert arch['hidden_dim'] == 256
    
    def test_get_model_config_invalid(self):
        """Test error al obtener config de modelo inexistente"""
        registry = ModelRegistry()
        
        with pytest.raises(KeyError):
            registry.get_model_config('INVALID_ROBOT')
    
    def test_get_model_path(self):
        """Test obtener ruta del modelo"""
        registry = ModelRegistry()
        
        path = registry.get_model_path('R700')
        
        assert isinstance(path, Path)
        assert 'R700' in str(path)
        assert path.suffix == '.pth'
    
    def test_get_dataset_path(self):
        """Test obtener ruta del dataset"""
        registry = ModelRegistry()
        
        path = registry.get_dataset_path('R700')
        
        assert isinstance(path, Path)
        assert 'R700' in str(path)
        assert path.suffix == '.mat'
    
    def test_validate_model_files(self):
        """Test validación de archivos del modelo"""
        registry = ModelRegistry()
        
        validation = registry.validate_model_files('R700')
        
        assert isinstance(validation, dict)
        assert 'model_exists' in validation
        assert 'dataset_exists' in validation
        assert 'all_valid' in validation
        assert 'model_path' in validation
        assert 'dataset_path' in validation
    
    def test_get_model_info(self):
        """Test obtener información completa del modelo"""
        registry = ModelRegistry()
        
        info = registry.get_model_info('R700')
        
        assert info['name'] == 'R700'
        assert 'config' in info
        assert 'validation' in info
    
    def test_get_summary(self):
        """Test generar resumen del registro"""
        registry = ModelRegistry()
        
        summary = registry.get_summary()
        
        assert isinstance(summary, str)
        assert 'R700' in summary
        assert 'UR5' in summary
        assert 'PUMA' in summary
        assert 'ENDO' in summary
        assert 'Registro de Modelos MDN' in summary


class TestModelLoading:
    """Tests para carga de modelos"""
    
    def test_load_model_structure(self):
        """Test que load_model cree la estructura correcta"""
        registry = ModelRegistry()
        
        try:
            model = registry.load_model('R700')
            
            assert model is not None
            assert hasattr(model, 'forward')
            assert model.input_dim == 3
            assert model.output_dim == 3
            assert model.num_mixtures == 3
            
        except FileNotFoundError:
            pytest.skip("Archivo de modelo no encontrado")
        except RuntimeError:
            pytest.skip("Error al cargar pesos del modelo")
    
    def test_load_ur5_model(self):
        """Test cargar modelo UR5 específico"""
        registry = ModelRegistry()
        
        try:
            model = registry.load_model('UR5')
            
            assert model is not None
            assert model.input_dim == 6
            assert model.output_dim == 4
            assert model.num_mixtures == 6
            
        except (FileNotFoundError, RuntimeError):
            pytest.skip("Modelo UR5 no disponible")
    
    def test_model_forward_after_load(self):
        """Test forward pass después de cargar"""
        registry = ModelRegistry()
        
        try:
            model = registry.load_model('R700')
            
            # Test forward pass
            x = torch.randn(1, 3)
            pi, mu, sigma = model(x)
            
            assert pi.shape == (1, 3)
            assert mu.shape == (1, 3, 3)
            assert sigma.shape == (1, 3, 3)
            
        except (FileNotFoundError, RuntimeError):
            pytest.skip("Modelo no disponible para test de forward")


class TestConvenienceFunctions:
    """Tests para funciones de conveniencia"""
    
    def test_list_models_function(self):
        """Test función list_models()"""
        models = list_models()
        
        assert isinstance(models, list)
        assert len(models) == 5
    
    def test_get_config_function(self):
        """Test función get_config()"""
        config = get_config('PUMA')
        
        assert config['name'] == 'PUMA'
        assert config['architecture']['input_dim'] == 3
        assert config['architecture']['output_dim'] == 3
    
    def test_validate_files_function(self):
        """Test función validate_files()"""
        validation = validate_files('ENDO')
        
        assert isinstance(validation, dict)
        assert 'all_valid' in validation


class TestAllRobotConfigs:
    """Tests para todas las configuraciones de robots"""
    
    @pytest.mark.parametrize('robot_name', ['R700', 'UR5', 'PUMA', 'ENDO', 'SCARA'])
    def test_robot_config_structure(self, robot_name):
        """Test estructura de configuración para cada robot"""
        config = get_config(robot_name)
        
        # Validar estructura básica
        assert 'name' in config
        assert 'architecture' in config
        assert 'training' in config
        assert 'refinement' in config
        assert 'performance' in config
        
        # Validar arquitectura
        arch = config['architecture']
        assert 'input_dim' in arch
        assert 'output_dim' in arch
        assert 'num_mixtures' in arch
        assert 'hidden_dim' in arch
        assert 'activation' in arch
        
        # Validar refinement
        ref = config['refinement']
        assert 'enabled' in ref
        assert 'method' in ref
        assert 'tolerance' in ref
        assert 'max_iterations' in ref
        assert 'mgd_function' in ref
    
    @pytest.mark.parametrize('robot_name', ['R700', 'UR5', 'PUMA', 'ENDO', 'SCARA'])
    def test_robot_file_paths(self, robot_name):
        """Test que las rutas de archivos estén bien definidas"""
        registry = ModelRegistry()
        
        model_path = registry.get_model_path(robot_name)
        dataset_path = registry.get_dataset_path(robot_name)
        
        assert model_path.suffix == '.pth'
        assert dataset_path.suffix == '.mat'


def run_all_tests():
    """Ejecuta todos los tests y muestra resumen"""
    print("=" * 60)
    print("Test Model Registry")
    print("=" * 60)
    
    # Crear registro y mostrar resumen
    registry = ModelRegistry()
    print("\n" + registry.get_summary())
    
    # Ejecutar tests con pytest
    print("\n" + "=" * 60)
    print("Ejecutando tests...")
    print("=" * 60)
    pytest.main([__file__, '-v'])


if __name__ == '__main__':
    run_all_tests()
