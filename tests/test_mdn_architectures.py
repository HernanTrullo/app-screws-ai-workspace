"""
Tests para arquitecturas MDN.
Valida la creación y forward pass de diferentes arquitecturas.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import pytest
from core.toolbox.IA.src.mdn_architectures import (
    MDN_Base, 
    MDN_UR5, 
    create_mdn_from_config,
    get_architecture_info
)


class TestMDNBase:
    """Tests para arquitectura MDN_Base"""
    
    def test_creation(self):
        """Test creación del modelo base"""
        model = MDN_Base(
            input_dim=3,
            output_dim=5,
            num_mixtures=6,
            hidden_dim=256
        )
        
        assert model.input_dim == 3
        assert model.output_dim == 5
        assert model.num_mixtures == 6
        assert model.hidden_dim == 256
    
    def test_forward_pass(self):
        """Test forward pass con batch"""
        model = MDN_Base(input_dim=3, output_dim=5, num_mixtures=6)
        
        # Crear batch de entrada
        batch_size = 32
        x = torch.randn(batch_size, 3)
        
        # Forward pass
        pi, mu, sigma = model(x)
        
        # Validar dimensiones
        assert pi.shape == (batch_size, 6), f"pi shape: {pi.shape}"
        assert mu.shape == (batch_size, 6, 5), f"mu shape: {mu.shape}"
        assert sigma.shape == (batch_size, 6, 5), f"sigma shape: {sigma.shape}"
        
        # Validar propiedades
        assert torch.allclose(pi.sum(dim=1), torch.ones(batch_size)), "pi debe sumar 1"
        assert (sigma > 0).all(), "sigma debe ser positiva"
    
    def test_r700_config(self):
        """Test configuración R700"""
        model = MDN_Base(
            input_dim=3,
            output_dim=5,
            num_mixtures=6,
            hidden_dim=256
        )
        
        x = torch.randn(1, 3)
        pi, mu, sigma = model(x)
        
        assert pi.shape == (1, 6)
        assert mu.shape == (1, 6, 5)
        assert sigma.shape == (1, 6, 5)
    
    def test_puma_config(self):
        """Test configuración PUMA"""
        model = MDN_Base(
            input_dim=3,
            output_dim=3,
            num_mixtures=3,
            hidden_dim=128
        )
        
        x = torch.randn(1, 3)
        pi, mu, sigma = model(x)
        
        assert pi.shape == (1, 3)
        assert mu.shape == (1, 3, 3)
        assert sigma.shape == (1, 3, 3)


class TestMDN_UR5:
    """Tests para arquitectura MDN_UR5"""
    
    def test_creation(self):
        """Test creación del modelo UR5"""
        model = MDN_UR5(
            input_dim=6,
            output_dim=6,
            num_mixtures=8,
            hidden_dim=128
        )
        
        assert model.input_dim == 6
        assert model.output_dim == 6
        assert model.num_mixtures == 8
        assert model.hidden_dim == 128
    
    def test_forward_pass(self):
        """Test forward pass con GELU y LayerNorm"""
        model = MDN_UR5(input_dim=6, output_dim=6, num_mixtures=8)
        
        batch_size = 32
        x = torch.randn(batch_size, 6)
        
        pi, mu, sigma = model(x)
        
        assert pi.shape == (batch_size, 8)
        assert mu.shape == (batch_size, 8, 6)
        assert sigma.shape == (batch_size, 8, 6)
        
        assert torch.allclose(pi.sum(dim=1), torch.ones(batch_size), atol=1e-6)
        assert (sigma > 0).all()
    
    def test_layer_norm_present(self):
        """Test que LayerNorm esté presente en el modelo"""
        model = MDN_UR5()
        
        # Verificar que ln1 y ln2 existen
        assert hasattr(model, 'ln1')
        assert hasattr(model, 'ln2')
        assert isinstance(model.ln1, torch.nn.LayerNorm)
        assert isinstance(model.ln2, torch.nn.LayerNorm)


class TestCreateMDNFromConfig:
    """Tests para factory de modelos"""
    
    def test_create_base_architecture(self):
        """Test creación de arquitectura base desde config"""
        config = {
            'architecture': {
                'input_dim': 3,
                'output_dim': 5,
                'num_mixtures': 6,
                'hidden_dim': 256,
                'activation': 'ReLU'
            }
        }
        
        model = create_mdn_from_config(config)
        
        assert isinstance(model, MDN_Base)
        assert model.input_dim == 3
        assert model.output_dim == 5
    
    def test_create_ur5_architecture(self):
        """Test creación de arquitectura UR5 desde config"""
        config = {
            'architecture': {
                'input_dim': 6,
                'output_dim': 6,
                'num_mixtures': 8,
                'hidden_dim': 128,
                'activation': 'GELU',
                'use_layer_norm': True
            }
        }
        
        model = create_mdn_from_config(config)
        
        assert isinstance(model, MDN_UR5)
        assert model.input_dim == 6
        assert model.output_dim == 6
    
    def test_default_activation(self):
        """Test activación por defecto (ReLU)"""
        config = {
            'architecture': {
                'input_dim': 6,
                'output_dim': 5,
                'num_mixtures': 5,
                'hidden_dim': 128
            }
        }
        
        model = create_mdn_from_config(config)
        assert isinstance(model, MDN_Base)


class TestGetArchitectureInfo:
    """Tests para extracción de información de arquitectura"""
    
    def test_info_base(self):
        """Test información de MDN_Base"""
        model = MDN_Base(
            input_dim=3,
            output_dim=5,
            num_mixtures=6,
            hidden_dim=256
        )
        
        info = get_architecture_info(model)
        
        assert info['input_dim'] == 3
        assert info['output_dim'] == 5
        assert info['num_mixtures'] == 6
        assert info['hidden_dim'] == 256
        assert info['model_type'] == 'MDN_Base'
        assert info['total_parameters'] > 0
        assert info['trainable_parameters'] > 0
    
    def test_info_ur5(self):
        """Test información de MDN_UR5"""
        model = MDN_UR5(
            input_dim=6,
            output_dim=6,
            num_mixtures=8,
            hidden_dim=128
        )
        
        info = get_architecture_info(model)
        
        assert info['model_type'] == 'MDN_UR5'
        assert info['total_parameters'] > 0


def test_all_robot_configs():
    """Test todas las configuraciones de robots del registry"""
    
    configs = {
        'R700': {
            'architecture': {
                'input_dim': 3,
                'output_dim': 5,
                'num_mixtures': 6,
                'hidden_dim': 256,
                'activation': 'ReLU'
            }
        },
        'UR5': {
            'architecture': {
                'input_dim': 6,
                'output_dim': 6,
                'num_mixtures': 8,
                'hidden_dim': 128,
                'activation': 'GELU',
                'use_layer_norm': True
            }
        },
        'PUMA': {
            'architecture': {
                'input_dim': 3,
                'output_dim': 3,
                'num_mixtures': 3,
                'hidden_dim': 128,
                'activation': 'ReLU'
            }
        },
        'ENDO': {
            'architecture': {
                'input_dim': 6,
                'output_dim': 5,
                'num_mixtures': 5,
                'hidden_dim': 128,
                'activation': 'ReLU'
            }
        }
    }
    
    for robot_name, config in configs.items():
        model = create_mdn_from_config(config)
        arch = config['architecture']
        
        # Test forward pass
        x = torch.randn(1, arch['input_dim'])
        pi, mu, sigma = model(x)
        
        assert pi.shape == (1, arch['num_mixtures']), f"{robot_name} pi shape error"
        assert mu.shape == (1, arch['num_mixtures'], arch['output_dim']), f"{robot_name} mu shape error"
        assert sigma.shape == (1, arch['num_mixtures'], arch['output_dim']), f"{robot_name} sigma shape error"
        
        print(f"✅ {robot_name} OK")


if __name__ == '__main__':
    print("=" * 60)
    print("Test MDN Architectures")
    print("=" * 60)
    
    # Ejecutar tests
    pytest.main([__file__, '-v'])
    
    # Test adicional con todas las configs
    print("\n" + "=" * 60)
    print("Test All Robot Configurations")
    print("=" * 60)
    test_all_robot_configs()
