"""
Script de prueba simple para validar la infraestructura base.
No requiere pytest.
"""
import sys
from pathlib import Path

# Agregar path del proyecto yaira te amo
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from core.toolbox.IA.src.mdn_architectures import (
    MDN_Base, 
    MDN_UR5, 
    create_mdn_from_config,
    get_architecture_info
)
from controller.controller_ia_models import (
    ModelRegistry,
    list_models,
    get_config,
    validate_files
)


def test_architectures():
    """Test arquitecturas MDN"""
    print("\n" + "="*60)
    print("TEST 1: Arquitecturas MDN")
    print("="*60)
    
    # Test MDN_Base
    print("\n1.1. MDN_Base (R700 config)")
    model_r700 = MDN_Base(input_dim=3, output_dim=5, num_mixtures=6, hidden_dim=256)
    x = torch.randn(1, 3)
    pi, mu, sigma = model_r700(x)
    assert pi.shape == (1, 6), f"Error: pi.shape = {pi.shape}"
    assert mu.shape == (1, 6, 5), f"Error: mu.shape = {mu.shape}"
    assert sigma.shape == (1, 6, 5), f"Error: sigma.shape = {sigma.shape}"
    print(f"   ✅ Input: {x.shape} -> pi: {pi.shape}, mu: {mu.shape}, sigma: {sigma.shape}")
    
    # Test MDN_UR5
    print("\n1.2. MDN_UR5 (GELU + LayerNorm)")
    model_ur5 = MDN_UR5(input_dim=6, output_dim=6, num_mixtures=8, hidden_dim=128)
    x = torch.randn(1, 6)
    pi, mu, sigma = model_ur5(x)
    assert pi.shape == (1, 8), f"Error: pi.shape = {pi.shape}"
    assert mu.shape == (1, 8, 6), f"Error: mu.shape = {mu.shape}"
    assert sigma.shape == (1, 8, 6), f"Error: sigma.shape = {sigma.shape}"
    print(f"   ✅ Input: {x.shape} -> pi: {pi.shape}, mu: {mu.shape}, sigma: {sigma.shape}")
    
    # Test PUMA
    print("\n1.3. MDN_Base (PUMA config)")
    model_puma = MDN_Base(input_dim=3, output_dim=3, num_mixtures=3, hidden_dim=128)
    x = torch.randn(1, 3)
    pi, mu, sigma = model_puma(x)
    assert pi.shape == (1, 3), f"Error: pi.shape = {pi.shape}"
    print(f"   ✅ Input: {x.shape} -> pi: {pi.shape}, mu: {mu.shape}, sigma: {sigma.shape}")
    
    # Test ENDO
    print("\n1.4. MDN_Base (ENDO config)")
    model_endo = MDN_Base(input_dim=6, output_dim=5, num_mixtures=5, hidden_dim=128)
    x = torch.randn(1, 6)
    pi, mu, sigma = model_endo(x)
    assert pi.shape == (1, 5), f"Error: pi.shape = {pi.shape}"
    print(f"   ✅ Input: {x.shape} -> pi: {pi.shape}, mu: {mu.shape}, sigma: {sigma.shape}")
    
    print("\n✅ Todas las arquitecturas funcionan correctamente")


def test_factory():
    """Test factory de modelos"""
    print("\n" + "="*60)
    print("TEST 2: Factory de Modelos")
    print("="*60)
    
    # Test creación desde config R700
    print("\n2.1. Crear R700 desde config")
    config_r700 = {
        'architecture': {
            'input_dim': 3,
            'output_dim': 5,
            'num_mixtures': 6,
            'hidden_dim': 256,
            'activation': 'ReLU'
        }
    }
    model = create_mdn_from_config(config_r700)
    assert isinstance(model, MDN_Base)
    print(f"   ✅ Modelo creado: {type(model).__name__}")
    info = get_architecture_info(model)
    print(f"   📊 Parámetros totales: {info['total_parameters']:,}")
    
    # Test creación UR5
    print("\n2.2. Crear UR5 desde config")
    config_ur5 = {
        'architecture': {
            'input_dim': 6,
            'output_dim': 6,
            'num_mixtures': 8,
            'hidden_dim': 128,
            'activation': 'GELU',
            'use_layer_norm': True
        }
    }
    model = create_mdn_from_config(config_ur5)
    assert isinstance(model, MDN_UR5)
    print(f"   ✅ Modelo creado: {type(model).__name__}")
    info = get_architecture_info(model)
    print(f"   📊 Parámetros totales: {info['total_parameters']:,}")
    
    print("\n✅ Factory funciona correctamente")


def test_registry():
    """Test registro de modelos"""
    print("\n" + "="*60)
    print("TEST 3: Registro de Modelos")
    print("="*60)
    
    # Crear registro
    print("\n3.1. Cargar registro")
    registry = ModelRegistry()
    print(f"   ✅ Registro cargado desde: {registry.registry_path}")
    
    # Listar modelos
    print("\n3.2. Listar modelos disponibles")
    models = registry.list_available_models()
    print(f"   📋 Modelos encontrados: {len(models)}")
    for model_name in models:
        print(f"      - {model_name}")
    assert len(models) == 4
    
    # Obtener configuración
    print("\n3.3. Obtener configuración de cada modelo")
    for robot_name in models:
        config = registry.get_model_config(robot_name)
        arch = config['architecture']
        print(f"   {robot_name}:")
        print(f"      Input: {arch['input_dim']} | Output: {arch['output_dim']} | Mixtures: {arch['num_mixtures']}")
        print(f"      Hidden: {arch['hidden_dim']} | Activation: {arch.get('activation', 'ReLU')}")
    
    # Validar archivos
    print("\n3.4. Validar archivos de modelos")
    for robot_name in models:
        validation = registry.validate_model_files(robot_name)
        status = "✅" if validation['all_valid'] else "⚠️"
        print(f"   {status} {robot_name}:")
        print(f"      Modelo: {'✅' if validation['model_exists'] else '❌'} {Path(validation['model_path']).name}")
        print(f"      Dataset: {'✅' if validation['dataset_exists'] else '❌'} {Path(validation['dataset_path']).name}")
    
    # Mostrar resumen
    print("\n3.5. Resumen del registro")
    print(registry.get_summary())
    
    print("✅ Registro funciona correctamente")


def test_model_creation_from_registry():
    """Test creación de modelos desde registry"""
    print("\n" + "="*60)
    print("TEST 4: Creación de Modelos desde Registry")
    print("="*60)
    
    registry = ModelRegistry()
    models = registry.list_available_models()
    
    for robot_name in models:
        print(f"\n4.{models.index(robot_name)+1}. Crear modelo {robot_name}")
        
        # Obtener config
        config = registry.get_model_config(robot_name)
        
        # Crear modelo con arquitectura correcta
        model = create_mdn_from_config(config)
        
        arch = config['architecture']
        input_dim = arch['input_dim']
        output_dim = arch['output_dim']
        num_mixtures = arch['num_mixtures']
        
        # Test forward pass
        x = torch.randn(1, input_dim)
        pi, mu, sigma = model(x)
        
        assert pi.shape == (1, num_mixtures)
        assert mu.shape == (1, num_mixtures, output_dim)
        assert sigma.shape == (1, num_mixtures, output_dim)
        
        print(f"   ✅ Modelo creado y validado")
        print(f"      Tipo: {type(model).__name__}")
        print(f"      Input: {input_dim} -> Output: {output_dim}")
        print(f"      Mixtures: {num_mixtures}")
    
    print("\n✅ Todos los modelos se crean correctamente desde registry")


def test_convenience_functions():
    """Test funciones de conveniencia"""
    print("\n" + "="*60)
    print("TEST 5: Funciones de Conveniencia")
    print("="*60)
    
    print("\n5.1. list_models()")
    models = list_models()
    print(f"   ✅ {len(models)} modelos: {', '.join(models)}")
    
    print("\n5.2. get_config()")
    config = get_config('R700')
    print(f"   ✅ Config R700 obtenida: {config['name']}")
    
    print("\n5.3. validate_files()")
    validation = validate_files('UR5')
    print(f"   ✅ Validación UR5: {validation['all_valid']}")
    
    print("\n✅ Funciones de conveniencia funcionan correctamente")


def main():
    """Ejecutar todos los tests"""
    print("\n" + "="*60)
    print("VALIDACIÓN DE INFRAESTRUCTURA BASE - FASE 1")
    print("="*60)
    
    try:
        test_architectures()
        test_factory()
        test_registry()
        test_model_creation_from_registry()
        test_convenience_functions()
        
        print("\n" + "="*60)
        print("✅ TODOS LOS TESTS PASARON")
        print("="*60)
        print("\nInfraestructura base (Fase 1) completada exitosamente:")
        print("  ✅ Arquitecturas MDN flexibles (MDN_Base, MDN_UR5)")
        print("  ✅ Factory de modelos (create_mdn_from_config)")
        print("  ✅ Registro de modelos (ModelRegistry)")
        print("  ✅ Funciones de conveniencia")
        print("  ✅ Validación de archivos")
        print("\nPróximo paso: Fase 2 - Sistema de Refinamiento")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
