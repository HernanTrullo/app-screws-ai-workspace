"""
Script de prueba para verificar la generación de datasets
"""
import numpy as np
from controller.controller_dataset import (
    generate_dataset, 
    save_dataset, 
    generate_recommended_filename,
    get_dataset_info
)

# Configuración de prueba: Robot 3DOF (RRR)
test_robot_params = {
    'gama': {0: '0', 1: '0', 2: '0'},  # 3 articulaciones rotacionales
    'alpha': {0: '0', 1: '-90', 2: '90'},
    'd': {0: '0', 1: '0', 2: '0'},
    'theta': {0: 'th1', 1: 'th2', 2: 'th3'},
    'r': {0: '0', 1: '0', 2: '0'}
}

def test_filename_generation():
    """Prueba la generación de nombres de archivo"""
    print("=" * 60)
    print("TEST 1: Generación de nombre de archivo")
    print("=" * 60)
    
    filename = generate_recommended_filename(test_robot_params)
    print(f"Nombre generado: {filename}")
    print(f"Formato esperado: dataset_3DOF_3R_YYYYMMDD_HHMMSS")
    print("✓ Test pasado\n")
    
    return filename

def test_small_dataset_generation():
    """Prueba la generación de un dataset pequeño"""
    print("=" * 60)
    print("TEST 2: Generación de dataset pequeño (100 muestras)")
    print("=" * 60)
    
    progress_count = [0]
    
    def progress_callback(progress, current, total):
        if current % 25 == 0:  # Imprimir cada 25 muestras
            print(f"Progreso: {progress:.1f}% ({current}/{total})")
        progress_count[0] = current
    
    try:
        X, Y = generate_dataset(test_robot_params, num_samples=100, progress_callback=progress_callback)
        
        print(f"\n✓ Dataset generado exitosamente")
        print(f"  X shape: {X.shape} (poses cartesianas)")
        print(f"  Y shape: {Y.shape} (configuraciones articulares)")
        print(f"  Muestras procesadas: {progress_count[0]}")
        
        # Verificar rangos
        print(f"\n📊 Estadísticas de X (cartesiano):")
        print(f"  Posición X: [{X[:, 0].min():.3f}, {X[:, 0].max():.3f}]")
        print(f"  Posición Y: [{X[:, 1].min():.3f}, {X[:, 1].max():.3f}]")
        print(f"  Posición Z: [{X[:, 2].min():.3f}, {X[:, 2].max():.3f}]")
        print(f"  Roll:       [{X[:, 3].min():.3f}, {X[:, 3].max():.3f}]")
        print(f"  Pitch:      [{X[:, 4].min():.3f}, {X[:, 4].max():.3f}]")
        print(f"  Yaw:        [{X[:, 5].min():.3f}, {X[:, 5].max():.3f}]")
        
        print(f"\n📊 Estadísticas de Y (articular):")
        for i in range(Y.shape[1]):
            print(f"  q{i+1}: [{Y[:, i].min():.3f}, {Y[:, i].max():.3f}]")
        
        print("\n✓ Test pasado\n")
        return X, Y
        
    except Exception as e:
        print(f"✗ Error: {e}")
        raise

def test_save_dataset(X, Y, filename):
    """Prueba el guardado del dataset"""
    print("=" * 60)
    print("TEST 3: Guardado de dataset")
    print("=" * 60)
    
    try:
        project_path, docs_path = save_dataset(X, Y, f"test_{filename}")
        
        print(f"✓ Dataset guardado exitosamente")
        print(f"  Ruta proyecto: {project_path}")
        print(f"  Ruta documentos: {docs_path}")
        
        # Verificar que se puede leer
        info = get_dataset_info(project_path)
        print(f"\n📋 Información del archivo guardado:")
        print(f"  Muestras: {info['num_samples']}")
        print(f"  Articulaciones: {info['num_joints']}")
        print(f"  Timestamp: {info['timestamp']}")
        
        print("\n✓ Test pasado\n")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        raise

def run_all_tests():
    """Ejecuta todos los tests"""
    print("\n" + "=" * 60)
    print("INICIANDO TESTS DE GENERACIÓN DE DATASETS")
    print("=" * 60 + "\n")
    
    try:
        # Test 1: Nombre de archivo
        filename = test_filename_generation()
        
        # Test 2: Generación de dataset
        X, Y = test_small_dataset_generation()
        
        # Test 3: Guardado
        test_save_dataset(X, Y, filename)
        
        print("=" * 60)
        print("✓ TODOS LOS TESTS PASARON EXITOSAMENTE")
        print("=" * 60 + "\n")
        
        return True
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("✗ TESTS FALLARON")
        print(f"Error: {e}")
        print("=" * 60 + "\n")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
