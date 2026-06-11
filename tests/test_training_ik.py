"""
Test del sistema de entrenamiento de IK
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from controller.controller_ia import get_available_datasets, train_model


def test_list_datasets():
    """Prueba listar datasets disponibles"""
    print("=" * 60)
    print("TEST: Listar Datasets Disponibles")
    print("=" * 60)
    
    datasets = get_available_datasets()
    
    if not datasets:
        print("⚠ No se encontraron datasets")
        print("\nPor favor, genere un dataset primero desde la aplicación")
        return None
    
    print(f"\nDatasets encontrados: {len(datasets)}")
    print()
    
    for i, ds in enumerate(datasets, 1):
        size_mb = ds['size'] / (1024 * 1024)
        print(f"{i}. {ds['filename']}")
        print(f"   Tamaño: {size_mb:.2f} MB")
        print(f"   Ruta: {ds['path']}")
        print()
    
    return datasets


def test_training(dataset_path, epochs=10):
    """Prueba el entrenamiento del modelo"""
    print("=" * 60)
    print("TEST: Entrenamiento de Modelo IK")
    print("=" * 60)
    print()
    
    def log_callback(message):
        """Callback para mostrar mensajes"""
        print(f"  {message}")
    
    try:
        model_path = train_model(
            dataset_path=dataset_path,
            epochs=epochs,
            batch_size=256,
            lr=0.001,
            log_callback=log_callback
        )
        
        print()
        print("=" * 60)
        print("✓ Test completado exitosamente")
        print(f"✓ Modelo guardado en: {model_path}")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print()
        print("=" * 60)
        print(f"✗ Error durante el test:")
        print(f"  {str(e)}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "TEST DE ENTRENAMIENTO IK" + " " * 24 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    # Listar datasets
    datasets = test_list_datasets()
    
    if datasets:
        print()
        print("Usando el dataset más reciente para el test...")
        print()
        
        # Entrenar con el dataset más reciente (solo 10 épocas para prueba rápida)
        success = test_training(datasets[0]['path'], epochs=10)
        
        if success:
            print()
            print("✓ Todos los tests pasaron correctamente")
        else:
            print()
            print("✗ Algunos tests fallaron")
    else:
        print()
        print("No se pueden ejecutar los tests sin datasets")
