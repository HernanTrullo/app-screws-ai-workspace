from core.toolbox.IA.src.trainer import MDNTrainer
import torch
import os
from pathlib import Path


def get_available_datasets():
    """
    Retorna lista de datasets disponibles en el directorio del proyecto
    """
    datasets_path = "data/data_articular_cartesiano"
    
    if not os.path.exists(datasets_path):
        return []
    
    datasets = []
    for file in os.listdir(datasets_path):
        if file.endswith('.mat'):
            file_path = os.path.join(datasets_path, file)
            datasets.append({
                'filename': file,
                'path': file_path,
                'size': os.path.getsize(file_path)
            })
    
    # Ordenar por fecha de modificación (más reciente primero)
    datasets.sort(key=lambda x: os.path.getmtime(x['path']), reverse=True)
    
    return datasets


def train_model(dataset_path, epochs=100, batch_size=256, lr=0.001, log_callback=None):
    """
    Entrena el modelo de IA usando un dataset específico.
    
    Parameters:
        dataset_path: ruta al archivo .mat del dataset
        epochs: número de épocas de entrenamiento
        batch_size: tamaño del batch
        lr: learning rate
        log_callback: función para mostrar logs en la interfaz
    
    Returns:
        str: ruta donde se guardó el modelo
    """
    def log(message):
        """Helper para logging"""
        print(message)
        if log_callback:
            log_callback(message)
    
    log("=" * 60)
    log(f"Iniciando entrenamiento de modelo de IA")
    log(f"Dataset: {os.path.basename(dataset_path)}")
    log("=" * 60)
    
    # Cargar dataset y extraer dimensiones
    import scipy.io as sio
    data = sio.loadmat(dataset_path)
    X = data['x']  # Poses cartesianas (n_samples, n_dims)
    Y = data['y']  # Configuraciones articulares (n_samples, n_joints)
    
    log(f"Dataset cargado correctamente:")
    log(f"  • Muestras: {X.shape[0]:,}")
    log(f"  • Dimensión entrada (pose): {X.shape[1]}")
    log(f"  • Dimensión salida (articulaciones): {Y.shape[1]}")
    log("")
    
    # Extraer solo x, y, z (primeras 3 columnas de X)
    X_xyz = X[:, :3]  # Solo posiciones x, y, z
    
    log(f"Configuración de entrenamiento:")
    log(f"  • Entrada: x, y, z (posición cartesiana)")
    log(f"  • Salida: q1, q2, ..., q{Y.shape[1]} (valores articulares)")
    log(f"  • Épocas: {epochs}")
    log(f"  • Batch size: {batch_size}")
    log(f"  • Learning rate: {lr}")
    log("=" * 60)
    log("")
    
    # Crear trainer con dimensiones correctas
    trainer = MDNTrainer(
        X=X_xyz,  # Entrada: x, y, z
        Y=Y,       # Salida: q1, q2, ..., qn
        input_dim=3,  # x, y, z
        output_dim=Y.shape[1],  # número de articulaciones
        num_mixtures=5,
        batch_size=batch_size,
        lr=lr
    )
    
    log("Modelo creado exitosamente")
    log(f"Arquitectura: 3 → 128 → 128 → {Y.shape[1]} (con MDN)")
    log("")
    
    # Entrenar con callback para logging
    trainer.train(epochs=epochs, log_callback=log)
    
    # Guardar modelo
    model_filename = 'modelo_ik_entrenado.pth'
    trainer.save_model(model_filename)
    
    log("")
    log("=" * 60)
    log(f"✓ Entrenamiento completado exitosamente!")
    log(f"✓ Modelo guardado como: {model_filename}")
    log("=" * 60)
    
    return model_filename


# Ejemplo de muestreo
#x_example = torch.randn(1, 3)  # x, y, z
#output = trainer.sample(x_example)
#print("Sampled output:", output)