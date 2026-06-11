import numpy as np
from scipy.io import savemat
from robot_scara import mgd_scara
import time


def generar_dataset_scara(num_muestras=1000000, archivo_salida='dataset_scara.mat'):
    """
    Genera un dataset de configuraciones del robot SCARA y sus posiciones cartesianas.
    
    Parámetros:
    -----------
    num_muestras : int
        Número de muestras a generar (default: 1,000,000)
    archivo_salida : str
        Nombre del archivo .mat de salida
    
    Rangos de las articulaciones:
    - q1, q2, q3: [-π, π]
    - q4: [0, 0.35]
    """
    
    print("=" * 70)
    print("GENERACIÓN DE DATASET SCARA")
    print("=" * 70)
    print(f"Número de muestras: {num_muestras:,}")
    print(f"Archivo de salida: {archivo_salida}")
    print("\nRangos de articulaciones:")
    print("  q1: [-π, π] radianes")
    print("  q2: [-π, π] radianes")
    print("  q3: [-π, π] radianes")
    print("  q4: [0, 0.35] metros")
    print("=" * 70)
    
    # Inicializar arrays para almacenar los datos
    q1_data = np.zeros(num_muestras)
    q2_data = np.zeros(num_muestras)
    q3_data = np.zeros(num_muestras)
    q4_data = np.zeros(num_muestras)
    x_data = np.zeros(num_muestras)
    y_data = np.zeros(num_muestras)
    z_data = np.zeros(num_muestras)
    
    print("\nGenerando muestras aleatorias...")
    inicio = time.time()
    
    # Generar todas las muestras aleatorias
    q1_data = np.random.uniform(-np.pi, np.pi, num_muestras)
    q2_data = np.random.uniform(-np.pi, np.pi, num_muestras)
    q3_data = np.random.uniform(-np.pi, np.pi, num_muestras)
    q4_data = np.random.uniform(0, 0.35, num_muestras)
    
    print("Calculando cinemática directa...")
    
    # Calcular la cinemática directa para cada muestra
    for i in range(num_muestras):
        # Mostrar progreso cada 100,000 muestras
        if (i + 1) % 100000 == 0:
            progreso = (i + 1) / num_muestras * 100
            tiempo_transcurrido = time.time() - inicio
            tiempo_estimado = (tiempo_transcurrido / (i + 1)) * (num_muestras - i - 1)
            print(f"  Progreso: {i+1:,}/{num_muestras:,} ({progreso:.1f}%) - "
                  f"Tiempo transcurrido: {tiempo_transcurrido:.1f}s - "
                  f"Tiempo estimado restante: {tiempo_estimado:.1f}s")
        
        # Calcular posición cartesiana
        posicion = mgd_scara(q1_data[i], q2_data[i], q3_data[i], q4_data[i])
        x_data[i] = posicion[0]
        y_data[i] = posicion[1]
        z_data[i] = posicion[2]
    
    tiempo_total = time.time() - inicio
    print(f"\nCálculos completados en {tiempo_total:.2f} segundos")
    
    # Crear matrices X (entradas: cartesianas) e y (salidas: articulares)
    X = np.column_stack((x_data, y_data, z_data))
    y = np.column_stack((q1_data, q2_data, q3_data, q4_data))
    
    # Crear diccionario con los datos
    datos = {
        'X': X,
        'y': y,
        'num_muestras': num_muestras,
        'descripcion': 'Dataset SCARA - Cinemática Directa'
    }
    
    # Guardar en archivo .mat
    print(f"\nGuardando datos en {archivo_salida}...")
    savemat(archivo_salida, datos)
    
    # Mostrar estadísticas del dataset
    print("\n" + "=" * 70)
    print("ESTADÍSTICAS DEL DATASET")
    print("=" * 70)
    
    print("\nArticulaciones:")
    print(f"  q1: min={np.min(q1_data):.4f}, max={np.max(q1_data):.4f}, media={np.mean(q1_data):.4f}")
    print(f"  q2: min={np.min(q2_data):.4f}, max={np.max(q2_data):.4f}, media={np.mean(q2_data):.4f}")
    print(f"  q3: min={np.min(q3_data):.4f}, max={np.max(q3_data):.4f}, media={np.mean(q3_data):.4f}")
    print(f"  q4: min={np.min(q4_data):.4f}, max={np.max(q4_data):.4f}, media={np.mean(q4_data):.4f}")
    
    print("\nPosiciones cartesianas:")
    print(f"  x: min={np.min(x_data):.4f}, max={np.max(x_data):.4f}, media={np.mean(x_data):.4f}")
    print(f"  y: min={np.min(y_data):.4f}, max={np.max(y_data):.4f}, media={np.mean(y_data):.4f}")
    print(f"  z: min={np.min(z_data):.4f}, max={np.max(z_data):.4f}, media={np.mean(z_data):.4f}")
    
    print("\n" + "=" * 70)
    print(f"Dataset guardado exitosamente en: {archivo_salida}")
    print(f"Tiempo total: {tiempo_total:.2f} segundos")
    print("=" * 70)
    
    return datos


if __name__ == "__main__":
    # Generar dataset de 1 millón de muestras
    generar_dataset_scara(
        num_muestras=1000000,
        archivo_salida='SCARA/dataset_scara.mat'
    )
