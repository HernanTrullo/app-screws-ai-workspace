import scipy.io as sio
import numpy as np
from datetime import datetime
import os


def generar_informe():
    """
    Lee los resultados de la cinemática inversa del SCARA y genera un informe en .txt
    """
    
    # Crear carpeta de informes si no existe
    os.makedirs("informe", exist_ok=True)
    
    # Cargar datos del archivo .mat
    print("Cargando datos...")
    data = sio.loadmat("data_probe/scara/resultados_IK_SCARA.mat")
    
    # Extraer datos
    errors = data["errors"].flatten()
    ik_times = data["ik_times"].flatten()
    total_times = data["total_times"].flatten()
    valid_errors = data["valid_errors"].flatten()
    valid_times = data["valid_times"].flatten()
    failed_cases_count = data["failed_cases_count"][0, 0]
    num_samples = data["num_samples"][0, 0]
    mdn_time_per_sample = data["mdn_time_per_sample"][0, 0]
    
    # Calcular estadísticas
    error_min = np.min(errors)
    error_max = np.max(errors)
    error_mean = np.mean(errors)
    error_std = np.std(errors)
    error_median = np.median(errors)
    
    valid_error_min = np.min(valid_errors)
    valid_error_max = np.max(valid_errors)
    valid_error_mean = np.mean(valid_errors)
    valid_error_std = np.std(valid_errors)
    valid_error_median = np.median(valid_errors)
    
    time_min = np.min(total_times) * 1000  # en ms
    time_max = np.max(total_times) * 1000
    time_mean = np.mean(total_times) * 1000
    time_std = np.std(total_times) * 1000
    time_median = np.median(total_times) * 1000
    
    valid_time_min = np.min(valid_times) * 1000
    valid_time_max = np.max(valid_times) * 1000
    valid_time_mean = np.mean(valid_times) * 1000
    valid_time_std = np.std(valid_times) * 1000
    valid_time_median = np.median(valid_times) * 1000
    
    porcentaje_validos = (len(valid_errors) / len(errors)) * 100
    
    # Generar nombre del archivo con fecha y hora
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"informe/informe_IK_SCARA_{timestamp}.txt"
    
    # Crear informe
    print(f"Generando informe en {filename}...")
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(" " * 20 + "INFORME DE CINEMÁTICA INVERSA - ROBOT SCARA\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Archivo de datos: data_probe/scara/resultados_IK_SCARA.mat\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("1. INFORMACIÓN GENERAL\n")
        f.write("-" * 80 + "\n")
        f.write(f"Número total de muestras: {num_samples}\n")
        f.write(f"Casos fallidos: {failed_cases_count}\n")
        f.write(f"Casos válidos (sin outliers): {len(valid_errors)}\n")
        f.write(f"Porcentaje de casos válidos: {porcentaje_validos:.2f}%\n")
        f.write(f"Tiempo promedio MDN por muestra: {mdn_time_per_sample * 1000:.4f} ms\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("2. ESTADÍSTICAS DE ERROR - TODOS LOS DATOS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Error mínimo:           {error_min:.6e} m\n")
        f.write(f"Error máximo:           {error_max:.6e} m\n")
        f.write(f"Error medio:            {error_mean:.6e} m\n")
        f.write(f"Desviación estándar:    {error_std:.6e} m\n")
        f.write(f"Error mediano:          {error_median:.6e} m\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("3. ESTADÍSTICAS DE ERROR - DATOS VÁLIDOS (SIN OUTLIERS)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Error mínimo:           {valid_error_min:.6e} m\n")
        f.write(f"Error máximo:           {valid_error_max:.6e} m\n")
        f.write(f"Error medio:            {valid_error_mean:.6e} m\n")
        f.write(f"Desviación estándar:    {valid_error_std:.6e} m\n")
        f.write(f"Error mediano:          {valid_error_median:.6e} m\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("4. ESTADÍSTICAS DE TIEMPO - TODOS LOS DATOS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Tiempo mínimo:          {time_min:.4f} ms\n")
        f.write(f"Tiempo máximo:          {time_max:.4f} ms\n")
        f.write(f"Tiempo medio:           {time_mean:.4f} ms\n")
        f.write(f"Desviación estándar:    {time_std:.4f} ms\n")
        f.write(f"Tiempo mediano:         {time_median:.4f} ms\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("5. ESTADÍSTICAS DE TIEMPO - DATOS VÁLIDOS (SIN OUTLIERS)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Tiempo mínimo:          {valid_time_min:.4f} ms\n")
        f.write(f"Tiempo máximo:          {valid_time_max:.4f} ms\n")
        f.write(f"Tiempo medio:           {valid_time_mean:.4f} ms\n")
        f.write(f"Desviación estándar:    {valid_time_std:.4f} ms\n")
        f.write(f"Tiempo mediano:         {valid_time_median:.4f} ms\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("6. PERCENTILES DE ERROR (DATOS VÁLIDOS)\n")
        f.write("-" * 80 + "\n")
        percentiles = [25, 50, 75, 90, 95, 99]
        for p in percentiles:
            valor = np.percentile(valid_errors, p)
            f.write(f"Percentil {p:2d}%:          {valor:.6e} m\n")
        f.write("\n")
        
        f.write("-" * 80 + "\n")
        f.write("7. PERCENTILES DE TIEMPO (DATOS VÁLIDOS)\n")
        f.write("-" * 80 + "\n")
        for p in percentiles:
            valor = np.percentile(valid_times, p) * 1000
            f.write(f"Percentil {p:2d}%:          {valor:.4f} ms\n")
        f.write("\n")
        
        f.write("-" * 80 + "\n")
        f.write("8. RESUMEN EJECUTIVO\n")
        f.write("-" * 80 + "\n")
        f.write(f"El sistema de cinemática inversa basado en MDN para el robot SCARA fue\n")
        f.write(f"evaluado con {num_samples} muestras. De estas, {len(valid_errors)} ({porcentaje_validos:.2f}%)\n")
        f.write(f"fueron consideradas válidas después de filtrar outliers.\n\n")
        f.write(f"El error medio de posicionamiento fue de {valid_error_mean:.6e} m, con un error\n")
        f.write(f"máximo de {valid_error_max:.6e} m. El tiempo medio de cálculo fue de {valid_time_mean:.4f} ms,\n")
        f.write(f"incluyendo la predicción de la red neuronal y la optimización.\n\n")
        
        if valid_error_mean < 1e-10:
            f.write("CONCLUSIÓN: Precisión excelente (error < 0.1 nm)\n")
        elif valid_error_mean < 1e-6:
            f.write("CONCLUSIÓN: Precisión muy buena (error < 1 μm)\n")
        elif valid_error_mean < 1e-3:
            f.write("CONCLUSIÓN: Precisión buena (error < 1 mm)\n")
        else:
            f.write("CONCLUSIÓN: Precisión aceptable (error >= 1 mm)\n")
        
        f.write("\n")
        f.write("=" * 80 + "\n")
        f.write(" " * 30 + "FIN DEL INFORME\n")
        f.write("=" * 80 + "\n")
    
    print(f"✅ Informe generado exitosamente: {filename}")
    print(f"\nResumen:")
    print(f"  - Muestras válidas: {len(valid_errors)}/{num_samples} ({porcentaje_validos:.2f}%)")
    print(f"  - Error medio: {valid_error_mean:.6e} m")
    print(f"  - Tiempo medio: {valid_time_mean:.4f} ms")


if __name__ == "__main__":
    generar_informe()
