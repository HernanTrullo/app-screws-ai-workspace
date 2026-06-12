"""
Análisis de Manipulabilidad para Robots
========================================
Este script analiza los archivos de manipulabilidad generados para diferentes robots
utilizando dos métodos: IA y Screws Theory.

Autor: Análisis de Manipulabilidad
Fecha: Diciembre 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import os
from pathlib import Path
import pandas as pd

# Configuración de rutas
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "entrenamientos" / "archivos_manipulability"
OUTPUT_DIR = PROJECT_ROOT / "out" / "analysis" / "manipulability"

# Robots a analizar
ROBOTS = {
    'endo': 'Endo (5 DOF)',
    'puma': 'PUMA 560',
    'r700': 'R700 (5 DOF)',
    'ur5': 'Universal Robots UR5',
    'scara': 'SCARA Robot'
}

# Métodos disponibles
METODOS = ['ia', 'screws']

def cargar_datos_manipulabilidad(robot, metodo):
    """
    Carga los datos de manipulabilidad desde archivos .mat
    
    Parameters:
    -----------
    robot : str
        Nombre del robot (endo, puma, r700, ur5)
    metodo : str
        Método utilizado (ia, screws)
        
    Returns:
    --------
    dict : Diccionario con los datos cargados
    """
    archivo = DATA_DIR / f"resultados_manipulabilidad_{metodo}_{robot}.mat"
    
    if not archivo.exists():
        print(f"⚠️  Archivo no encontrado: {archivo}")
        return None
    
    try:
        datos = loadmat(archivo)
        print(f"✓ Cargado: {archivo.name}")
        return datos
    except Exception as e:
        print(f"✗ Error al cargar {archivo.name}: {e}")
        return None

def extraer_metricas(datos, metodo):
    """
    Extrae métricas relevantes de los datos de manipulabilidad
    
    Parameters:
    -----------
    datos : dict
        Diccionario con datos cargados desde .mat
    metodo : str
        Método utilizado ('ia' o 'screws')
        
    Returns:
    --------
    dict : Diccionario con métricas calculadas
    """
    if datos is None:
        return None
    
    metricas = {}
    
    # Extraer datos según el método
    if metodo == 'ia':
        # Para IA: usar manipulability_valid (o manipulability_all si no existe valid)
        if 'manipulability_valid' in datos:
            arr = datos['manipulability_valid'].flatten()
            campo = 'manipulability_valid'
        elif 'manipulability_all' in datos:
            arr = datos['manipulability_all'].flatten()
            campo = 'manipulability_all'
        else:
            return None
            
        arr = arr[np.isfinite(arr)]
        
        if len(arr) > 0:
            metricas[campo] = {
                'media': np.mean(arr),
                'mediana': np.median(arr),
                'std': np.std(arr),
                'min': np.min(arr),
                'max': np.max(arr),
                'q25': np.percentile(arr, 25),
                'q75': np.percentile(arr, 75),
                'n_samples': len(arr),
                'datos': arr,
                'num_valid': len(arr),
                'num_total': datos.get('num_samples', [[0]])[0, 0] if 'num_samples' in datos else len(arr)
            }
            
    elif metodo == 'screws':
        # Para Screws: usar la mejor manipulabilidad de cada pose
        if 'manipulability_all' in datos and 'best_manipulability_idx' in datos:
            manip_all = datos['manipulability_all']  # Shape: (n_poses, n_solutions)
            best_idx = datos['best_manipulability_idx'].flatten().astype(int)
            
            # Extraer la mejor manipulabilidad para cada pose
            n_poses = manip_all.shape[0]
            best_manip = np.array([manip_all[i, best_idx[i]] for i in range(n_poses)])
            best_manip = best_manip[np.isfinite(best_manip)]
            
            # También calcular estadísticas de todas las soluciones
            all_manip = manip_all.flatten()
            all_manip = all_manip[np.isfinite(all_manip)]
            
            metricas['best_manipulability'] = {
                'media': np.mean(best_manip),
                'mediana': np.median(best_manip),
                'std': np.std(best_manip),
                'min': np.min(best_manip),
                'max': np.max(best_manip),
                'q25': np.percentile(best_manip, 25),
                'q75': np.percentile(best_manip, 75),
                'n_samples': len(best_manip),
                'datos': best_manip,
                'num_valid': len(best_manip),
                'num_total': datos.get('num_samples', [[0]])[0, 0] if 'num_samples' in datos else len(best_manip)
            }
            
            metricas['all_solutions'] = {
                'media': np.mean(all_manip),
                'mediana': np.median(all_manip),
                'std': np.std(all_manip),
                'min': np.min(all_manip),
                'max': np.max(all_manip),
                'n_samples': len(all_manip)
            }
    
    return metricas if metricas else None

def generar_estadisticas_comparativas():
    """
    Genera estadísticas comparativas para todos los robots y métodos
    """
    print("\n" + "="*80)
    print("ANÁLISIS DE MANIPULABILIDAD - COMPARACIÓN ENTRE ROBOTS Y MÉTODOS")
    print("="*80 + "\n")
    
    resultados_globales = {}
    
    for robot_key, robot_nombre in ROBOTS.items():
        print(f"\n{'='*60}")
        print(f"ROBOT: {robot_nombre} ({robot_key.upper()})")
        print(f"{'='*60}")
        
        resultados_globales[robot_key] = {}
        
        for metodo in METODOS:
            datos = cargar_datos_manipulabilidad(robot_key, metodo)
            
            if datos is not None:
                metricas = extraer_metricas(datos, metodo)
                resultados_globales[robot_key][metodo] = metricas
                
                print(f"\n  Método: {metodo.upper()}")
                print(f"  {'-'*50}")
                
                if metricas:
                    # Obtener el campo principal según el método
                    if metodo == 'ia':
                        campo_principal = 'manipulability_valid' if 'manipulability_valid' in metricas else 'manipulability_all'
                    else:
                        campo_principal = 'best_manipulability'
                    
                    if campo_principal in metricas:
                        stats = metricas[campo_principal]
                        print(f"\n    Manipulabilidad {'(mejores soluciones)' if metodo == 'screws' else '(válidas)'}:")
                        print(f"      • N° muestras:  {stats['n_samples']}")
                        print(f"      • N° válidas:   {stats.get('num_valid', stats['n_samples'])}")
                        print(f"      • N° totales:   {stats.get('num_total', stats['n_samples'])}")
                        print(f"      • Media:        {stats['media']:.6f}")
                        print(f"      • Mediana:      {stats['mediana']:.6f}")
                        print(f"      • Desv. Std:    {stats['std']:.6f}")
                        print(f"      • Mínimo:       {stats['min']:.6f}")
                        print(f"      • Máximo:       {stats['max']:.6f}")
                        print(f"      • Q25:          {stats['q25']:.6f}")
                        print(f"      • Q75:          {stats['q75']:.6f}")
                    
                    # Para Screws, mostrar también estadísticas de todas las soluciones
                    if metodo == 'screws' and 'all_solutions' in metricas:
                        stats_all = metricas['all_solutions']
                        print(f"\n    Todas las soluciones:")
                        print(f"      • N° total:     {stats_all['n_samples']}")
                        print(f"      • Media:        {stats_all['media']:.6f}")
                        print(f"      • Desv. Std:    {stats_all['std']:.6f}")
                        print(f"      • Rango:        [{stats_all['min']:.6f}, {stats_all['max']:.6f}]")
                else:
                    print("    ⚠️  No se pudieron extraer métricas")
    
    return resultados_globales

def crear_visualizaciones(resultados):
    """
    Crea visualizaciones comparativas de manipulabilidad
    
    Parameters:
    -----------
    resultados : dict
        Diccionario con resultados de todos los robots y métodos
    """
    print("\n" + "="*80)
    print("GENERANDO VISUALIZACIONES")
    print("="*80 + "\n")
    
    # Crear figura con subplots para cada robot de forma dinámica
    n_robots = len(ROBOTS)
    n_cols = 3
    n_rows = (n_robots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5.5, n_rows * 4.5))
    fig.suptitle('Análisis de Manipulabilidad por Robot y Método', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    for idx, (robot_key, robot_nombre) in enumerate(ROBOTS.items()):
        ax = axes[idx]
        
        if robot_key not in resultados or not resultados[robot_key]:
            ax.text(0.5, 0.5, f'Sin datos\n{robot_nombre}', 
                   ha='center', va='center', fontsize=12)
            ax.set_title(robot_nombre)
            continue
        
        datos_plot = []
        etiquetas = []
        colores = []
        
        for metodo in METODOS:
            if metodo in resultados[robot_key] and resultados[robot_key][metodo]:
                metricas = resultados[robot_key][metodo]
                # Obtener el campo principal según el método
                if metodo == 'ia':
                    campo = 'manipulability_valid' if 'manipulability_valid' in metricas else 'manipulability_all'
                else:
                    campo = 'best_manipulability'
                
                if campo in metricas:
                    datos_plot.append(metricas[campo]['datos'])
                    etiquetas.append(f"{metodo.upper()}")
                    colores.append('#3498db' if metodo == 'ia' else '#e74c3c')
        
        if datos_plot:
            bp = ax.boxplot(datos_plot, tick_labels=etiquetas, patch_artist=True,
                           showmeans=True, meanline=True)
            
            # Colorear las cajas
            for patch, color in zip(bp['boxes'], colores):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            
            ax.set_title(robot_nombre, fontweight='bold', fontsize=12)
            ax.set_ylabel('Índice de Manipulabilidad', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_xlabel('Método', fontsize=10)
        else:
            ax.text(0.5, 0.5, f'Sin datos válidos\n{robot_nombre}', 
                   ha='center', va='center', fontsize=12)
            ax.set_title(robot_nombre)
    
    # Ocultar ejes no utilizados
    for i in range(n_robots, n_rows * n_cols):
        axes[i].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajustar para el suptitle
    
    # Guardar figura
    output_path = OUTPUT_DIR / "analisis_manipulabilidad_comparativo.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico guardado en: {output_path}")
    
    plt.show()

def generar_tabla_resumen(resultados):
    """
    Genera una tabla resumen con las métricas principales
    
    Parameters:
    -----------
    resultados : dict
        Diccionario con resultados de todos los robots y métodos
    """
    print("\n" + "="*80)
    print("TABLA RESUMEN DE MANIPULABILIDAD")
    print("="*80 + "\n")
    
    datos_tabla = []
    
    for robot_key, robot_nombre in ROBOTS.items():
        if robot_key not in resultados:
            continue
        
        for metodo in METODOS:
            if metodo in resultados[robot_key] and resultados[robot_key][metodo]:
                metricas = resultados[robot_key][metodo]
                # Obtener el campo principal según el método
                if metodo == 'ia':
                    campo = 'manipulability_valid' if 'manipulability_valid' in metricas else 'manipulability_all'
                else:
                    campo = 'best_manipulability'
                
                if campo in metricas:
                    stats = metricas[campo]
                    
                    datos_tabla.append({
                        'Robot': robot_nombre,
                        'Método': metodo.upper(),
                        'N° Muestras': stats['n_samples'],
                        'N° Válidas': stats.get('num_valid', stats['n_samples']),
                        'Media': f"{stats['media']:.6f}",
                        'Mediana': f"{stats['mediana']:.6f}",
                        'Desv. Std': f"{stats['std']:.6f}",
                        'Mínimo': f"{stats['min']:.6f}",
                        'Máximo': f"{stats['max']:.6f}"
                    })
    
    if datos_tabla:
        df = pd.DataFrame(datos_tabla)
        print(df.to_string(index=False))
        
        # Guardar CSV
        csv_path = OUTPUT_DIR / "resumen_manipulabilidad.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Tabla guardada en: {csv_path}")
    else:
        print("⚠️  No hay datos para generar tabla")

def analisis_comparativo_metodos(resultados):
    """
    Compara los resultados entre métodos IA y Screws para cada robot
    
    Parameters:
    -----------
    resultados : dict
        Diccionario con resultados de todos los robots y métodos
    """
    print("\n" + "="*80)
    print("COMPARACIÓN DIRECTA: IA vs SCREWS THEORY")
    print("="*80 + "\n")
    
    for robot_key, robot_nombre in ROBOTS.items():
        if robot_key not in resultados:
            continue
        
        if 'ia' in resultados[robot_key] and 'screws' in resultados[robot_key]:
            print(f"\n{robot_nombre}:")
            print("-" * 60)
            
            metricas_ia = resultados[robot_key]['ia']
            metricas_screws = resultados[robot_key]['screws']
            
            if metricas_ia and metricas_screws:
                # Obtener campos principales
                campo_ia = 'manipulability_valid' if 'manipulability_valid' in metricas_ia else 'manipulability_all'
                campo_screws = 'best_manipulability'
                
                if campo_ia in metricas_ia and campo_screws in metricas_screws:
                    media_ia = metricas_ia[campo_ia]['media']
                    media_screws = metricas_screws[campo_screws]['media']
                    mediana_ia = metricas_ia[campo_ia]['mediana']
                    mediana_screws = metricas_screws[campo_screws]['mediana']
                    
                    diff_absoluta = media_ia - media_screws
                    diff_relativa = ((media_ia - media_screws) / media_screws) * 100 if media_screws != 0 else 0
                    
                    print(f"  Media IA:           {media_ia:.6f}")
                    print(f"  Media Screws:       {media_screws:.6f}")
                    print(f"  Diferencia:         {diff_absoluta:.6f}")
                    print(f"  Diferencia (%):     {diff_relativa:.2f}%")
                    print(f"")
                    print(f"  Mediana IA:         {mediana_ia:.6f}")
                    print(f"  Mediana Screws:     {mediana_screws:.6f}")
                    
                    # Determinar cuál método tiene mejor manipulabilidad promedio
                    if media_ia > media_screws:
                        print(f"  ➜ IA tiene mayor manipulabilidad promedio (+{diff_relativa:.2f}%)")
                    elif media_screws > media_ia:
                        print(f"  ➜ Screws tiene mayor manipulabilidad promedio (+{abs(diff_relativa):.2f}%)")
                    else:
                        print(f"  ➜ Ambos métodos tienen igual manipulabilidad promedio")

def main():
    """
    Función principal para ejecutar el análisis completo
    """
    print("\n" + "="*80)
    print(" "*15 + "ANÁLISIS DE MANIPULABILIDAD DE ROBOTS")
    print("="*80)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verificar que existe el directorio
    if not DATA_DIR.exists():
        print(f"\n✗ Error: No se encuentra el directorio {DATA_DIR}")
        return
    
    # 1. Generar estadísticas comparativas
    resultados = generar_estadisticas_comparativas()
    
    # 2. Crear visualizaciones
    try:
        crear_visualizaciones(resultados)
    except Exception as e:
        print(f"\n⚠️  Error al crear visualizaciones: {e}")
    
    # 3. Generar tabla resumen
    try:
        generar_tabla_resumen(resultados)
    except Exception as e:
        print(f"\n⚠️  Error al generar tabla resumen: {e}")
    
    # 4. Análisis comparativo entre métodos
    analisis_comparativo_metodos(resultados)
    
    print("\n" + "="*80)
    print("ANÁLISIS COMPLETADO")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
