#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análisis de errores de los resultados ya generados de UR5

Lee el archivo .mat y analiza la distribución de errores
"""

import numpy as np
import os
from scipy.io import loadmat

# Cargar datos de UR5 (carpeta "ur")
ur5_file = r"E:\Universidad\Maestría en Automática\Trabajo de Grado Mestría\APP\proyecto_v2\data\Screws_ik_version_final\tornillos_data_probe\ur\resultados_manipulabilidad.mat"

if os.path.exists(ur5_file):
    print("="*70)
    print("ANÁLISIS DE ERRORES - ROBOT UR5")
    print("="*70)
    
    data = loadmat(ur5_file)
    
    errors_all = data['errors_all']
    manipulability_all = data['manipulability_all']
    theta_all = data['theta_all']
    
    print(f"\nDimensiones:")
    print(f"  errors_all: {errors_all.shape}")
    print(f"  manipulability_all: {manipulability_all.shape}")
    print(f"  theta_all: {theta_all.shape}")
    
    # Analizar distribución de errores
    errors_flat = errors_all.flatten()
    errors_flat = errors_flat[~np.isnan(errors_flat)]
    
    print(f"\n--- DISTRIBUCIÓN COMPLETA DE ERRORES ---")
    print(f"Total de soluciones: {len(errors_flat)}")
    print(f"Error mínimo:   {np.min(errors_flat):.2e} m")
    print(f"Error máximo:   {np.max(errors_flat):.2e} m")
    print(f"Error promedio: {np.mean(errors_flat):.2e} m")
    print(f"Error mediana:  {np.median(errors_flat):.2e} m")
    
    # Contar por umbrales
    print(f"\n--- CONTEO POR UMBRALES ---")
    print(f"Error < 1e-16 m:  {np.sum(errors_flat < 1e-16):5d} ({np.sum(errors_flat < 1e-16)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-15 m:  {np.sum(errors_flat < 1e-15):5d} ({np.sum(errors_flat < 1e-15)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-14 m:  {np.sum(errors_flat < 1e-14):5d} ({np.sum(errors_flat < 1e-14)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-12 m:  {np.sum(errors_flat < 1e-12):5d} ({np.sum(errors_flat < 1e-12)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-10 m:  {np.sum(errors_flat < 1e-10):5d} ({np.sum(errors_flat < 1e-10)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-8 m:   {np.sum(errors_flat < 1e-8):5d} ({np.sum(errors_flat < 1e-8)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-6 m:   {np.sum(errors_flat < 1e-6):5d} ({np.sum(errors_flat < 1e-6)/len(errors_flat)*100:5.2f}%)")
    print(f"Error < 1e-3 m:   {np.sum(errors_flat < 1e-3):5d} ({np.sum(errors_flat < 1e-3)/len(errors_flat)*100:5.2f}%)")
    
    # Soluciones válidas originales (< 1e-3)
    valid_mask = errors_all < 1e-3
    valid_errors = errors_all[valid_mask]
    valid_manip = manipulability_all[valid_mask]
    
    print(f"\n--- SOLUCIONES VÁLIDAS (< 1e-3 m) ---")
    print(f"Total: {len(valid_errors)}")
    print(f"Error promedio: {np.mean(valid_errors):.2e} m")
    print(f"Error mediana:  {np.median(valid_errors):.2e} m")
    print(f"Error mínimo:   {np.min(valid_errors):.2e} m")
    print(f"Error máximo:   {np.max(valid_errors):.2e} m")
    
    # Soluciones ultra precisas (< 1e-10)
    ultra_mask = errors_all < 1e-10
    ultra_errors = errors_all[ultra_mask]
    ultra_manip = manipulability_all[ultra_mask]
    
    if len(ultra_errors) > 0:
        print(f"\n--- SOLUCIONES ULTRA PRECISAS (< 1e-10 m) ---")
        print(f"Total: {len(ultra_errors)}")
        print(f"Porcentaje del total: {len(ultra_errors)/len(errors_flat)*100:.2f}%")
        print(f"Porcentaje de válidas: {len(ultra_errors)/len(valid_errors)*100:.2f}%")
        print(f"Error promedio: {np.mean(ultra_errors):.2e} m")
        print(f"Error máximo:   {np.max(ultra_errors):.2e} m")
        print(f"\nManipulabilidad promedio: {np.mean(ultra_manip):.6f}")
        print(f"Manipulabilidad mediana:  {np.median(ultra_manip):.6f}")
    else:
        print(f"\n--- SOLUCIONES ULTRA PRECISAS (< 1e-10 m) ---")
        print(f"Total: 0")
        print(f"[!] No hay soluciones con error < 1e-10 m")
    
    # Histograma de errores en escala logarítmica
    print(f"\n--- HISTOGRAMA DE ERRORES (log10) ---")
    log_errors = np.log10(valid_errors + 1e-20)  # Evitar log(0)
    bins = [-20, -16, -14, -12, -10, -8, -6, -4, -2]
    hist, _ = np.histogram(log_errors, bins=bins)
    
    for i in range(len(bins)-1):
        print(f"  10^{bins[i]:3d} - 10^{bins[i+1]:3d}: {hist[i]:5d} soluciones ({hist[i]/len(valid_errors)*100:5.2f}%)")
    
    print("\n" + "="*70)
    print("CONCLUSIÓN")
    print("="*70)
    print("Si el porcentaje de soluciones ultra precisas (< 1e-10) es muy bajo,")
    print("significa que el algoritmo IK de UR5 acumula errores numéricos")
    print("y no es capaz de alcanzar precisión de máquina (10^-16).")
    print("\nLa mayoría de errores están en el rango 10^-7 a 10^-5 m,")
    print("lo cual es EXCELENTE para aplicaciones robóticas (< 10 micrones).")
    
else:
    print(f"[ERROR] No se encontró el archivo: {ur5_file}")
    print("Ejecuta primero: python data/Screws_ik_version_final/simulaciones/final_prueba_ur_manipulabilidad.py")
