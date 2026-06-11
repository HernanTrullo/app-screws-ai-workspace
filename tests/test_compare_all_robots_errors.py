#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análisis comparativo de errores de todos los robots
"""

import numpy as np
import os
from scipy.io import loadmat

base_dir = r"E:\Universidad\Maestría en Automática\Trabajo de Grado Mestría\APP\proyecto_v2\data\Screws_ik_version_final\tornillos_data_probe"

robots = {
    'PUMA': os.path.join(base_dir, 'puma', 'resultados_manipulabilidad.mat'),
    'UR5': os.path.join(base_dir, 'ur', 'resultados_manipulabilidad.mat'),
    'R700': os.path.join(base_dir, 'r700', 'resultados_manipulabilidad.mat'),
    'SCARA': os.path.join(base_dir, 'scara', 'resultados_manipulabilidad.mat'),
    'ENDO': os.path.join(base_dir, 'endo', 'resultados_manipulabilidad.mat')
}

print("="*80)
print("ANÁLISIS COMPARATIVO DE ERRORES - TODOS LOS ROBOTS")
print("="*80)

for robot_name, filepath in robots.items():
    if os.path.exists(filepath):
        print(f"\n{'-'*80}")
        print(f"ROBOT: {robot_name}")
        print(f"{'-'*80}")
        
        data = loadmat(filepath)
        errors_all = data['errors_all']
        
        # Filtrar NaN
        errors_flat = errors_all.flatten()
        errors_flat = errors_flat[~np.isnan(errors_flat)]
        
        # Estadísticas básicas
        print(f"\nTotal de soluciones: {len(errors_flat)}")
        print(f"Error mínimo:   {np.min(errors_flat):.2e} m")
        print(f"Error máximo:   {np.max(errors_flat):.2e} m")
        print(f"Error promedio: {np.mean(errors_flat):.2e} m")
        print(f"Error mediana:  {np.median(errors_flat):.2e} m")
        
        # Conteo por umbrales
        print(f"\nDistribución de errores:")
        print(f"  < 1e-16 m:  {np.sum(errors_flat < 1e-16):5d} ({np.sum(errors_flat < 1e-16)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-15 m:  {np.sum(errors_flat < 1e-15):5d} ({np.sum(errors_flat < 1e-15)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-14 m:  {np.sum(errors_flat < 1e-14):5d} ({np.sum(errors_flat < 1e-14)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-12 m:  {np.sum(errors_flat < 1e-12):5d} ({np.sum(errors_flat < 1e-12)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-10 m:  {np.sum(errors_flat < 1e-10):5d} ({np.sum(errors_flat < 1e-10)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-8 m:   {np.sum(errors_flat < 1e-8):5d} ({np.sum(errors_flat < 1e-8)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-6 m:   {np.sum(errors_flat < 1e-6):5d} ({np.sum(errors_flat < 1e-6)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-4 m:   {np.sum(errors_flat < 1e-4):5d} ({np.sum(errors_flat < 1e-4)/len(errors_flat)*100:5.2f}%)")
        print(f"  < 1e-3 m:   {np.sum(errors_flat < 1e-3):5d} ({np.sum(errors_flat < 1e-3)/len(errors_flat)*100:5.2f}%)")
        
        # Soluciones con error > 1e-10
        bad_errors = errors_flat[errors_flat >= 1e-10]
        if len(bad_errors) > 0:
            print(f"\n[!] Soluciones con error >= 1e-10 m: {len(bad_errors)}")
            print(f"    Errores: {bad_errors[:10] if len(bad_errors) > 10 else bad_errors}")
            if len(bad_errors) > 10:
                print(f"    ... y {len(bad_errors)-10} más")
        else:
            print(f"\n[OK] Todas las soluciones tienen error < 1e-10 m")
            
    else:
        print(f"\n{'-'*80}")
        print(f"ROBOT: {robot_name}")
        print(f"{'-'*80}")
        print(f"[ERROR] Archivo no encontrado: {filepath}")

print("\n" + "="*80)
print("RESUMEN COMPARATIVO")
print("="*80)

summary = []
for robot_name, filepath in robots.items():
    if os.path.exists(filepath):
        data = loadmat(filepath)
        errors_all = data['errors_all']
        errors_flat = errors_all.flatten()
        errors_flat = errors_flat[~np.isnan(errors_flat)]
        
        valid_mask = errors_flat < 1e-3
        valid_errors = errors_flat[valid_mask]
        
        ultra_mask = errors_flat < 1e-10
        ultra_errors = errors_flat[ultra_mask]
        
        summary.append({
            'robot': robot_name,
            'total': len(errors_flat),
            'valid': len(valid_errors),
            'ultra': len(ultra_errors),
            'err_min': np.min(errors_flat),
            'err_max': np.max(errors_flat),
            'err_mean_valid': np.mean(valid_errors),
            'err_mean_ultra': np.mean(ultra_errors) if len(ultra_errors) > 0 else np.nan
        })

print(f"\n{'Robot':<10} {'Total':>7} {'Válidas':>8} {'Ultra':>7} {'Err.Min':>12} {'Err.Max':>12} {'Err.Medio(válidas)':>20} {'Err.Medio(ultra)':>20}")
print("-"*115)
for s in summary:
    print(f"{s['robot']:<10} {s['total']:>7} {s['valid']:>8} {s['ultra']:>7} {s['err_min']:>12.2e} {s['err_max']:>12.2e} {s['err_mean_valid']:>20.2e} {s['err_mean_ultra']:>20.2e}")

print("\n" + "="*80)
print("CONCLUSIÓN")
print("="*80)
print("Robots con error promedio < 1e-15 m (precisión casi máquina):")
for s in summary:
    if s['err_mean_ultra'] < 1e-15:
        print(f"  - {s['robot']}: {s['err_mean_ultra']:.2e} m")

print("\nRobots con error promedio > 1e-15 m (acumulación de errores numéricos):")
for s in summary:
    if s['err_mean_ultra'] >= 1e-15 and not np.isnan(s['err_mean_ultra']):
        print(f"  - {s['robot']}: {s['err_mean_ultra']:.2e} m")
