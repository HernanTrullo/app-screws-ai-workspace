"""
Buscar poses que alcancen precisión ultra-alta (< 10^-15 m)
"""
import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
from core.toolbox.IA.src.predictor import create_predictor
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA

print('='*80)
print('BUSQUEDA: Poses que alcanzan precision de 10^-16 m')
print('='*80)

predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)

# Usar el mismo rango que el codigo original
np.random.seed(42)
range_px = [0.1, 0.3]
range_py = [0.1, 0.3]
range_pz = [0.2, 0.3]

print('\nBuscando poses que alcancen < 10^-15 m...\n')
print(f'{"#":<3} | {"Pose":<35} | {"Error final":>14} | {"Nivel":<15}')
print('-'*80)

poses_buenas = []

for i in range(200):
    px = np.random.uniform(range_px[0], range_px[1])
    py = np.random.uniform(range_py[0], range_py[1])
    pz = np.random.uniform(range_pz[0], range_pz[1])
    pose = np.array([px, py, pz])
    
    result = predictor.predict(pose, return_metrics=True)
    error_m = result['error_final_mm'] / 1000.0
    
    if error_m < 1e-14:
        nivel = '*** < 10^-16 m' if error_m < 1e-16 else '** < 10^-15 m' if error_m < 1e-15 else '* < 10^-14 m'
        pose_str = f'[{px:.4f}, {py:.4f}, {pz:.4f}]'
        print(f'{len(poses_buenas)+1:<3} | {pose_str:<35} | {error_m:>12.3e} m | {nivel:<15}')
        poses_buenas.append((pose, error_m))
        
        if len(poses_buenas) >= 10:
            break

print('\n' + '='*80)
print('RECOMENDACIONES PARA PROBAR EN LA APP')
print('='*80)

if poses_buenas:
    print('\nCopia y pega estas poses en la app:\n')
    for i, (pose, error) in enumerate(poses_buenas[:5], 1):
        print(f'{i}. x={pose[0]:.4f}, y={pose[1]:.4f}, z={pose[2]:.4f}')
        print(f'   Resultado esperado: ~{error:.2e} m')
        print()
else:
    print('\nNo se encontraron poses con error < 10^-14 m')
    print('Probando con umbral menos estricto...\n')
    
    # Buscar las 5 mejores
    errores_y_poses = []
    for i in range(50):
        px = np.random.uniform(range_px[0], range_px[1])
        py = np.random.uniform(range_py[0], range_py[1])
        pz = np.random.uniform(range_pz[0], range_pz[1])
        pose = np.array([px, py, pz])
        
        result = predictor.predict(pose, return_metrics=True)
        error_m = result['error_final_mm'] / 1000.0
        errores_y_poses.append((error_m, pose))
    
    errores_y_poses.sort()
    
    print('Las 5 mejores poses encontradas:\n')
    for i, (error, pose) in enumerate(errores_y_poses[:5], 1):
        print(f'{i}. x={pose[0]:.4f}, y={pose[1]:.4f}, z={pose[2]:.4f}')
        print(f'   Error: {error:.3e} m')
        print()

print('='*80)
print('NOTA IMPORTANTE')
print('='*80)
print('\nLa precision alcanzada depende de:')
print('  1. El guess inicial del MDN (calidad de la prediccion)')
print('  2. La geometria de la pose (algunas convergen mejor)')
print('  3. La convergencia del optimizador (landscape local)')
print('\nUna precision de 10^-8 m (77 nm) como obtuviste es EXCELENTE')
print('para cualquier aplicacion de robotica practica.')
print('='*80)
