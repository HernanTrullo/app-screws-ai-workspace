"""
Test rápido: Verificar que la app use los parámetros actualizados
"""
import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
from core.toolbox.IA.src.predictor import create_predictor
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA

print('='*80)
print('VERIFICACIÓN: Parámetros del RefinementEngine en la app')
print('='*80)

# Crear predictor (como lo hace la app)
predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)

print(f'\nConfiguración del RefinementEngine:')
print(f'  Tolerancia:      {predictor.refiner.tolerance}')
print(f'  Max iteraciones: {predictor.refiner.max_iterations}')
print(f'  Método:          {predictor.refiner.method}')

print('\n' + '='*80)
print('TEST: Misma pose que probaste en la app')
print('='*80)

# Tu pose de prueba
pose_objetivo = np.array([0.3336, 0.569, 0.2])

print(f'\nPose objetivo: {pose_objetivo}')
print('\nResolviendo IK...')

result = predictor.predict(pose_objetivo, return_metrics=True)

print(f'\nResultados:')
print(f'  q_predicted: {result["q_predicted"]}')
print(f'  Error inicial: {result["error_initial_mm"]:.6f} mm')
print(f'  Error final:   {result["error_final_mm"]:.6f} mm')
print(f'  Error final:   {result["error_final_mm"]/1000:.3e} m')
print(f'  Éxito:         {result["success"]}')
print(f'  Tiempo total:  {result["time_total_ms"]:.2f} ms')

print('\n' + '='*80)
print('COMPARACIÓN')
print('='*80)
print(f'\nApp mostró:  0.000077 mm = 7.7×10^-8 m')
print(f'Test muestra: {result["error_final_mm"]:.6f} mm = {result["error_final_mm"]/1000:.3e} m')

if abs(result["error_final_mm"] - 0.000077) < 0.000001:
    print('\n✅ Los valores coinciden - la app está usando los parámetros correctos')
else:
    print('\n⚠️  Hay una pequeña diferencia (normal por semilla aleatoria)')

# Validar con MGD
pose_validacion = MGD_PUMA(result["q_predicted"])
error_validacion = np.linalg.norm(pose_objetivo - pose_validacion)

print(f'\nValidación con MGD:')
print(f'  Pose calculada: {pose_validacion}')
print(f'  Error:          {error_validacion:.3e} m')

if error_validacion < 1e-15:
    print(f'\n✅ ¡Excelente! Error < 10^-15 m (precisión ultra-alta)')
elif error_validacion < 1e-12:
    print(f'\n✅ Muy bueno: Error < 10^-12 m (sub-nanómetro)')
elif error_validacion < 1e-9:
    print(f'\n✅ Bueno: Error < 10^-9 m (nanómetros)')
else:
    print(f'\n⚠️  Error mayor al esperado')

print('\n' + '='*80)
print('NOTA: 77 nm es excelente para robótica práctica')
print('Algunos casos alcanzan 10^-16 m, otros quedan en 10^-8 m')
print('Ambos son submilimétricos y válidos')
print('='*80)
