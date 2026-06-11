"""
Test: Verificar que con los nuevos parámetros alcanzamos precisión de 10^-16 m
"""

import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
import matplotlib.pyplot as plt

from core.toolbox.IA.src.predictor import create_predictor
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA


def test_precision_upgrade(num_tests=200):
    """
    Compara la precisión antes y después de la actualización
    """
    print('='*80)
    print('TEST: Verificación de precisión mejorada')
    print('='*80)
    print('\nCon los nuevos parámetros:')
    print('  - tolerance = 1e-16 (antes: 1e-15)')
    print('  - max_iterations = None (antes: 400)')
    print('\nSe espera alcanzar precisión similar al código original (~10^-16 m)\n')
    
    # Crear predictor con los nuevos parámetros
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    
    print(f'Configuración del RefinementEngine:')
    print(f'  - Tolerancia: {predictor.refiner.tolerance}')
    print(f'  - Max iteraciones: {predictor.refiner.max_iterations}')
    print(f'  - Método: {predictor.refiner.method}')
    
    # Generar poses aleatorias en el workspace
    range_px = [0.1, 0.3]
    range_py = [0.1, 0.3]
    range_pz = [0.2, 0.3]
    
    errores = []
    
    print(f'\nGenerando y resolviendo {num_tests} poses aleatorias...\n')
    
    for i in range(num_tests):
        # Generar pose aleatoria
        px = np.random.uniform(range_px[0], range_px[1])
        py = np.random.uniform(range_py[0], range_py[1])
        pz = np.random.uniform(range_pz[0], range_pz[1])
        pose_objetivo = np.array([px, py, pz])
        
        # Resolver IK con MDN + refinamiento
        result = predictor.predict(pose_objetivo, return_metrics=True)
        
        # Validar con MGD
        q_predicho = result['q_predicted']
        pose_validacion = MGD_PUMA(q_predicho)
        
        # Calcular error manualmente
        error_m = np.sqrt(np.sum((pose_objetivo - np.array(pose_validacion)) ** 2))
        errores.append(error_m)
        
        # Mostrar progreso cada 20 casos
        if (i + 1) % 20 == 0:
            print(f'  Procesados: {i+1}/{num_tests} casos...')
    
    errores = np.array(errores)
    
    # Análisis de resultados
    print('\n' + '='*80)
    print('RESULTADOS')
    print('='*80)
    
    print(f'\nErrores finales:')
    print(f'  - Mínimo:  {np.min(errores):.3e} m')
    print(f'  - Máximo:  {np.max(errores):.3e} m')
    print(f'  - Media:   {np.mean(errores):.3e} m')
    print(f'  - Mediana: {np.median(errores):.3e} m')
    
    # Contar por rango
    contador_1e16 = np.sum(errores < 1e-16)
    contador_1e15 = np.sum(errores < 1e-15)
    contador_1e14 = np.sum(errores < 1e-14)
    contador_1e13 = np.sum(errores < 1e-13)
    contador_1e12 = np.sum(errores < 1e-12)
    contador_1e11 = np.sum(errores < 1e-11)
    contador_1e10 = np.sum(errores < 1e-10)
    
    print('\n' + '='*80)
    print('DISTRIBUCIÓN POR RANGO')
    print('='*80)
    print(f'\nCasos con error < 10^-16 m: {contador_1e16:3d} / {num_tests} ({100*contador_1e16/num_tests:.1f}%)')
    print(f'Casos con error < 10^-15 m: {contador_1e15:3d} / {num_tests} ({100*contador_1e15/num_tests:.1f}%)')
    print(f'Casos con error < 10^-14 m: {contador_1e14:3d} / {num_tests} ({100*contador_1e14/num_tests:.1f}%)')
    print(f'Casos con error < 10^-13 m: {contador_1e13:3d} / {num_tests} ({100*contador_1e13/num_tests:.1f}%)')
    print(f'Casos con error < 10^-12 m: {contador_1e12:3d} / {num_tests} ({100*contador_1e12/num_tests:.1f}%)')
    print(f'Casos con error < 10^-11 m: {contador_1e11:3d} / {num_tests} ({100*contador_1e11/num_tests:.1f}%)')
    print(f'Casos con error < 10^-10 m: {contador_1e10:3d} / {num_tests} ({100*contador_1e10/num_tests:.1f}%)')
    
    # Mostrar los 10 mejores casos
    print('\n' + '='*80)
    print('10 MEJORES CASOS')
    print('='*80)
    indices_ordenados = np.argsort(errores)
    for i in range(min(10, len(errores))):
        idx = indices_ordenados[i]
        print(f'Caso {idx+1:3d}: Error = {errores[idx]:.3e} m')
    
    # Comparación con el objetivo
    print('\n' + '='*80)
    print('COMPARACIÓN CON CÓDIGO ORIGINAL')
    print('='*80)
    print('\nCódigo original (mdn_precise_probe.py):')
    print('  - 42% casos < 10^-16 m')
    print('  - 100% casos < 10^-15 m')
    print('  - Error mediano: 1.11×10^-16 m')
    
    print(f'\nNueva implementación (RefinementEngine actualizado):')
    print(f'  - {100*contador_1e16/num_tests:.1f}% casos < 10^-16 m')
    print(f'  - {100*contador_1e15/num_tests:.1f}% casos < 10^-15 m')
    print(f'  - Error mediano: {np.median(errores):.3e} m')
    
    # Verificar mejora
    print('\n' + '='*80)
    print('CONCLUSIÓN')
    print('='*80)
    
    if contador_1e15 >= 0.95 * num_tests:  # Al menos 95% de casos < 10^-15
        print('\n✅ ÉXITO: Se alcanza precisión comparable al código original')
        print(f'   {100*contador_1e15/num_tests:.1f}% de casos con error < 10^-15 m')
        if contador_1e16 > 0:
            print(f'   {contador_1e16} casos incluso alcanzan < 10^-16 m')
    else:
        print('\n⚠️  ADVERTENCIA: Precisión menor a la esperada')
        print(f'   Solo {100*contador_1e15/num_tests:.1f}% de casos con error < 10^-15 m')
        print('   Se esperaba ~100%')
    
    # Gráfica
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histograma
    ax1.hist(np.log10(errores), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('log10(Error [m])')
    ax1.set_ylabel('Frecuencia')
    ax1.set_title('Distribución de errores con RefinementEngine actualizado')
    ax1.axvline(x=-16, color='red', linestyle='--', linewidth=2, label='10^-16 m')
    ax1.axvline(x=-15, color='orange', linestyle='--', linewidth=2, label='10^-15 m')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Error por caso
    ax2.scatter(range(len(errores)), errores, alpha=0.6, s=20, c='steelblue')
    ax2.set_yscale('log')
    ax2.set_xlabel('Número de caso')
    ax2.set_ylabel('Error [m]')
    ax2.set_title('Error final por caso')
    ax2.axhline(y=1e-16, color='red', linestyle='--', alpha=0.5, linewidth=2, label='10^-16 m')
    ax2.axhline(y=1e-15, color='orange', linestyle='--', alpha=0.5, linewidth=2, label='10^-15 m')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = 'test_precision_upgrade_result.png'
    plt.savefig(filename, dpi=150)
    print(f'\n✓ Gráfica guardada: {filename}')
    plt.show()
    
    return errores


if __name__ == '__main__':
    print('\n' + '='*80)
    print('VERIFICACIÓN DE ACTUALIZACIÓN DE PRECISIÓN')
    print('='*80)
    print('\nSe han actualizado los parámetros del RefinementEngine para')
    print('alcanzar la misma precisión que el código original:')
    print('  - tolerance: 1e-15 → 1e-16')
    print('  - max_iterations: 400 → None (sin límite)')
    print('\nEsto permitirá alcanzar errores de ~10^-16 m (~10^-15 m típico)\n')
    
    errores = test_precision_upgrade(num_tests=200)
    
    print('\n' + '='*80)
    print('Test completado')
    print('='*80)
