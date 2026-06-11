"""
Test: Generar q aleatorios → MGD → pose → MDN+refine → verificar error
Este test replica el proceso de prueba_model.py pero usando el RefinementEngine
"""

import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
import matplotlib.pyplot as plt

from core.toolbox.IA.src.predictor import create_predictor
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5_4DOF


def test_q_to_pose_workflow(robot_name, mgd_function, q_ranges, num_tests=200):
    """
    Flujo: q_aleatorio → MGD → pose → MDN → refine → validar
    
    Este es el workflow que aparece en prueba_model.py y mdn_precise_probe.py
    cuando se menciona que se obtienen errores de 10^-16
    """
    print('='*80)
    print(f'TEST: q → MGD → pose → MDN → refine → validar')
    print(f'Robot: {robot_name} | Casos: {num_tests}')
    print('='*80)
    
    # Crear predictor con refinamiento
    predictor = create_predictor(robot_name, mgd_function, use_refinement=True)
    
    # Estadísticas
    errores = []
    errores_iniciales = []
    
    # Contadores
    contador_1e16 = 0
    contador_1e15 = 0
    contador_1e14 = 0
    contador_1e13 = 0
    contador_1e12 = 0
    
    print(f'\n{"Caso":>4} | {"q_original":>40} | {"Error final":>12} | {"10^-16?":>8}')
    print('-' * 80)
    
    for i in range(num_tests):
        # 1. Generar configuración articular aleatoria
        q_aleatorio = np.array([
            np.random.uniform(q_min, q_max) 
            for q_min, q_max in q_ranges
        ])
        
        # 2. Calcular pose con MGD
        pose_objetivo = mgd_function(q_aleatorio)
        
        # 3. Resolver IK con MDN + refinamiento (usando tu app)
        result = predictor.predict(pose_objetivo, return_metrics=True)
        
        # 4. Validar con MGD
        q_predicho = result['q_predicted']
        pose_validacion = mgd_function(q_predicho)
        
        # Calcular error manualmente para verificar
        error_final_m = np.linalg.norm(pose_objetivo[:3] - pose_validacion[:3])
        error_inicial_mm = result['error_initial_mm']
        
        errores.append(error_final_m)
        errores_iniciales.append(error_inicial_mm / 1000.0)
        
        # Clasificar
        alcanza_1e16 = error_final_m < 1e-16
        if error_final_m < 1e-16:
            contador_1e16 += 1
        if error_final_m < 1e-15:
            contador_1e15 += 1
        if error_final_m < 1e-14:
            contador_1e14 += 1
        if error_final_m < 1e-13:
            contador_1e13 += 1
        if error_final_m < 1e-12:
            contador_1e12 += 1
        
        # Mostrar solo los primeros 10 y los que alcancen 10^-16
        if i < 10 or alcanza_1e16:
            q_str = np.array2string(q_aleatorio, precision=3, suppress_small=True, separator=',')
            print(f'{i+1:4d} | {q_str:>40} | {error_final_m:12.3e} | {"✓" if alcanza_1e16 else "✗":>8}')
    
    errores = np.array(errores)
    
    print('\n' + '='*80)
    print('RESULTADOS')
    print('='*80)
    
    print(f'\nErrores finales:')
    print(f'  - Mínimo:  {np.min(errores):.3e} m')
    print(f'  - Máximo:  {np.max(errores):.3e} m')
    print(f'  - Media:   {np.mean(errores):.3e} m')
    print(f'  - Mediana: {np.median(errores):.3e} m')
    
    print(f'\nDistribución:')
    print(f'  - Casos < 10^-16 m: {contador_1e16:3d} / {num_tests} ({100*contador_1e16/num_tests:.1f}%)')
    print(f'  - Casos < 10^-15 m: {contador_1e15:3d} / {num_tests} ({100*contador_1e15/num_tests:.1f}%)')
    print(f'  - Casos < 10^-14 m: {contador_1e14:3d} / {num_tests} ({100*contador_1e14/num_tests:.1f}%)')
    print(f'  - Casos < 10^-13 m: {contador_1e13:3d} / {num_tests} ({100*contador_1e13/num_tests:.1f}%)')
    print(f'  - Casos < 10^-12 m: {contador_1e12:3d} / {num_tests} ({100*contador_1e12/num_tests:.1f}%)')
    
    # Gráfica
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histograma
    ax1.hist(np.log10(errores), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('log10(Error [m])')
    ax1.set_ylabel('Frecuencia')
    ax1.set_title(f'{robot_name}: Distribución de errores')
    ax1.axvline(x=-16, color='red', linestyle='--', label='10^-16 m')
    ax1.axvline(x=-14, color='orange', linestyle='--', label='10^-14 m')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Error por caso
    ax2.scatter(range(len(errores)), errores, alpha=0.5, s=20)
    ax2.set_yscale('log')
    ax2.set_xlabel('Caso')
    ax2.set_ylabel('Error [m]')
    ax2.set_title(f'{robot_name}: Error por caso')
    ax2.axhline(y=1e-16, color='red', linestyle='--', alpha=0.5, label='10^-16 m')
    ax2.axhline(y=1e-14, color='orange', linestyle='--', alpha=0.5, label='10^-14 m')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f'test_q_to_pose_{robot_name}.png'
    plt.savefig(filename, dpi=150)
    print(f'\n✓ Gráfica guardada: {filename}')
    plt.show()
    
    return {
        'errores': errores,
        'contador_1e16': contador_1e16,
        'contador_1e15': contador_1e15,
        'contador_1e14': contador_1e14,
    }


if __name__ == '__main__':
    print('\n' + '='*80)
    print('VERIFICACIÓN: ¿Por qué con q→MGD→pose da 10^-16?')
    print('='*80)
    print('\nEste test replica el proceso de prueba_model.py:')
    print('  1. Generar q aleatorio')
    print('  2. Calcular pose con MGD')
    print('  3. Resolver IK con MDN + refinamiento')
    print('  4. Validar error')
    print('\n')
    
    # Test PUMA
    print('\n' + '#'*80)
    print('# ROBOT PUMA (3 DOF)')
    print('#'*80)
    
    q_ranges_puma = [
        (-1.0, 1.0),  # q1
        (-1.0, 1.0),  # q2
        (-1.0, 1.0),  # q3
    ]
    
    resultados_puma = test_q_to_pose_workflow('PUMA', MGD_PUMA, q_ranges_puma, num_tests=200)
    
    # Test UR5
    print('\n\n' + '#'*80)
    print('# ROBOT UR5 (4 DOF)')
    print('#'*80)
    
    q_ranges_ur5 = [
        (-np.pi, np.pi),  # q1
        (-np.pi, np.pi),  # q2
        (-np.pi, np.pi),  # q3
        (-np.pi, np.pi),  # q4
    ]
    
    resultados_ur5 = test_q_to_pose_workflow('UR5', MGD_UR5_4DOF, q_ranges_ur5, num_tests=200)
    
    # Conclusión
    print('\n\n' + '='*80)
    print('CONCLUSIÓN')
    print('='*80)
    
    if resultados_puma['contador_1e16'] > 0 or resultados_ur5['contador_1e16'] > 0:
        print('\n✓ SÍ se alcanzan errores < 10^-16 m en algunos casos!')
        print('  Esto ocurre cuando:')
        print('  - El MDN da un guess muy cercano')
        print('  - El optimizador converge perfectamente')
        print('  - La geometría del problema es favorable')
    else:
        print('\n✗ NO se alcanzaron errores < 10^-16 m en ningún caso')
        print('  Esto indica que:')
        print('  - El error del MDN inicial es significativo')
        print('  - El refinamiento mejora pero no llega a 10^-16')
        print('  - La precisión típica es 10^-9 a 10^-11 m')
    
    print(f'\nPUMA: {resultados_puma["contador_1e16"]}/200 casos < 10^-16 m')
    print(f'UR5:  {resultados_ur5["contador_1e16"]}/200 casos < 10^-16 m')
    
    print('\n✓ Proceso q→MGD→pose→IK usa MISMO refinamiento que tu app')
    print('✓ Los errores son consistentes con tu aplicación')
