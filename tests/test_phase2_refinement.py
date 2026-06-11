"""
Script de prueba para validar el sistema de refinamiento (Fase 2).
Tests de funciones MGD y motor de refinamiento.
"""
import sys
from pathlib import Path

# Agregar path del proyecto
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from data.entrenamientos.R700.mgd_r700 import MGD_R700, MGD_R700_full
from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5, MGD_UR5_full
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA, MGD_PUMA_full
from data.entrenamientos.ENDO.mgd_endo import MGD_ENDO, MGD_ENDO_full
from controller.controller_ia_refiner import RefinementEngine, create_refiner_from_config
from controller.controller_ia_models import get_config


def test_mgd_functions():
    """Test funciones MGD de cada robot"""
    print("\n" + "="*60)
    print("TEST 1: Funciones MGD")
    print("="*60)
    
    # Test R700
    print("\n1.1. MGD_R700")
    q_r700 = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
    pose_r700 = MGD_R700(q_r700)
    assert len(pose_r700) == 3, f"Error: pose debe ser [x,y,z], got {pose_r700.shape}"
    print(f"   q = {q_r700[:3]}")
    print(f"   → pose = [{pose_r700[0]:.4f}, {pose_r700[1]:.4f}, {pose_r700[2]:.4f}]")
    print(f"   ✅ OK")
    
    # Test UR5
    print("\n1.2. MGD_UR5")
    q_ur5 = np.array([0.0, -np.pi/4, 0.0, -np.pi/4, 0.0, 0.0])
    pose_ur5 = MGD_UR5(q_ur5)
    assert len(pose_ur5) == 3
    print(f"   q = {q_ur5}")
    print(f"   → pose = [{pose_ur5[0]:.4f}, {pose_ur5[1]:.4f}, {pose_ur5[2]:.4f}]")
    print(f"   ✅ OK")
    
    # Test PUMA
    print("\n1.3. MGD_PUMA")
    q_puma = np.array([0.0, np.pi/6, -np.pi/6])
    pose_puma = MGD_PUMA(q_puma)
    assert len(pose_puma) == 3
    print(f"   q = {q_puma}")
    print(f"   → pose = [{pose_puma[0]:.4f}, {pose_puma[1]:.4f}, {pose_puma[2]:.4f}]")
    print(f"   ✅ OK")
    
    # Test ENDO
    print("\n1.4. MGD_ENDO")
    q_endo = np.array([0.2, 0.3, 0.1, 0.05, 0.05])
    pose_endo = MGD_ENDO(q_endo)
    assert len(pose_endo) == 3
    print(f"   q = {q_endo}")
    print(f"   → pose = [{pose_endo[0]:.4f}, {pose_endo[1]:.4f}, {pose_endo[2]:.4f}]")
    print(f"   ✅ OK")
    
    print("\n✅ Todas las funciones MGD funcionan correctamente")


def test_refinement_engine_basic():
    """Test básico del motor de refinamiento"""
    print("\n" + "="*60)
    print("TEST 2: Motor de Refinamiento Básico")
    print("="*60)
    
    # Crear motor con MGD de PUMA
    print("\n2.1. Crear motor de refinamiento")
    refiner = RefinementEngine(
        mgd_function=MGD_PUMA,
        method='Nelder-Mead',
        tolerance=1e-15,
        max_iterations=400
    )
    print(f"   ✅ Motor creado")
    print(f"      Método: {refiner.method}")
    print(f"      Tolerancia: {refiner.tolerance}")
    print(f"      Max iteraciones: {refiner.max_iterations}")
    
    # Test de refinamiento simple
    print("\n2.2. Test de refinamiento simple")
    q_target = np.array([0.5, 0.3, -0.2])  # Configuración real
    pose_target = MGD_PUMA(q_target)
    
    # Predicción con error
    q_predicted = q_target + np.random.randn(3) * 0.1
    
    print(f"   q_target = {q_target}")
    print(f"   q_predicted (con error) = {q_predicted}")
    print(f"   pose_target = {pose_target}")
    
    # Refinar
    result = refiner.refine(q_predicted, pose_target)
    
    print(f"\n   Resultado:")
    print(f"      Error inicial: {result['error_initial_mm']:.4f} mm")
    print(f"      Error final: {result['error_final_mm']:.6f} mm")
    print(f"      Tiempo: {result['time_ms']:.2f} ms")
    print(f"      Éxito: {result['success']}")
    print(f"      Iteraciones: {result['iterations']}")
    
    assert result['success'], "Refinamiento debería ser exitoso"
    assert result['error_final_mm'] < result['error_initial_mm'], "Error final debe ser menor"
    assert result['error_final_mm'] < 0.1, "Error final debe ser muy pequeño"
    
    print(f"   ✅ Refinamiento exitoso")


def test_refinement_batch():
    """Test refinamiento por lotes"""
    print("\n" + "="*60)
    print("TEST 3: Refinamiento por Lotes")
    print("="*60)
    
    # Crear motor
    refiner = RefinementEngine(mgd_function=MGD_PUMA, tolerance=1e-15)
    
    # Generar datos de prueba
    print("\n3.1. Generar 20 configuraciones de prueba")
    n_samples = 20
    q_targets = []
    poses_target = []
    
    for i in range(n_samples):
        q = np.random.uniform([-np.pi, -np.pi/2, -np.pi/2], 
                              [np.pi, np.pi/2, np.pi/2])
        pose = MGD_PUMA(q)
        q_targets.append(q)
        poses_target.append(pose)
    
    q_targets = np.array(q_targets)
    poses_target = np.array(poses_target)
    
    # Agregar ruido a las predicciones
    q_predicted = q_targets + np.random.randn(n_samples, 3) * 0.05
    
    print(f"   ✅ {n_samples} configuraciones generadas")
    
    # Refinar batch
    print("\n3.2. Refinar lote")
    batch_result = refiner.refine_batch(q_predicted, poses_target, verbose=False)
    
    print(f"\n   Resultados:")
    print(f"      Tasa de éxito: {batch_result['success_rate']:.2%}")
    print(f"      Error inicial promedio: {np.mean(batch_result['errors_initial_mm']):.4f} mm")
    print(f"      Error final promedio: {np.mean(batch_result['errors_final_mm']):.6f} mm")
    print(f"      Tiempo promedio: {np.mean(batch_result['times_ms']):.2f} ms")
    
    # Estadísticas
    errors_final = batch_result['errors_final_mm']
    print(f"\n   Distribución de errores finales:")
    print(f"      Min: {np.min(errors_final):.6f} mm")
    print(f"      Max: {np.max(errors_final):.6f} mm")
    print(f"      Mediana: {np.median(errors_final):.6f} mm")
    print(f"      Percentil 95: {np.percentile(errors_final, 95):.6f} mm")
    
    assert batch_result['success_rate'] > 0.9, "Más del 90% deben ser exitosos"
    assert np.mean(errors_final) < 0.01, "Error promedio debe ser menor a 0.01 mm"
    
    print(f"   ✅ Refinamiento por lotes exitoso")


def test_refinement_from_config():
    """Test creación de refiner desde configuración"""
    print("\n" + "="*60)
    print("TEST 4: Refinamiento desde Configuración")
    print("="*60)
    
    robots = {
        'R700': MGD_R700,
        'UR5': MGD_UR5,
        'PUMA': MGD_PUMA,
        'ENDO': MGD_ENDO
    }
    
    for robot_name, mgd_function in robots.items():
        print(f"\n4.{list(robots.keys()).index(robot_name)+1}. {robot_name}")
        
        # Cargar config
        config = get_config(robot_name)
        
        # Crear refiner
        refiner = create_refiner_from_config(config, mgd_function)
        
        print(f"   ✅ Refiner creado desde config")
        print(f"      Método: {refiner.method}")
        print(f"      Tolerancia: {refiner.tolerance}")
        print(f"      Max iter: {refiner.max_iterations}")
        
        # Verificar parámetros del config
        ref_config = config['refinement']
        assert refiner.method == ref_config['method']
        assert refiner.tolerance == ref_config['tolerance']
        assert refiner.max_iterations == ref_config['max_iterations']
    
    print("\n✅ Todos los refiners creados correctamente desde config")


def test_statistics():
    """Test sistema de estadísticas"""
    print("\n" + "="*60)
    print("TEST 5: Sistema de Estadísticas")
    print("="*60)
    
    refiner = RefinementEngine(mgd_function=MGD_PUMA)
    
    print("\n5.1. Estadísticas iniciales")
    stats = refiner.get_statistics()
    assert stats['total_refinements'] == 0
    print(f"   ✅ Estadísticas en cero")
    
    print("\n5.2. Realizar refinamientos")
    for i in range(10):
        q = np.random.uniform([-1, -1, -1], [1, 1, 1])
        pose = MGD_PUMA(q)
        q_pred = q + np.random.randn(3) * 0.02
        refiner.refine(q_pred, pose)
    
    print(f"   ✅ 10 refinamientos realizados")
    
    print("\n5.3. Estadísticas actualizadas")
    refiner.print_statistics()
    
    stats = refiner.get_statistics()
    assert stats['total_refinements'] == 10
    assert stats['success_rate'] > 0
    
    print(f"   ✅ Estadísticas actualizadas correctamente")
    
    print("\n5.4. Resetear estadísticas")
    refiner.reset_statistics()
    stats = refiner.get_statistics()
    assert stats['total_refinements'] == 0
    print(f"   ✅ Estadísticas reseteadas")


def test_error_handling():
    """Test manejo de errores"""
    print("\n" + "="*60)
    print("TEST 6: Manejo de Errores")
    print("="*60)
    
    refiner = RefinementEngine(mgd_function=MGD_PUMA)
    
    print("\n6.1. Configuración con valores extremos")
    q_extreme = np.array([100, 100, 100])  # Valores muy grandes
    pose_target = np.array([0.3, 0.3, 0.4])
    
    result = refiner.refine(q_extreme, pose_target)
    
    print(f"   Error final: {result['error_final_mm']:.4f} mm")
    print(f"   Éxito: {result['success']}")
    print(f"   ✅ No genera excepciones")


def main():
    """Ejecutar todos los tests"""
    print("\n" + "="*60)
    print("VALIDACIÓN DE SISTEMA DE REFINAMIENTO - FASE 2")
    print("="*60)
    
    try:
        test_mgd_functions()
        test_refinement_engine_basic()
        test_refinement_batch()
        test_refinement_from_config()
        test_statistics()
        test_error_handling()
        
        print("\n" + "="*60)
        print("✅ TODOS LOS TESTS DE FASE 2 PASARON")
        print("="*60)
        print("\nSistema de refinamiento (Fase 2) completado exitosamente:")
        print("  ✅ Funciones MGD para 4 robots (R700, UR5, PUMA, ENDO)")
        print("  ✅ Motor de refinamiento con scipy.optimize")
        print("  ✅ Refinamiento individual y por lotes")
        print("  ✅ Creación desde configuración del registry")
        print("  ✅ Sistema de estadísticas")
        print("  ✅ Manejo de errores")
        print("\nPróximo paso: Fase 3 - Predictor Unificado")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
