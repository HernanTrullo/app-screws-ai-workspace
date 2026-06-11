"""
Script de prueba para validar el predictor unificado (Fase 3).
Tests del pipeline completo MDN + Refinamiento.
"""
import sys
from pathlib import Path

# Agregar path del proyecto
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
from core.toolbox.IA.src.predictor import IKPredictor, create_predictor
from data.entrenamientos.R700.mgd_r700 import MGD_R700
from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from data.entrenamientos.ENDO.mgd_endo import MGD_ENDO


def test_predictor_creation():
    """Test creación de predictores"""
    print("\n" + "="*60)
    print("TEST 1: Creación de Predictores")
    print("="*60)
    
    robots = {
        'R700': MGD_R700,
        'UR5': MGD_UR5,
        'PUMA': MGD_PUMA,
        'ENDO': MGD_ENDO
    }
    
    for robot_name, mgd_func in robots.items():
        print(f"\n1.{list(robots.keys()).index(robot_name)+1}. {robot_name}")
        
        predictor = create_predictor(robot_name, mgd_func, use_refinement=True)
        
        print(f"   ✅ Predictor creado: {predictor}")
        print(f"      Input dim: {predictor.input_dim}")
        print(f"      Output dim: {predictor.output_dim}")
        print(f"      Mixtures: {predictor.num_mixtures}")
        print(f"      Refinamiento: {'ON' if predictor.use_refinement else 'OFF'}")
        
        assert predictor.model is not None
        assert predictor.refiner is not None
    
    print("\n✅ Todos los predictores creados correctamente")


def test_single_prediction_with_refinement():
    """Test predicción individual con refinamiento"""
    print("\n" + "="*60)
    print("TEST 2: Predicción Individual con Refinamiento")
    print("="*60)
    
    print("\n2.1. Crear predictor PUMA")
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    print(f"   ✅ {predictor}")
    
    print("\n2.2. Generar pose objetivo")
    q_real = np.array([0.5, 0.3, -0.2])
    pose_target = MGD_PUMA(q_real)
    print(f"   q_real = {q_real}")
    print(f"   pose_target = {pose_target}")
    
    print("\n2.3. Predicción con refinamiento")
    result = predictor.predict(pose_target, return_metrics=True)
    
    print(f"\n   Resultados:")
    print(f"      q_predicted = {result['q_predicted']}")
    print(f"      Error inicial: {result['error_initial_mm']:.4f} mm")
    print(f"      Error final: {result['error_final_mm']:.6f} mm")
    print(f"      Tiempo MDN: {result['time_mdn_ms']:.2f} ms")
    print(f"      Tiempo refinamiento: {result['time_refine_ms']:.2f} ms")
    print(f"      Tiempo total: {result['time_total_ms']:.2f} ms")
    print(f"      Éxito: {result['success']}")
    
    assert result['success']
    assert result['error_final_mm'] < 1.0, "Error final debe ser < 1 mm"
    assert result['refinement_used']
    
    print(f"   ✅ Predicción exitosa")


def test_single_prediction_without_refinement():
    """Test predicción sin refinamiento"""
    print("\n" + "="*60)
    print("TEST 3: Predicción sin Refinamiento")
    print("="*60)
    
    print("\n3.1. Crear predictor sin refinamiento")
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=False)
    print(f"   ✅ {predictor}")
    
    print("\n3.2. Predicción")
    q_real = np.array([0.3, 0.4, -0.3])
    pose_target = MGD_PUMA(q_real)
    
    result = predictor.predict(pose_target, return_metrics=True)
    
    print(f"\n   Resultados:")
    print(f"      Error: {result['error_final_mm']:.4f} mm")
    print(f"      Tiempo MDN: {result['time_mdn_ms']:.2f} ms")
    print(f"      Tiempo refinamiento: {result['time_refine_ms']:.2f} ms")
    print(f"      Refinamiento usado: {result['refinement_used']}")
    
    assert result['refinement_used'] == False
    assert result['time_refine_ms'] == 0.0
    
    print(f"   ✅ Predicción sin refinamiento correcta")


def test_batch_prediction():
    """Test predicción por lotes"""
    print("\n" + "="*60)
    print("TEST 4: Predicción por Lotes")
    print("="*60)
    
    print("\n4.1. Crear predictor")
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    
    print("\n4.2. Generar 50 poses de prueba")
    n_samples = 50
    poses = []
    for _ in range(n_samples):
        q = np.random.uniform([-np.pi/2, -np.pi/2, -np.pi/2],
                              [np.pi/2, np.pi/2, np.pi/2])
        pose = MGD_PUMA(q)
        poses.append(pose)
    
    poses = np.array(poses)
    print(f"   ✅ {n_samples} poses generadas")
    
    print("\n4.3. Predicción por lotes")
    batch_result = predictor.predict_batch(poses, return_metrics=True, verbose=False)
    
    print(f"\n   Resultados agregados:")
    print(f"      Tasa de éxito: {batch_result['success_rate']:.2%}")
    print(f"      Error inicial promedio: {batch_result['avg_error_initial_mm']:.4f} mm")
    print(f"      Error final promedio: {batch_result['avg_error_final_mm']:.6f} mm")
    print(f"      Tiempo MDN promedio: {batch_result['avg_time_mdn_ms']:.2f} ms")
    print(f"      Tiempo refinamiento promedio: {batch_result['avg_time_refine_ms']:.2f} ms")
    print(f"      Tiempo total promedio: {batch_result['avg_time_total_ms']:.2f} ms")
    
    print(f"\n   Distribución de errores finales:")
    errors = batch_result['errors_final_mm']
    print(f"      Min: {np.min(errors):.6f} mm")
    print(f"      Max: {np.max(errors):.6f} mm")
    print(f"      Mediana: {np.median(errors):.6f} mm")
    print(f"      Percentil 95: {np.percentile(errors, 95):.6f} mm")
    
    assert batch_result['success_rate'] > 0.9
    assert batch_result['avg_error_final_mm'] < 1.0
    
    print(f"   ✅ Predicción por lotes exitosa")


def test_comparison_with_without_refinement():
    """Test comparación con/sin refinamiento"""
    print("\n" + "="*60)
    print("TEST 5: Comparación Con/Sin Refinamiento")
    print("="*60)
    
    print("\n5.1. Crear dos predictores")
    predictor_with = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    predictor_without = create_predictor('PUMA', MGD_PUMA, use_refinement=False)
    print(f"   ✅ Predictores creados")
    
    print("\n5.2. Generar 30 poses de prueba")
    n_samples = 30
    poses = []
    for _ in range(n_samples):
        q = np.random.uniform([-1, -1, -1], [1, 1, 1])
        pose = MGD_PUMA(q)
        poses.append(pose)
    poses = np.array(poses)
    
    print("\n5.3. Predicción CON refinamiento")
    result_with = predictor_with.predict_batch(poses, return_metrics=True)
    
    print("\n5.4. Predicción SIN refinamiento")
    result_without = predictor_without.predict_batch(poses, return_metrics=True)
    
    print(f"\n   Comparación:")
    print(f"      {'Métrica':<30} {'Con Refine':<15} {'Sin Refine':<15}")
    print(f"      {'-'*60}")
    print(f"      {'Error promedio (mm)':<30} {result_with['avg_error_final_mm']:<15.6f} {result_without['avg_error_final_mm']:<15.4f}")
    print(f"      {'Tiempo promedio (ms)':<30} {result_with['avg_time_total_ms']:<15.2f} {result_without['avg_time_total_ms']:<15.2f}")
    print(f"      {'Tasa de éxito':<30} {result_with['success_rate']:<15.2%} {result_without['success_rate']:<15.2%}")
    
    # Mejora con refinamiento
    if result_without['avg_error_final_mm'] > 0:
        improvement = (1 - result_with['avg_error_final_mm'] / result_without['avg_error_final_mm']) * 100
        print(f"\n   Mejora con refinamiento: {improvement:.2f}%")
    
    assert result_with['avg_error_final_mm'] < result_without['avg_error_final_mm']
    
    print(f"   ✅ Refinamiento mejora significativamente el error")


def test_all_robots():
    """Test con todos los robots"""
    print("\n" + "="*60)
    print("TEST 6: Predicción con Todos los Robots")
    print("="*60)
    
    robots = {
        'R700': (MGD_R700, [0.5, 0.3, 0.2]),
        'UR5': (MGD_UR5, [0.0, -0.5, 0.0, -0.5, 0.0, 0.0]),
        'PUMA': (MGD_PUMA, [0.5, 0.3, -0.2]),
        'ENDO': (MGD_ENDO, [0.2, 0.3, 0.1, 0.05, 0.05])
    }
    
    for robot_name, (mgd_func, q_sample) in robots.items():
        print(f"\n6.{list(robots.keys()).index(robot_name)+1}. {robot_name}")
        
        # Crear predictor
        predictor = create_predictor(robot_name, mgd_func, use_refinement=True)
        
        # Generar pose
        q_real = np.array(q_sample)
        pose_target = mgd_func(q_real)
        
        # Predicción
        result = predictor.predict(pose_target, return_metrics=True)
        
        print(f"   Error final: {result['error_final_mm']:.6f} mm")
        print(f"   Tiempo total: {result['time_total_ms']:.2f} ms")
        print(f"   ✅ OK")
        
        assert result['success']
        assert result['error_final_mm'] < 1.0
    
    print("\n✅ Todos los robots funcionan correctamente")


def test_statistics():
    """Test sistema de estadísticas"""
    print("\n" + "="*60)
    print("TEST 7: Sistema de Estadísticas")
    print("="*60)
    
    print("\n7.1. Crear predictor")
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    
    print("\n7.2. Realizar predicciones")
    for i in range(15):
        q = np.random.uniform([-1, -1, -1], [1, 1, 1])
        pose = MGD_PUMA(q)
        predictor.predict(pose)
    
    print(f"   ✅ 15 predicciones realizadas")
    
    print("\n7.3. Mostrar estadísticas")
    predictor.print_statistics()
    
    stats = predictor.get_statistics()
    assert stats['total_predictions'] == 15
    assert stats['with_refinement'] == 15
    
    print(f"   ✅ Estadísticas correctas")


def test_get_info():
    """Test información del predictor"""
    print("\n" + "="*60)
    print("TEST 8: Información del Predictor")
    print("="*60)
    
    predictor = create_predictor('UR5', MGD_UR5, use_refinement=True)
    
    info = predictor.get_info()
    
    print(f"\n   Robot: {info['robot_name']}")
    print(f"   Device: {info['device']}")
    print(f"   Input dim: {info['input_dim']}")
    print(f"   Output dim: {info['output_dim']}")
    print(f"   Mixtures: {info['num_mixtures']}")
    print(f"   Refinamiento: {info['use_refinement']}")
    print(f"   Modelo cargado: {info['model_loaded']}")
    print(f"   Refiner cargado: {info['refiner_loaded']}")
    
    assert info['robot_name'] == 'UR5'
    assert info['model_loaded']
    assert info['refiner_loaded']
    
    print(f"   ✅ Información completa disponible")


def test_simple_usage():
    """Test uso simple (como lo usaría el usuario)"""
    print("\n" + "="*60)
    print("TEST 9: Caso de Uso Simple")
    print("="*60)
    
    print("\n9.1. Crear predictor")
    predictor = create_predictor('PUMA', MGD_PUMA)
    
    print("\n9.2. Predecir configuración")
    pose_deseada = np.array([0.3, 0.2, 0.5])  # [x, y, z]
    q = predictor.predict(pose_deseada)
    
    print(f"   Pose deseada: {pose_deseada}")
    print(f"   q predicha: {q}")
    
    print("\n9.3. Verificar resultado")
    pose_obtenida = MGD_PUMA(q)
    error = np.linalg.norm(pose_obtenida - pose_deseada) * 1000
    
    print(f"   Pose obtenida: {pose_obtenida}")
    print(f"   Error: {error:.6f} mm")
    
    assert error < 1.0
    
    print(f"   ✅ Uso simple validado")


def main():
    """Ejecutar todos los tests"""
    print("\n" + "="*60)
    print("VALIDACIÓN DE PREDICTOR UNIFICADO - FASE 3")
    print("="*60)
    
    try:
        test_predictor_creation()
        test_single_prediction_with_refinement()
        test_single_prediction_without_refinement()
        test_batch_prediction()
        test_comparison_with_without_refinement()
        test_all_robots()
        test_statistics()
        test_get_info()
        test_simple_usage()
        
        print("\n" + "="*60)
        print("✅ TODOS LOS TESTS DE FASE 3 PASARON")
        print("="*60)
        print("\nPredictor unificado (Fase 3) completado exitosamente:")
        print("  ✅ Pipeline MDN + Refinamiento integrado")
        print("  ✅ Predicción individual y por lotes")
        print("  ✅ Métricas detalladas de rendimiento")
        print("  ✅ Comparación con/sin refinamiento")
        print("  ✅ Soporta los 4 robots (R700, UR5, PUMA, ENDO)")
        print("  ✅ Interfaz simple y clara")
        print("  ✅ Sistema de estadísticas")
        print("\nPróximo paso: Fase 4 - Integración GUI")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
