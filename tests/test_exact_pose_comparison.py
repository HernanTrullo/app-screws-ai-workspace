"""
Test: Comparación EXACTA con la misma pose [0.2, 0.25, 0.25]
Para encontrar la diferencia real entre affine() original y RefinementEngine.
"""
import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import torch
import numpy as np
from scipy.optimize import minimize

# Imports necesarios
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from core.toolbox.IA.src.predictor import create_predictor

# ============================================================================
# METODO 1: AFFINE() ORIGINAL (como mdn_precise_probe.py)
# ============================================================================
def method_affine_original():
    """Método original con affine() exactamente como en mdn_precise_probe.py"""
    
    # Cargar modelo como lo hace el predictor internamente
    from controller.controller_ia_models import get_registry
    registry = get_registry()
    model = registry.load_model('PUMA', device='cpu')
    model.eval()
    
    # Pose objetivo
    pose = np.array([0.2, 0.25, 0.25])
    posicion_objetivo = torch.tensor(pose, dtype=torch.float32)
    
    # Función de optimización
    def optimization_function(q, pose_target):
        predicted_pose = MGD_PUMA(q)
        return np.linalg.norm(predicted_pose - pose_target)
    
    # Obtener predicción del MDN
    with torch.no_grad():
        pred = model(posicion_objetivo.unsqueeze(0))
    
    # Extraer componentes
    mix_logits = pred['mix_logits'][0]
    mu = pred['means'][0]
    sigma = pred['scales'][0]
    
    # Seleccionar la componente con mayor probabilidad
    probs = torch.softmax(mix_logits, dim=-1)
    idx = torch.argmax(probs).item()
    mean = mu[idx].numpy()
    
    print(f"MDN mean inicial: {mean}")
    
    # Optimizar con minimize (affine)
    result = minimize(
        optimization_function,
        mean,
        args=(posicion_objetivo.numpy(),),
        tol=1e-16,
        method='Nelder-Mead'
    )
    
    error_m = result.fun
    q_optimized = result.x
    
    return {
        'error_m': error_m,
        'q': q_optimized,
        'q_initial': mean
    }

# ============================================================================
# METODO 2: REFINEMENTENGINE (como usa la app)
# ============================================================================
def method_refinement_engine():
    """Método con RefinementEngine como lo usa la app"""
    
    pose = np.array([0.2, 0.25, 0.25])
    
    # Crear predictor exactamente como lo usa la app
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    
    # Predecir
    result = predictor.predict(pose, return_metrics=True)
    
    error_m = result['error_final_mm'] / 1000.0
    q_optimized = result['q_predicted']
    q_initial = result['q_mdn']
    
    return {
        'error_m': error_m,
        'q': q_optimized,
        'q_initial': q_initial
    }

# ============================================================================
# EJECUTAR COMPARACION
# ============================================================================
if __name__ == '__main__':
    print('='*80)
    print('COMPARACION EXACTA: Misma pose [0.2, 0.25, 0.25]')
    print('='*80)
    
    print('\n' + '='*80)
    print('METODO 1: AFFINE() ORIGINAL')
    print('='*80)
    r1 = method_affine_original()
    print(f"\nError final: {r1['error_m']:.6e} m")
    print(f"q_optimized: {r1['q']}")
    print(f"q_initial (MDN): {r1['q_initial']}")
    
    print('\n' + '='*80)
    print('METODO 2: REFINEMENTENGINE')
    print('='*80)
    r2 = method_refinement_engine()
    print(f"\nError final: {r2['error_m']:.6e} m")
    print(f"q_optimized: {r2['q']}")
    print(f"q_initial (MDN): {r2['q_initial']}")
    
    print('\n' + '='*80)
    print('COMPARACION')
    print('='*80)
    print(f"\nError affine():         {r1['error_m']:.6e} m")
    print(f"Error RefinementEngine: {r2['error_m']:.6e} m")
    print(f"Diferencia:             {abs(r1['error_m'] - r2['error_m']):.6e} m")
    print(f"\nq affine():             {r1['q']}")
    print(f"q RefinementEngine:     {r2['q']}")
    print(f"\nq_inicial affine():     {r1['q_initial']}")
    print(f"q_inicial RefinementEngine: {r2['q_initial']}")
    
    # Verificar si los q_inicial son iguales
    if np.allclose(r1['q_initial'], r2['q_initial'], atol=1e-10):
        print("\n✓ Los q_inicial (MDN) SON IGUALES")
    else:
        print("\n✗ Los q_inicial (MDN) SON DIFERENTES")
        print(f"  Diferencia max: {np.max(np.abs(r1['q_initial'] - r2['q_initial'])):.6e}")
    
    # Verificar si los q finales son iguales
    if np.allclose(r1['q'], r2['q'], atol=1e-10):
        print("✓ Los q_optimizados SON IGUALES")
    else:
        print("✗ Los q_optimizados SON DIFERENTES")
        print(f"  Diferencia max: {np.max(np.abs(r1['q'] - r2['q'])):.6e}")
