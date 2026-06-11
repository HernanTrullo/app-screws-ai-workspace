"""
Test: Comparar precisión alcanzada usando la función affine() original
vs el RefinementEngine actualizado
"""

import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from controller.controller_ia_refiner import RefinementEngine


# Definir clase MDN (copiada de mdn_precise_train.py)
class MDN(nn.Module):
    def __init__(self, input_dim=6, output_dim=4, num_mixtures=6):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        self.num_mixtures = num_mixtures
        self.output_dim = output_dim
        self.pi = nn.Linear(256, num_mixtures)
        self.mu = nn.Linear(256, num_mixtures * output_dim)
        self.sigma = nn.Linear(256, num_mixtures * output_dim)

    def forward(self, x):
        h = self.hidden(x)
        pi = F.softmax(self.pi(h), dim=1)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)
        return pi, mu, sigma


def MGD_original(t1, t2, t3, t4, t5, t6):
    """MGD como en el código original"""
    d3 = 0.45
    r4 = 0.4
    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3
    return [px, py, pz]


def optimization_function_original(valores_articulares, posicion_objetivo):
    """Función de optimización del código original"""
    posicion_actual = MGD_original(valores_articulares[0], valores_articulares[1],
                                    valores_articulares[2], 0, 0, 0)
    error = np.sqrt(np.sum((posicion_actual - posicion_objetivo) ** 2))
    return error


def affine_original(predictions, values, cant_puntos, method):
    """Función affine() del código original"""
    predictions_affine = []
    for i in range(cant_puntos):
        posicion_objetivo = values[i, 0:3]
        prediction_affine = minimize(optimization_function_original,
                                      predictions[i],
                                      args=(posicion_objetivo.numpy(),),
                                      tol=1e-16,  # ← Tolerancia original
                                      method=method)
        predictions_affine.append(prediction_affine.x)
    return predictions_affine


def test_comparison(num_tests=200):
    """
    Compara la precisión del método original vs RefinementEngine
    """
    print('='*80)
    print('TEST: Comparación affine() original vs RefinementEngine')
    print('='*80)
    
    # Cargar modelo
    modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
    modelo.load_state_dict(torch.load("e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2/data/entrenamientos/PUMA/final_mdn_model_puma.pth"))
    modelo.eval()
    modelo = modelo.double()
    
    # Crear RefinementEngine
    refiner = RefinementEngine(
        mgd_function=MGD_PUMA,
        method='Nelder-Mead',
        tolerance=1e-16,
        max_iterations=None,
        position_only=True
    )
    
    # Generar poses aleatorias
    range_px = [0.1, 0.3]
    range_py = [0.1, 0.3]
    range_pz = [0.2, 0.3]
    
    values = [np.random.uniform(range_px[0], range_px[1], num_tests),
              np.random.uniform(range_py[0], range_py[1], num_tests),
              np.random.uniform(range_pz[0], range_pz[1], num_tests)]
    
    values = np.transpose(values)
    values_tensor = torch.tensor(values, dtype=torch.float64)
    
    # Predicción MDN
    predictions = []
    with torch.no_grad():
        pi, mu, sigma = modelo(values_tensor)
        for i in range(num_tests):
            top_pi_index = torch.argmax(pi[i])
            pred = mu[i, top_pi_index]
            predictions.append(pred.numpy())
    
    predictions = np.array(predictions)
    
    print('\n' + '='*80)
    print('MÉTODO 1: affine() ORIGINAL')
    print('='*80)
    print('\nRefinando con affine() original (tol=1e-16, sin max_iter)...')
    
    predictions_original = affine_original(predictions, values_tensor, num_tests, 'Nelder-Mead')
    
    # Calcular errores método original
    errores_original = []
    for i in range(num_tests):
        pose_calc = MGD_original(predictions_original[i][0], predictions_original[i][1], 
                                predictions_original[i][2], 0, 0, 0)
        error = np.sqrt(np.sum((values[i] - np.array(pose_calc)) ** 2))
        errores_original.append(error)
    
    errores_original = np.array(errores_original)
    
    print(f'\nErrores con affine() original:')
    print(f'  - Mínimo:  {np.min(errores_original):.3e} m')
    print(f'  - Máximo:  {np.max(errores_original):.3e} m')
    print(f'  - Media:   {np.mean(errores_original):.3e} m')
    print(f'  - Mediana: {np.median(errores_original):.3e} m')
    
    contador_1e16_orig = np.sum(errores_original < 1e-16)
    contador_1e15_orig = np.sum(errores_original < 1e-15)
    
    print(f'\nCasos < 10^-16 m: {contador_1e16_orig} / {num_tests} ({100*contador_1e16_orig/num_tests:.1f}%)')
    print(f'Casos < 10^-15 m: {contador_1e15_orig} / {num_tests} ({100*contador_1e15_orig/num_tests:.1f}%)')
    
    print('\n' + '='*80)
    print('MÉTODO 2: RefinementEngine ACTUALIZADO')
    print('='*80)
    print('\nRefinando con RefinementEngine (tol=1e-16, sin max_iter)...')
    
    errores_refiner = []
    for i in range(num_tests):
        result = refiner.refine(predictions[i], values[i], compute_initial_error=False)
        error_m = result['error_final_mm'] / 1000.0  # mm a m
        errores_refiner.append(error_m)
    
    errores_refiner = np.array(errores_refiner)
    
    print(f'\nErrores con RefinementEngine:')
    print(f'  - Mínimo:  {np.min(errores_refiner):.3e} m')
    print(f'  - Máximo:  {np.max(errores_refiner):.3e} m')
    print(f'  - Media:   {np.mean(errores_refiner):.3e} m')
    print(f'  - Mediana: {np.median(errores_refiner):.3e} m')
    
    contador_1e16_ref = np.sum(errores_refiner < 1e-16)
    contador_1e15_ref = np.sum(errores_refiner < 1e-15)
    
    print(f'\nCasos < 10^-16 m: {contador_1e16_ref} / {num_tests} ({100*contador_1e16_ref/num_tests:.1f}%)')
    print(f'Casos < 10^-15 m: {contador_1e15_ref} / {num_tests} ({100*contador_1e15_ref/num_tests:.1f}%)')
    
    print('\n' + '='*80)
    print('COMPARACIÓN DIRECTA')
    print('='*80)
    
    print(f'\naffine() original:')
    print(f'  - {100*contador_1e16_orig/num_tests:.1f}% casos < 10^-16 m')
    print(f'  - {100*contador_1e15_orig/num_tests:.1f}% casos < 10^-15 m')
    print(f'  - Mediana: {np.median(errores_original):.3e} m')
    
    print(f'\nRefinementEngine:')
    print(f'  - {100*contador_1e16_ref/num_tests:.1f}% casos < 10^-16 m')
    print(f'  - {100*contador_1e15_ref/num_tests:.1f}% casos < 10^-15 m')
    print(f'  - Mediana: {np.median(errores_refiner):.3e} m')
    
    diferencia = np.abs(errores_original - errores_refiner)
    print(f'\nDiferencia entre métodos:')
    print(f'  - Máxima diferencia: {np.max(diferencia):.3e} m')
    print(f'  - Media diferencia:  {np.mean(diferencia):.3e} m')
    
    if np.max(diferencia) < 1e-14:
        print('\n✅ Ambos métodos son equivalentes (diferencia < 10^-14 m)')
    else:
        print('\n⚠️  Hay diferencias significativas entre los métodos')
        print('\nMostrando 5 casos con mayor diferencia:')
        indices_diff = np.argsort(diferencia)[-5:]
        for idx in indices_diff:
            print(f'  Caso {idx}: affine={errores_original[idx]:.3e}, refiner={errores_refiner[idx]:.3e}, diff={diferencia[idx]:.3e}')


if __name__ == '__main__':
    test_comparison(num_tests=200)
