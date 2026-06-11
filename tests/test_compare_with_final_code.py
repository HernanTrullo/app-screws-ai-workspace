"""
Comparación EXACTA: Reproducir el código de final_mdn_model_puma.py vs RefinementEngine
"""
import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
import torch
from scipy.optimize import minimize
import time

# Imports del proyecto
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
from core.toolbox.IA.src.predictor import create_predictor
import torch.nn as nn

# Definir clase MDN directamente (para evitar cargar datos en mdn_precise_train.py)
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
        pi = F.softmax(self.pi(h), dim=-1)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h).view(-1, self.num_mixtures, self.output_dim))
        return pi, mu, sigma

import torch.nn.functional as F

# ============================================================================
# MGD simplificada (como en final_mdn_model_puma.py)
# ============================================================================
def MGD_simplified(t1, t2, t3, t4=0, t5=0, t6=0):
    """MGD simplificada del archivo original"""
    d3 = 0.45
    r4 = 0.4
    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3
    return [px, py, pz]

# ============================================================================
# METODO 1: Código EXACTO de final_mdn_model_puma.py
# ============================================================================
def method_original_final():
    print('='*80)
    print('METODO 1: Código EXACTO de final_mdn_model_puma.py')
    print('='*80)
    
    # Cargar modelo como en el archivo original
    modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
    modelo.load_state_dict(torch.load("data/entrenamientos/PUMA/final_mdn_model_puma.pth", map_location='cpu'))
    modelo.eval()
    modelo = modelo.double()
    
    # Generar 10 poses de prueba
    np.random.seed(42)
    theta_ranges = [(-np.pi, np.pi), (-np.pi, np.pi), (0, 0)]
    can_puntos = 10
    thetas = np.zeros((can_puntos, 3))
    for i in range(3):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)
    
    # Calcular posiciones cartesianas
    values = []
    for i in range(can_puntos):
        values.append(MGD_simplified(thetas[i, 0], thetas[i, 1], thetas[i, 2]))
    values = np.array(values)
    
    # Predicción con MDN
    entradas_tensor = torch.tensor(values, dtype=torch.float64)
    with torch.no_grad():
        pi, mu, sigma = modelo(entradas_tensor)
    
    predictions = []
    for i in range(can_puntos):
        top_pi_index = torch.argmax(pi[i])
        pred = mu[i, top_pi_index]
        predictions.append(pred.numpy())
    predictions = np.array(predictions)
    
    # Función de optimización (del original)
    def optimization_function(valores_articulares, posicion_objetivo):
        posicion_actual = MGD_simplified(valores_articulares[0], valores_articulares[1], valores_articulares[2])
        error = np.sqrt(np.sum((np.array(posicion_actual) - posicion_objetivo)**2))
        return error
    
    # Aplicar optimización (affine)
    errors_original = []
    print('\nOptimizando con parámetros del archivo original:')
    print('tol=1e-15, maxiter=400, method=Nelder-Mead')
    print()
    
    for i in range(can_puntos):
        posicion_objetivo = values[i, 0:3]
        
        result = minimize(
            optimization_function,
            predictions[i],
            args=(posicion_objetivo,),
            tol=1e-15,
            method='Nelder-Mead',
            options={'maxiter': 400}
        )
        
        # Calcular error final
        cart_pred = MGD_simplified(result.x[0], result.x[1], result.x[2])
        err = np.sqrt(np.sum((posicion_objetivo - np.array(cart_pred))**2))
        errors_original.append(err)
        
        print(f'Muestra {i+1}: error = {err:.6e} m')
    
    return np.array(errors_original)

# ============================================================================
# METODO 2: RefinementEngine (como usa la app)
# ============================================================================
def method_refinement_engine():
    print('\n' + '='*80)
    print('METODO 2: RefinementEngine (como usa la app)')
    print('='*80)
    
    # Generar las MISMAS 10 poses
    np.random.seed(42)
    theta_ranges = [(-np.pi, np.pi), (-np.pi, np.pi), (0, 0)]
    can_puntos = 10
    thetas = np.zeros((can_puntos, 3))
    for i in range(3):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)
    
    # Calcular posiciones cartesianas con MGD_PUMA (la de la app)
    values = []
    for i in range(can_puntos):
        q = thetas[i]
        pose = MGD_PUMA(q)
        values.append(pose)
    values = np.array(values)
    
    # Crear predictor
    predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)
    
    errors_refiner = []
    print('\nOptimizando con RefinementEngine:')
    print('tol=1e-16, max_iterations=None, method=Nelder-Mead')
    print()
    
    for i in range(can_puntos):
        pose = values[i]
        result = predictor.predict(pose, return_metrics=True)
        error_m = result['error_final_mm'] / 1000.0
        errors_refiner.append(error_m)
        
        print(f'Muestra {i+1}: error = {error_m:.6e} m')
    
    return np.array(errors_refiner)

# ============================================================================
# EJECUTAR COMPARACION
# ============================================================================
if __name__ == '__main__':
    errors1 = method_original_final()
    errors2 = method_refinement_engine()
    
    print('\n' + '='*80)
    print('COMPARACION')
    print('='*80)
    
    print(f'\nMétodo Original (tol=1e-15, maxiter=400):')
    print(f'  Error mínimo:  {np.min(errors1):.6e} m')
    print(f'  Error máximo:  {np.max(errors1):.6e} m')
    print(f'  Error medio:   {np.mean(errors1):.6e} m')
    print(f'  Error mediano: {np.median(errors1):.6e} m')
    print(f'  < 1e-16 m: {np.sum(errors1 < 1e-16)} casos ({np.sum(errors1 < 1e-16)/len(errors1)*100:.1f}%)')
    print(f'  < 1e-15 m: {np.sum(errors1 < 1e-15)} casos ({np.sum(errors1 < 1e-15)/len(errors1)*100:.1f}%)')
    print(f'  < 1e-8 m:  {np.sum(errors1 < 1e-8)} casos ({np.sum(errors1 < 1e-8)/len(errors1)*100:.1f}%)')
    
    print(f'\nRefinementEngine (tol=1e-16, max_iterations=None):')
    print(f'  Error mínimo:  {np.min(errors2):.6e} m')
    print(f'  Error máximo:  {np.max(errors2):.6e} m')
    print(f'  Error medio:   {np.mean(errors2):.6e} m')
    print(f'  Error mediano: {np.median(errors2):.6e} m')
    print(f'  < 1e-16 m: {np.sum(errors2 < 1e-16)} casos ({np.sum(errors2 < 1e-16)/len(errors2)*100:.1f}%)')
    print(f'  < 1e-15 m: {np.sum(errors2 < 1e-15)} casos ({np.sum(errors2 < 1e-15)/len(errors2)*100:.1f}%)')
    print(f'  < 1e-8 m:  {np.sum(errors2 < 1e-8)} casos ({np.sum(errors2 < 1e-8)/len(errors2)*100:.1f}%)')
    
    print('\n' + '='*80)
    print('ANALISIS')
    print('='*80)
    
    # Comparar muestra por muestra
    print('\nComparación muestra por muestra:')
    for i in range(len(errors1)):
        diff = abs(errors1[i] - errors2[i])
        status = '✓' if diff < 1e-10 else '✗'
        print(f'{status} Muestra {i+1}: Original={errors1[i]:.3e} m | Refiner={errors2[i]:.3e} m | Diff={diff:.3e} m')
