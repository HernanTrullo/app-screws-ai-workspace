"""
Investigación profunda: ¿Por qué método original da 10^-16 m y RefinementEngine da 10^-8 m?
"""
import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
import torch
from scipy.optimize import minimize
import torch.nn as nn
import torch.nn.functional as F

from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA

# Definir clase MDN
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

# MGD simplificada
def MGD_simplified(t1, t2, t3, t4=0, t5=0, t6=0):
    d3 = 0.45
    r4 = 0.4
    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3
    return np.array([px, py, pz])

# Cargar modelo
modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
modelo.load_state_dict(torch.load("data/entrenamientos/PUMA/final_mdn_model_puma.pth", map_location='cpu'))
modelo.eval()
modelo = modelo.double()

# Generar UNA pose de prueba
np.random.seed(42)
q_real = np.array([0.49671415, -0.1382643, 0.0])
pose = MGD_PUMA(q_real)

print('='*80)
print('INVESTIGACION: Una pose, dos métodos diferentes')
print('='*80)
print(f'\nq_real: {q_real}')
print(f'pose:   {pose}')

# =============================================================================
# METODO 1: Código original (usando MGD_simplified y double())
# =============================================================================
print('\n' + '='*80)
print('METODO 1: Código ORIGINAL')
print('='*80)

# Predicción con double()
entrada_tensor = torch.tensor(pose, dtype=torch.float64).unsqueeze(0)
with torch.no_grad():
    pi, mu, sigma = modelo(entrada_tensor)

top_pi_index = torch.argmax(pi[0])
q_mdn_original = mu[0, top_pi_index].numpy()

print(f'\nPredicción MDN (double): {q_mdn_original}')
print(f'  Tipo: {type(q_mdn_original[0])}')

# Función de optimización (del original)
def optimization_function_original(q, pose_target):
    p = MGD_simplified(q[0], q[1], q[2])
    return np.sqrt(np.sum((p - pose_target)**2))

# Optimizar
result1 = minimize(
    optimization_function_original,
    q_mdn_original,
    args=(pose,),
    tol=1e-15,
    method='Nelder-Mead',
    options={'maxiter': 400}
)

q_opt1 = result1.x
error1 = result1.fun

print(f'\nOptimización:')
print(f'  q_optimized: {q_opt1}')
print(f'  error:       {error1:.6e} m')
print(f'  success:     {result1.success}')
print(f'  nit:         {result1.nit}')

# =============================================================================
# METODO 2: RefinementEngine (usando MGD_PUMA y float32)
# =============================================================================
print('\n' + '='*80)
print('METODO 2: RefinementEngine')
print('='*80)

from core.toolbox.IA.src.predictor import create_predictor
predictor = create_predictor('PUMA', MGD_PUMA, use_refinement=True)

result2 = predictor.predict(pose, return_metrics=True)
q_mdn_refiner = result2.get('q_initial', result2.get('q_mdn', None))
q_opt2 = result2['q_predicted']
error2 = result2['error_final_mm'] / 1000.0

if q_mdn_refiner is not None:
    print(f'\nPredicción MDN (float32): {q_mdn_refiner}')
    print(f'  Tipo: {type(q_mdn_refiner[0])}')
else:
    print(f'\nPredicción MDN no disponible en result2')
    print(f'Keys disponibles: {list(result2.keys())}')

print(f'\nOptimización:')
print(f'  q_optimized: {q_opt2}')
print(f'  error:       {error2:.6e} m')

# =============================================================================
# COMPARACION
# =============================================================================
print('\n' + '='*80)
print('ANALISIS')
print('='*80)

print(f'\nPredicciones MDN:')
print(f'  Original:         {q_mdn_original}')
print(f'  RefinementEngine: {q_mdn_refiner}')
print(f'  Diferencia:       {np.linalg.norm(q_mdn_original - q_mdn_refiner):.6e}')

print(f'\nResultados optimizados:')
print(f'  Original:         {q_opt1}')
print(f'  RefinementEngine: {q_opt2}')
print(f'  Diferencia:       {np.linalg.norm(q_opt1 - q_opt2):.6e}')

print(f'\nErrores finales:')
print(f'  Original:         {error1:.6e} m')
print(f'  RefinementEngine: {error2:.6e} m')
print(f'  Ratio:            {error2/error1:.1f}x peor')

print(f'\n¿Son iguales las predicciones MDN? {np.allclose(q_mdn_original, q_mdn_refiner, atol=1e-6)}')

# Verificar si el problema es el dtype
print('\n' + '='*80)
print('HIPOTESIS: ¿Es el dtype (float64 vs float32)?')
print('='*80)

# Cargar modelo con float32
modelo_f32 = MDN(input_dim=3, output_dim=3, num_mixtures=3)
modelo_f32.load_state_dict(torch.load("data/entrenamientos/PUMA/final_mdn_model_puma.pth", map_location='cpu'))
modelo_f32.eval()  # SIN .double()

entrada_f32 = torch.tensor(pose, dtype=torch.float32).unsqueeze(0)
with torch.no_grad():
    pi_f32, mu_f32, sigma_f32 = modelo_f32(entrada_f32)

top_pi_index_f32 = torch.argmax(pi_f32[0])
q_mdn_f32 = mu_f32[0, top_pi_index_f32].numpy()

print(f'\nPredicción con float32: {q_mdn_f32}')
print(f'Predicción con float64: {q_mdn_original}')
print(f'Diferencia: {np.linalg.norm(q_mdn_f32 - q_mdn_original):.6e}')
