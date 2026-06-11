"""
Investigación: ¿Por qué affine() original da 10^-16 pero predictor da 10^-8?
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

# Cargar modelo MDN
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


print('='*80)
print('INVESTIGACION: Diferencia entre affine() original y RefinementEngine')
print('='*80)

# Cargar modelo
modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
modelo.load_state_dict(torch.load("e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2/data/entrenamientos/PUMA/final_mdn_model_puma.pth"))
modelo.eval()
modelo = modelo.double()

# Generar UNA pose de prueba
np.random.seed(42)
px, py, pz = 0.2, 0.25, 0.25
pose = np.array([px, py, pz])
pose_tensor = torch.tensor([pose], dtype=torch.float64)

print(f'\nPose de prueba: {pose}')

# Predicción MDN
with torch.no_grad():
    pi, mu, sigma = modelo(pose_tensor)
    top_pi_index = torch.argmax(pi[0])
    q_mdn = mu[0, top_pi_index].numpy()

print(f'Predicción MDN: {q_mdn}')

print('\n' + '='*80)
print('MÉTODO 1: affine() ORIGINAL (como en mdn_precise_probe.py)')
print('='*80)

print('\nLlamada a minimize:')
print('  minimize(optimization_function_original,')
print('           q_mdn,')
print('           args=(pose,),  # <-- pose como numpy array')
print('           tol=1e-16,')
print('           method="Nelder-Mead")')

result_original = minimize(
    optimization_function_original,
    q_mdn,
    args=(pose,),  # pose directa
    tol=1e-16,
    method='Nelder-Mead'
)

pose_validacion_1 = MGD_original(result_original.x[0], result_original.x[1], result_original.x[2], 0, 0, 0)
error_1 = np.sqrt(np.sum((pose - np.array(pose_validacion_1)) ** 2))

print(f'\nResultado:')
print(f'  q_refined: {result_original.x}')
print(f'  Iteraciones: {result_original.nfev}')
print(f'  Success: {result_original.success}')
print(f'  Message: {result_original.message}')
print(f'  Error: {error_1:.3e} m')

print('\n' + '='*80)
print('MÉTODO 2: RefinementEngine (como en el predictor)')
print('='*80)

refiner = RefinementEngine(
    mgd_function=MGD_PUMA,
    method='Nelder-Mead',
    tolerance=1e-16,
    max_iterations=None,
    position_only=True
)

print('\nLlamada a refiner.refine:')
print('  refiner._objective_function(q, target_pose):')
print('    current_pose = MGD_PUMA(q)  # <-- MGD_PUMA retorna numpy array')
print('    error = sqrt(sum((current_pose - target_pose)**2))')

result_refiner = refiner.refine(q_mdn, pose, compute_initial_error=True)

error_2 = result_refiner['error_final_mm'] / 1000.0

print(f'\nResultado:')
print(f'  q_refined: {result_refiner["q_refined"]}')
print(f'  Success: {result_refiner["success"]}')
print(f'  Error: {error_2:.3e} m')

print('\n' + '='*80)
print('COMPARACION')
print('='*80)

print(f'\nMétodo 1 (affine original): {error_1:.3e} m')
print(f'Método 2 (RefinementEngine): {error_2:.3e} m')
print(f'Diferencia: {abs(error_1 - error_2):.3e} m')

if abs(error_1 - error_2) < 1e-14:
    print('\n==> Son IDENTICOS (diferencia < 10^-14 m)')
else:
    print('\n==> HAY DIFERENCIA significativa')

print('\n' + '='*80)
print('ANALISIS DE LAS FUNCIONES MGD')
print('='*80)

# Verificar si las funciones MGD dan lo mismo
q_test = np.array([1.0, 0.5, -0.3])

pose_mgd_original = MGD_original(q_test[0], q_test[1], q_test[2], 0, 0, 0)
pose_mgd_puma = MGD_PUMA(q_test)

print(f'\nPara q = {q_test}:')
print(f'  MGD_original: {pose_mgd_original}')
print(f'  MGD_PUMA:     {pose_mgd_puma}')
print(f'  Diferencia:   {np.linalg.norm(np.array(pose_mgd_original) - pose_mgd_puma):.3e}')

if np.linalg.norm(np.array(pose_mgd_original) - pose_mgd_puma) < 1e-14:
    print('\n==> Las funciones MGD son IDENTICAS')
else:
    print('\n==> HAY DIFERENCIA entre las funciones MGD!')

print('\n' + '='*80)
print('CONCLUSION')
print('='*80)

if abs(error_1 - error_2) < 1e-14 and np.linalg.norm(np.array(pose_mgd_original) - pose_mgd_puma) < 1e-14:
    print('\nLos métodos son IDENTICOS.')
    print('La diferencia en resultados previos se debe a:')
    print('  1. Diferentes poses de prueba')
    print('  2. Diferentes semillas aleatorias')
    print('  3. Distribución de poses en el workspace')
else:
    print('\nHay diferencias técnicas entre los métodos.')
    print('Posibles causas:')
    if np.linalg.norm(np.array(pose_mgd_original) - pose_mgd_puma) >= 1e-14:
        print('  - Las funciones MGD no son idénticas')
    print('  - Diferente manejo de tipos de datos (list vs array)')
    print('  - Diferente propagación de errores numéricos')
