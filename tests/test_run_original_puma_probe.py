"""
Test: Ejecutar el código ORIGINAL de mdn_precise_probe.py pero con output detallado
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
import torch
import torch.nn as nn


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
        pi = torch.softmax(self.pi(h), dim=-1)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)
        return pi, mu, sigma

def MGD(t1, t2, t3, t4, t5, t6):
    d3 = 0.45
    r4 = 0.4

    # Calcular componentes de la matriz de rotación
    sx = np.cos(t1) * np.cos(t2 + t3 + t4) * np.cos(t5) - \
         np.cos(np.pi / 2) ** 2 * np.cos(t2 + t3 + t4) * np.sin(t1) * np.sin(t5) - \
         np.sin(np.pi / 2) ** 2 * np.sin(t1) * np.sin(t5) - \
         np.cos(np.pi / 2) * np.sin(t2 + t3 + t4) * np.sin(t1 + t5)

    sy = np.cos(t2 + t3 + t4) * np.cos(t5) * np.sin(t1) + \
         np.cos(np.pi / 2) * np.cos(t1 + t5) * np.sin(t2 + t3 + t4) + \
         np.cos(np.pi / 2) ** 2 * np.cos(t1) * np.cos(t2 + t3 + t4) * np.sin(t5) + \
         np.cos(t1) * np.sin(np.pi / 2) ** 2 * np.sin(t5)

    sz = np.cos(t5) * np.sin(np.pi / 2) * np.sin(t2 + t3 + t4) - \
         np.cos(np.pi / 2) * np.sin(np.pi / 2) * np.sin(t5) + \
         np.cos(np.pi / 2) * np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) * np.sin(t5)

    nx = - (np.cos(np.pi / 2) ** 2 * np.cos(t2 + t3 + t4) * np.cos(t5) * np.sin(t1)) - \
         np.cos(t5) * np.sin(np.pi / 2) ** 2 * np.sin(t1) - \
         np.cos(np.pi / 2) * np.cos(t1 + t5) * np.sin(t2 + t3 + t4) - \
         np.cos(t1) * np.cos(t2 + t3 + t4) * np.sin(t5)

    ny = np.cos(np.pi / 2) ** 2 * np.cos(t1) * np.cos(t2 + t3 + t4) * np.cos(t5) + \
         np.cos(t1) * np.cos(t5) * np.sin(np.pi / 2) ** 2 - np.cos(t2 + t3 + t4) * np.sin(t1) * np.sin(t5) - \
         np.cos(np.pi / 2) * np.sin(t2 + t3 + t4) * np.sin(t1 + t5)

    nz = - (np.cos(np.pi / 2) * np.cos(t5) * np.sin(np.pi / 2)) + \
         np.cos(np.pi / 2) * np.cos(t2 + t3 + t4) * np.cos(t5) * np.sin(np.pi / 2) - \
         np.sin(np.pi / 2) * np.sin(t2 + t3 + t4) * np.sin(t5)

    ax = np.cos(np.pi / 2) * np.sin(np.pi / 2) * np.sin(t1) - \
         np.cos(np.pi / 2) * np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) * np.sin(t1) - \
         np.cos(t1) * np.sin(np.pi / 2) * np.sin(t2 + t3 + t4)

    ay = - (np.cos(np.pi / 2) * np.cos(t1) * np.sin(np.pi / 2)) + \
         np.cos(np.pi / 2) * np.cos(t1) * np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) - \
         np.sin(np.pi / 2) * np.sin(t1) * np.sin(t2 + t3 + t4)

    az = np.cos(np.pi / 2) ** 2 + np.cos(t2 + t3 + t4) * np.sin(np.pi / 2) ** 2

    # Cálculo de las posiciones xa, ya, za
    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3

    return [px, py, pz]


def optimization_function(valores_articulares, posicion_objetivo):
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                          valores_articulares[2], 0, 0, 0)
    error = np.sqrt(np.sum((posicion_actual - posicion_objetivo) ** 2))
    return error


def affine(predictions, values, cant_puntos, method):
    predictions_affine = []
    # afinar la predicción
    for i in range(cant_puntos):
        posicion_objetivo = values[i, 0:3]
        prediction_affine = minimize(optimization_function,
                                      predictions[i],
                                      args=(posicion_objetivo.numpy(),),
                                      tol=1e-16,  # ← TOLERANCIA MUY ESTRICTA
                                      method=method)
        predictions_affine.append(prediction_affine.x)
    return predictions_affine


def init(method, model):
    # Predicción de nuevos datos
    range_px = [0.1, 0.3]
    range_py = [0.1, 0.3]
    range_pz = [0.2, 0.3]

    can_puntos = 200
    values = [np.random.uniform(range_px[0], range_px[1], can_puntos),
              np.random.uniform(range_py[0], range_py[1], can_puntos),
              np.random.uniform(range_pz[0], range_pz[1], can_puntos)]

    values = np.transpose(values)
    values = torch.tensor(values, dtype=torch.float64)
    
    # Predicción con el modelo MDN
    model.eval()
    model = model.double()
    predictions = []

    with torch.no_grad():
        pi, mu, sigma = model(values)

        for i in range(can_puntos):
            top_pi_index = torch.argmax(pi[i])
            pred = mu[i, top_pi_index]
            predictions.append(pred.numpy())

    predictions = np.array(predictions)
    
    print("="*80)
    print("EJECUTANDO CÓDIGO ORIGINAL DE mdn_precise_probe.py")
    print("="*80)
    print(f"\nMétodo de optimización: {method}")
    print(f"Tolerancia: 1e-16")
    print(f"Número de puntos: {can_puntos}")
    print("\nRefinando predicciones con affine()...")
    
    predictions_affine = affine(predictions, values, can_puntos, method)

    # Calcular errores
    mses = []
    for i in range(can_puntos):
        pow_error = 0
        prediction_cart = MGD(predictions_affine[i][0], predictions_affine[i][1], 
                             predictions_affine[i][2], 0, 0, 0)
        for j in range(3):
            pow_error = pow_error + (values[i][j] - prediction_cart[j]) ** 2
        mses.append(np.sqrt(pow_error))

    mses = np.array(mses)
    
    # Filtrado de outliers
    Q1 = np.percentile(mses, 25)
    Q3 = np.percentile(mses, 75)
    IQR = Q3 - Q1
    umbral = 1.5 * IQR
    msess = np.array([valor for valor in mses if Q1 - umbral <= valor <= Q3 + umbral])
    
    print("\n" + "="*80)
    print("RESULTADOS")
    print("="*80)
    
    print(f"\nTodos los errores ({len(mses)} casos):")
    print(f"  - Mínimo:  {np.min(mses):.3e} m")
    print(f"  - Máximo:  {np.max(mses):.3e} m")
    print(f"  - Media:   {np.mean(mses):.3e} m")
    print(f"  - Mediana: {np.median(mses):.3e} m")
    
    print(f"\nDespués de filtrar outliers ({len(msess)} casos):")
    print(f"  - Mínimo:  {np.min(msess):.3e} m")
    print(f"  - Máximo:  {np.max(msess):.3e} m")
    print(f"  - Media:   {np.mean(msess):.3e} m")
    print(f"  - Mediana: {np.median(msess):.3e} m")
    print(f"  - Proporción válidos: {len(msess)/len(mses):.2f}")
    
    # Contar por rango
    contador_1e16 = np.sum(mses < 1e-16)
    contador_1e15 = np.sum(mses < 1e-15)
    contador_1e14 = np.sum(mses < 1e-14)
    contador_1e13 = np.sum(mses < 1e-13)
    contador_1e12 = np.sum(mses < 1e-12)
    contador_1e11 = np.sum(mses < 1e-11)
    contador_1e10 = np.sum(mses < 1e-10)
    
    print("\n" + "="*80)
    print("DISTRIBUCIÓN POR RANGO")
    print("="*80)
    print(f"\nCasos con error < 10^-16 m: {contador_1e16:3d} / {len(mses)} ({100*contador_1e16/len(mses):.1f}%)")
    print(f"Casos con error < 10^-15 m: {contador_1e15:3d} / {len(mses)} ({100*contador_1e15/len(mses):.1f}%)")
    print(f"Casos con error < 10^-14 m: {contador_1e14:3d} / {len(mses)} ({100*contador_1e14/len(mses):.1f}%)")
    print(f"Casos con error < 10^-13 m: {contador_1e13:3d} / {len(mses)} ({100*contador_1e13/len(mses):.1f}%)")
    print(f"Casos con error < 10^-12 m: {contador_1e12:3d} / {len(mses)} ({100*contador_1e12/len(mses):.1f}%)")
    print(f"Casos con error < 10^-11 m: {contador_1e11:3d} / {len(mses)} ({100*contador_1e11/len(mses):.1f}%)")
    print(f"Casos con error < 10^-10 m: {contador_1e10:3d} / {len(mses)} ({100*contador_1e10/len(mses):.1f}%)")
    
    # Mostrar los 10 mejores casos
    print("\n" + "="*80)
    print("10 MEJORES CASOS")
    print("="*80)
    indices_ordenados = np.argsort(mses)
    for i in range(min(10, len(mses))):
        idx = indices_ordenados[i]
        print(f"Caso {idx+1:3d}: Error = {mses[idx]:.3e} m")
    
    # Gráfica
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(mses, 'o', markersize=3, alpha=0.6)
    plt.yscale('log')
    plt.title(f'Error IA: {method} (Todos los casos)')
    plt.xlabel('Número de muestra')
    plt.ylabel('Error [m] (escala log)')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=1e-16, color='r', linestyle='--', label='10^-16 m')
    plt.axhline(y=1e-15, color='orange', linestyle='--', label='10^-15 m')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(msess, 'o', markersize=3, alpha=0.6)
    plt.title(f'Error IA: {method} (Sin outliers)')
    plt.xlabel('Número de muestra')
    plt.ylabel('Error [m]')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('test_original_puma_probe.png', dpi=150)
    print(f"\n✓ Gráfica guardada: test_original_puma_probe.png")
    plt.show()


if __name__ == '__main__':
    list_methods = ["Nelder-Mead"]
    modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
    modelo.load_state_dict(torch.load("e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2/data/entrenamientos/PUMA/final_mdn_model_puma.pth"))
    
    for method in list_methods:
        init(method, modelo)
