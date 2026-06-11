import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from scipy.io import savemat
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
from datetime import datetime

from final_train_mdn_r700 import MDN


# =====================================================
# 1. Cinemática directa (MGD)
# =====================================================
def MGD(t1, t2, t3, t4, t5, t6):
    D3 = 0.4
    D4 = 0.45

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

    px = D3 * np.cos(t1) * np.cos(t2) + D4 * np.cos(t1) * np.cos(t2 + t3) - \
         D3 * np.cos(np.pi / 2) * np.sin(t1) * np.sin(t2) - D4 * np.cos(np.pi / 2) * np.sin(t1) * np.sin(t2 + t3)

    py = D3 * np.cos(t2) * np.sin(t1) + D4 * np.cos(t2 + t3) * np.sin(t1) + \
         D3 * np.cos(np.pi / 2) * np.cos(t1) * np.sin(t2) + D4 * np.cos(np.pi / 2) * np.cos(t1) * np.sin(t2 + t3)

    pz = D3 * np.sin(np.pi / 2) * np.sin(t2) + D4 * np.sin(np.pi / 2) * np.sin(t2 + t3)

    return [px, py, pz]


# =====================================================
# 2. Función de optimización (para afinamiento)
# =====================================================
def optimization_function(valores_articulares, posicion_objetivo):
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                          valores_articulares[2], 0, 0, 0)
    error = np.sqrt(np.sum((np.array(posicion_actual) - posicion_objetivo) ** 2))
    return error


# =====================================================
# 3. Ajuste fino (affine)
# =====================================================
def affine(predictions, values, cant_puntos, method):
    predictions_affine = []
    ik_times = []
    failed_cases = []

    for i in range(cant_puntos):
        posicion_objetivo = values[i, 0:3]
        start = time.time()

        result = minimize(
            optimization_function,
            predictions[i],
            args=(posicion_objetivo,),
            tol=1e-15,
            method=method
        )

        end = time.time()
        ik_times.append(end - start)

        if not result.success:
            failed_cases.append(i)

        predictions_affine.append(result.x)

    return predictions_affine, ik_times, failed_cases


# =====================================================
# 4. Función principal init()
# =====================================================
def init(method, model):
    np.random.seed(42)
    torch.manual_seed(42)

    # ========================
    # Generación de configuraciones articulares (como en el primer código)
    # ========================
    theta_ranges = [
        (-np.pi, np.pi),   # θ1
        (-np.pi, np.pi),   # θ2
        (-np.pi, np.pi),   # θ3
        (-np.pi, np.pi),   # θ4
        (-np.pi, np.pi),   # θ5
        (-np.pi, np.pi)    # θ6
    ]

    can_puntos = 1000
    thetas = np.zeros((can_puntos, 6))
    for i in range(6):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)

    # Calcular posiciones cartesianas mediante MGD
    values = []
    for i in range(can_puntos):
        values.append(MGD(thetas[i, 0], thetas[i, 1], thetas[i, 2],
                          thetas[i, 3], thetas[i, 4], thetas[i, 5]))
    values = np.array(values)  # (N, 3)

    # ========================
    # Predicción con el modelo MDN
    # ========================
    model.eval()
    model = model.double()  # Convertir a float64 para máxima precisión
    inputs_tensor = torch.tensor(values, dtype=torch.float64)

    start_mdn = time.time()
    with torch.no_grad():
        pi, mu, sigma = model(inputs_tensor)
    end_mdn = time.time()

    tiempo_total_mdn = end_mdn - start_mdn
    tiempo_promedio_mdn = tiempo_total_mdn / can_puntos

    predictions = []
    for i in range(can_puntos):
        top_pi_index = torch.argmax(pi[i])
        pred = mu[i, top_pi_index]
        predictions.append(pred.numpy())
    predictions = np.array(predictions)

    # ========================
    # Aplicar ajuste affine
    # ========================
    predictions_affine, ik_times, failed_cases = affine(predictions, values, can_puntos, method)

    # ========================
    # Cálculo de errores
    # ========================
    errors = []
    total_times = []

    for i in range(can_puntos):
        pred_cart = MGD(predictions_affine[i][0], predictions_affine[i][1], predictions_affine[i][2], 0, 0, 0)
        pow_error = np.sum((values[i] - np.array(pred_cart)) ** 2)
        errors.append(np.sqrt(pow_error))
        total_times.append(tiempo_promedio_mdn + ik_times[i])

    errors = np.array(errors)
    total_times = np.array(total_times)

    # ========================
    # Filtrado de outliers
    # ========================
    Q1, Q3 = np.percentile(errors, [25, 75])
    IQR = Q3 - Q1
    umbral = 1.5 * IQR
    valid_mask = (errors >= Q1 - umbral) & (errors <= Q3 + umbral)
    valid_errors = errors[valid_mask]
    valid_times = total_times[valid_mask]

    # ========================
    # Resultados y gráficas
    # ========================
    print(f"Porcentaje de válidos: {len(valid_errors)/len(errors):.2%}")
    print(f"Tiempo promedio MDN por muestra: {tiempo_promedio_mdn*1000:.4f} ms")
    print(f"Tiempo promedio total por muestra: {np.mean(valid_times)*1000:.4f} ms")

    plt.figure(figsize=(8, 5))
    plt.plot(errors, marker='.', linestyle='', markersize=3, label='Errores individuales')
    plt.yscale('log')
    plt.title(f'Error IA: {method}')
    plt.xlabel('Número de muestras válidas')
    plt.ylabel('Error [m]')
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(ik_times, label="Tiempo total por muestra", color='orange')
    plt.xlabel("Índice de muestra")
    plt.ylabel("Tiempo [s]")
    plt.title("Tiempo total de obtención de la solución (MDN + optimización)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ========================
    # Guardar resultados
    # ========================
    os.makedirs("data_probe/r700", exist_ok=True)
    filename = f"data_probe/r700/resultados_IK_R700.mat"

    data_to_save = {
        "errors": errors,
        "ik_times": ik_times,
        "total_times": total_times,
        "valid_errors": valid_errors,
        "valid_times": valid_times,
        "failed_cases_count": len(failed_cases),
        "num_samples": can_puntos,
        "mdn_time_per_sample": tiempo_promedio_mdn
    }

    savemat(filename, data_to_save)
    print(f"✅ Resultados guardados en: {filename}")


# =====================================================
# 5. Ejecución principal
# =====================================================
if __name__ == "__main__":
    modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
    modelo.load_state_dict(torch.load("mdn_model_r700.pth", map_location='cpu'))
    list_methods = ["Nelder-Mead"]
    for method in list_methods:
        init(method, modelo)
