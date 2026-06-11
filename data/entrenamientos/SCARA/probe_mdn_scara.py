import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.io import savemat
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
from datetime import datetime

from train_mdn_scara import MDN
from robot_scara import mgd_scara


# =====================================================
# 1. Función de optimización (para afinamiento)
# =====================================================
def optimization_function(valores_articulares, posicion_objetivo):
    posicion_actual = mgd_scara(valores_articulares[0], valores_articulares[1],
                                 valores_articulares[2], valores_articulares[3])
    error = np.sqrt(np.sum((np.array(posicion_actual) - posicion_objetivo) ** 2))
    return error


# =====================================================
# 2. Ajuste fino (affine)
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
# 3. Función principal init()
# =====================================================
def init(method, model):
    np.random.seed(42)
    torch.manual_seed(42)

    # ========================
    # Generación de configuraciones articulares
    # ========================
    theta_ranges = [
        (-np.pi/4, np.pi/4),   # q1
        (-np.pi/4, np.pi/4),   # q2
        (0,0),   # q3
        (0.1, 0.2)          # q4
    ]

    can_puntos = 1000
    thetas = np.zeros((can_puntos, 4))
    for i in range(4):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)

    # Calcular posiciones cartesianas mediante MGD
    values = []
    for i in range(can_puntos):
        values.append(mgd_scara(thetas[i, 0], thetas[i, 1], thetas[i, 2], thetas[i, 3]))
    values = np.array(values)  # (N, 3)

    # ========================
    # Predicción con el modelo MDN
    # ========================
    model.eval()
    model = model.double()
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
        pred_cart = mgd_scara(predictions_affine[i][0], predictions_affine[i][1], 
                              predictions_affine[i][2], predictions_affine[i][3])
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
    plt.title(f'Error IA SCARA: {method}')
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
    os.makedirs("data_probe/scara", exist_ok=True)
    filename = f"data_probe/scara/resultados_IK_SCARA_ECR.mat"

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
# 4. Ejecución principal
# =====================================================
if __name__ == "__main__":
    modelo = MDN(input_dim=3, output_dim=4, num_mixtures=6)
    modelo.load_state_dict(torch.load("SCARA/mdn_model_scara.pth", map_location='cpu'))
    list_methods = ["Nelder-Mead"]
    for method in list_methods:
        init(method, modelo)
