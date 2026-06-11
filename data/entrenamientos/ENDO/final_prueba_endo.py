import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.io import savemat
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy import sin, cos, sqrt, pi
from numpy import arctan2 as atan2
import os
import time
from datetime import datetime

from model_probabilistic import MDN

# =====================================================
# 2. Cinemática directa (MGD)
# =====================================================

def MGD(t1, t2, t3, r4, r5):
    sx = sin(t1)*sin(t3) + cos(t1)*cos(t2)*cos(t3)
    sy = cos(t2)*cos(t3)*sin(t1) - cos(t1)*sin(t3)
    sz = -cos(t3)*sin(t2)

    nx = cos(t1)*sin(t2)
    ny = sin(t1)*sin(t2)
    nz = cos(t2)

    ax = cos(t3)*sin(t1) - cos(t1)*cos(t2)*sin(t3)
    ay = -cos(t1)*cos(t3) - cos(t2)*sin(t1)*sin(t3)
    az = sin(t2)*sin(t3)

    px = (3*cos(t1)*cos(t2))/10 + r4*cos(t3)*sin(t1) + r5*cos(t3)*sin(t1) - r4*cos(t1)*cos(t2)*sin(t3) - r5*cos(t1)*cos(t2)*sin(t3)
    py = (3*cos(t2)*sin(t1))/10 - r4*cos(t1)*cos(t3) - r5*cos(t1)*cos(t3) - r4*cos(t2)*sin(t1)*sin(t3) - r5*cos(t2)*sin(t1)*sin(t3)
    pz = r4*sin(t2)*sin(t3) - (3*sin(t2))/10 + r5*sin(t2)*sin(t3)

    R = np.array([[sx, nx, ax],
                  [sy, ny, ay],
                  [sz, nz, az]])

    rotx = atan2(R[2,1], R[2,2])
    roty = atan2(-R[2,0], sqrt(R[2,1]**2 + R[2,2]**2))
    rotz = atan2(R[1,0], R[0,0])

    return [px, py, pz, rotx, roty, rotz]


# =====================================================
# 3. Función de optimización (para afinamiento)
# =====================================================

def optimization_function(valores_articulares, posicion_objetivo):
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                          valores_articulares[2], valores_articulares[3], valores_articulares[4])
    error = np.sqrt(np.sum((np.array(posicion_actual[0:3]) - posicion_objetivo)**2))
    return error


# =====================================================
# 4. Función affine (ajuste fino de las predicciones)
# =====================================================

def affine(predictions, values, cant_puntos, method):
    predictions_affine = []
    ik_times = []
    failed_cases = []

    for i in range(cant_puntos):
        posicion_objetivo = values[i, 0:3]
        start = time.time()

        prediction_affine = minimize(
            optimization_function,
            predictions[i],
            args=(posicion_objetivo,),
            tol=1e-14,
            method=method,
            options={'maxiter': 400}
        )

        end = time.time()
        ik_times.append(end - start)

        if not prediction_affine.success:
            failed_cases.append(i)

        predictions_affine.append(prediction_affine.x)

    return predictions_affine, ik_times, failed_cases


# =====================================================
# 5. Función principal init()
# =====================================================

def init(method, model):
    # ========================
    # Generar configuraciones articulares aleatorias
    # ========================
    theta_ranges = [
        (-np.pi, np.pi),   # θ1
        (-np.pi, np.pi),   # θ2
        (-np.pi, np.pi),   # θ3
        (-0.5,0.5),       # r4 (prismático)
        (-0.5,0.5)        # r5 (prismático)
    ]

    can_puntos = 1000  # ← actualizado
    thetas = np.zeros((can_puntos, 5))
    for i in range(5):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)

    # Calcular posiciones cartesianas mediante MGD
    values = []
    for i in range(can_puntos):
        values.append(MGD(thetas[i,0], thetas[i,1], thetas[i,2], thetas[i,3], thetas[i,4]))
    values = np.array(values)  # (N, 6)

    # ========================
    # Predicción con el modelo MDN
    # ========================
    entradas = values.copy()
    entradas_tensor = torch.tensor(entradas, dtype=torch.float64)

    model.eval()
    model = model.double()

    start_mdn = time.time()
    with torch.no_grad():
        pi, mu, sigma = model(entradas_tensor)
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
    # Calcular errores cartesianos y tiempo total
    # ========================
    errors = []
    total_times = []

    for i in range(can_puntos):
        prediction_cart = MGD(
            predictions_affine[i][0],
            predictions_affine[i][1],
            predictions_affine[i][2],
            predictions_affine[i][3],
            predictions_affine[i][4]
        )
        pow_error = np.sum((values[i][:3] - np.array(prediction_cart[:3]))**2)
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
    # Resultados y gráfica de errores
    # ========================
    print(f"Porcentaje de válidos: {len(valid_errors) / len(errors):.2%}")
    print(f"Tiempo promedio MDN por muestra: {tiempo_promedio_mdn*1000:.4f} ms")
    print(f"Tiempo promedio total por muestra: {np.mean(valid_times)*1000:.4f} ms")

    plt.figure(figsize=(8,5))
    plt.plot(valid_errors)
    plt.title(f'Error IA: {method}')
    plt.xlabel('Número de muestras válidas')
    plt.ylabel('Error [m]')
    plt.grid(True)
    plt.show()

    # ========================
    # Gráfica de tiempos totales
    # ========================
    plt.figure(figsize=(10,5))
    plt.plot(total_times, label="Tiempo total por muestra", color='orange')
    plt.xlabel("Índice de muestra")
    plt.ylabel("Tiempo [s]")
    plt.title("Tiempo total de obtención de la solución (MDN + optimización)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ========================
    # Guardar resultados en .mat
    # ========================
    os.makedirs("data_probe/endo", exist_ok=True)
    filename = f"data_probe/endo/resultados_IK_ENDO_IA_High_precise400.mat"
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
# 6. Ejecución principal
# =====================================================

if __name__ == "__main__":
    modelo = MDN(input_dim=6, output_dim=5, num_mixtures=5)
    modelo.load_state_dict(torch.load("mdn_model_UNDO.pth", map_location='cpu'))
    list_methods = ["Nelder-Mead"]
    init(list_methods[0], modelo)
