import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.io import savemat
import torch
import os
import time
from datetime import datetime
from mdn_precise_train import MDN

# =====================================================
# 1. Cinemática directa (solo 3 articulaciones)
# =====================================================
def MGD(t1, t2, t3, t4=0, t5=0, t6=0):
    """
    Modelo simplificado del PUMA (solo las 3 primeras articulaciones)
    Retorna la posición cartesiana [px, py, pz].
    """
    d3 = 0.45
    r4 = 0.4

    px = np.cos(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    py = np.sin(t1) * ((-np.sin(t2 + t3) * r4) + (np.cos(t2) * d3))
    pz = np.cos(t2 + t3) * r4 + np.sin(t2) * d3

    return [px, py, pz]


# =====================================================
# 2. Función de optimización
# =====================================================
def optimization_function(valores_articulares, posicion_objetivo):
    """
    Minimiza el error entre la posición obtenida y la deseada.
    """
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1], valores_articulares[2])
    error = np.sqrt(np.sum((np.array(posicion_actual) - posicion_objetivo)**2))
    return error


# =====================================================
# 3. Función affine (ajuste fino)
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
            method=method,
            options={'maxiter': 400}
        )

        end = time.time()
        ik_times.append(end - start)

        if not result.success:
            failed_cases.append(i)

        predictions_affine.append(result.x)

    return np.array(predictions_affine), np.array(ik_times), failed_cases


# =====================================================
# 4. Función principal init()
# =====================================================
def init(method, model):
    print(f"\n=== Método de optimización: {method} ===")

    # ========================
    # Generar 1000 configuraciones articulares aleatorias
    # ========================
    theta_ranges = [
        (-np.pi, np.pi),    # t1
        (-np.pi, np.pi),# t2
        (0, 0) # t3
    ]

    can_puntos = 1000
    thetas = np.zeros((can_puntos, 3))
    for i in range(3):
        thetas[:, i] = np.random.uniform(theta_ranges[i][0], theta_ranges[i][1], can_puntos)

    # ========================
    # Calcular posiciones cartesianas mediante MGD
    # ========================
    values = []
    for i in range(can_puntos):
        values.append(MGD(thetas[i, 0], thetas[i, 1], thetas[i, 2]))
    values = np.array(values)  # (1000, 3)

    # ========================
    # Predicción con el modelo MDN
    # ========================
    entradas_tensor = torch.tensor(values, dtype=torch.float64)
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
    # Calcular errores cartesianos
    # ========================
    errors = []
    total_times = []

    for i in range(can_puntos):
        cart_pred = MGD(predictions_affine[i][0], predictions_affine[i][1], predictions_affine[i][2])
        err = np.sqrt(np.sum((values[i] - np.array(cart_pred))**2))
        errors.append(err)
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
    print(f"Porcentaje de válidos: {len(valid_errors) / len(errors):.2%}")
    print(f"Tiempo promedio MDN por muestra: {tiempo_promedio_mdn*1000:.4f} ms")
    print(f"Tiempo promedio total por muestra: {np.mean(valid_times)*1000:.4f} ms")
    print(f"Casos fallidos: {len(failed_cases)}")

    plt.figure(figsize=(8,5))
    plt.plot(valid_errors)
    plt.title(f'Error IA PUMA (3 DOF) - {method}')
    plt.xlabel('Número de muestras válidas')
    plt.ylabel('Error [m]')
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(total_times, label="Tiempo total por muestra", color='orange')
    plt.xlabel("Índice de muestra")
    plt.ylabel("Tiempo [s]")
    plt.title("Tiempo total (MDN + optimización)")
    plt.legend()
    plt.grid(True)
    plt.show()

    # ========================
    # Guardar resultados .mat
    # ========================
    os.makedirs("data_probe/puma", exist_ok=True)
    filename = f"data_probe/puma/resultados_IK_PUMA_ECR_th3.mat"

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
    list_methods = ["Nelder-Mead"]
    modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
    modelo.load_state_dict(torch.load("final_mdn_model_puma.pth", map_location='cpu'))

    for method in list_methods:
        init(method, modelo)
