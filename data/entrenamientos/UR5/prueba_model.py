import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from train_net_probabilistic import MDN

from scipy.io import savemat
import time
import os



def MGD(t1, t2, t3, t4, t5, t6):
    # Parámetros del robot
    D3 = 0.425
    D4 = 0.39225
    R2 = 0.08920
    R3 = 0.11
    R4 = 0.09475
    R5 = 0.08250

    # Cálculo de senos y cosenos
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)
    S234, C234 = np.cos(t2 + t3 + t4), np.sin(t2 + t3 + t4)

    # Cálculo de la posición
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))

    # Cálculo de la matriz de rotación
    sx = - S6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) - C6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)))
    sy = C6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5) - S6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3))
    sz = C5 * C6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3)) - S6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))
    nx = S6 * (S1 * S5 - C5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2))) - C6 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3))
    ny = -C6 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - S6 * (C5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) + C1 * S5)
    nz = -C6 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2)) - C5 * S6 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))
    ax = S5 * (C4 * (C1 * C2 * C3 - C1 * S2 * S3) - S4 * (C1 * C2 * S3 + C1 * C3 * S2)) + C5 * S1
    ay = S5 * (C4 * (C2 * C3 * S1 - S1 * S2 * S3) - S4 * (C2 * S1 * S3 + C3 * S1 * S2)) - C1 * C5
    az = S5 * (C4 * (C2 * S3 + C3 * S2) - S4 * (S2 * S3 - C2 * C3))

    rotm = np.array([[sx, nx, ax],
                    [sy, ny, ay],
                    [sz, nz, az]])

    # Conversión de matriz de rotación a ángulos de Euler (ZYX)
    euler = R.from_matrix(rotm).as_euler('zyx', degrees=False)
    rx, ry, rz = euler

    # Salida
    salida = [Px, Py, Pz, rx, ry, rz]
    return salida


# Importa aquí tu clase MDN (debe estar disponible en el mismo directorio)
# from final_train_mdn_... import MDN
# Asumimos que la clase MDN ya está definida/importada en tu entorno.

# ---------------------------------------------------------------------
# Configuración: ruta del modelo y parámetros
# ---------------------------------------------------------------------
MODEL_PATH = "mdn_model_UR5_v2_optimized.pth"  # ajusta si hace falta
OUTPUT_MAT_DIR = "data_probe/ur5"
os.makedirs(OUTPUT_MAT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Comprueba que exista la función MGD en el entorno; si no, falla rápido.
# ---------------------------------------------------------------------
try:
    MGD  # noqa: F821
except NameError:
    raise RuntimeError(
        "La función MGD(...) no está definida en el entorno. "
        "Define/importa la función MGD que calcule [px,py,pz] a partir de 6 ángulos antes de ejecutar este script."
    )

# ---------------------------------------------------------------------
# 1) Función de optimización (ahora sobre 4 variables tal como definiste)
# ---------------------------------------------------------------------
def optimization_function(valores_articulares, posicion_objetivo):
    """
    valores_articulares: array-like con 4 elementos (t1,t2,t3,t4)
    posicion_objetivo: array-like con 3 elementos (px,py,pz)
    """
    # Construimos la posición actual usando MGD (los últimos 2 ángulos fijados a 0)
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                         valores_articulares[2], valores_articulares[3], 0, 0)
    error = np.sqrt(np.sum((np.array(posicion_actual)[0:3] - np.array(posicion_objetivo)) ** 2))
    return error

# ---------------------------------------------------------------------
# 2) Affine (afinamiento / optimización por muestra) — ahora con tiempos, bounds y tracking
# ---------------------------------------------------------------------
def affine(predictions, values, method, bounds=None, tol=1e-10, options=None):
    """
    predictions: (N,4) predicciones iniciales (t1..t4)
    values: (N,3) posiciones objetivo
    method: str, método de scipy.optimize.minimize
    bounds: list of (low, high) tuples or None
    tol: tolerancia para minimize
    options: dict adicional para minimize
    """
    n = predictions.shape[0]
    predictions_affine = np.zeros_like(predictions)
    ik_times = np.zeros(n)
    failed_cases = []

    for i in range(n):
        posicion_objetivo = values[i, 0:3]

        start = time.perf_counter()
        res = minimize(
            optimization_function,
            predictions[i],
            args=(posicion_objetivo,),
            method=method,
            bounds=bounds,
            tol=tol
        )
        end = time.perf_counter()

        ik_times[i] = end - start

        if not res.success:
            failed_cases.append({
                'index': i,
                'message': res.message,
                'fun': res.fun
            })

        # si res.x no tiene shape (4,), lo forzamos
        predictions_affine[i, :] = np.asarray(res.x).ravel()[:predictions.shape[1]]

    return predictions_affine, ik_times, failed_cases

# ---------------------------------------------------------------------
# 3) Función principal que genera trayectorias, ejecuta MDN, afina y evalúa
# ---------------------------------------------------------------------
def init(method, model, device='cpu'):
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
    values = np.array(values)

    # 3.3 Preparar modelo y dispositivo
    model = model.to(device)
    model.eval()
    
    # Convertir a float64 para máxima precisión (crítico para errores < 1e-15 m)
    model = model.double()

    entradas_tensor = torch.tensor(values, dtype=torch.float64, device=device)

    # 3.4 Inference MDN (medición de tiempo)
    start_mdn = time.perf_counter()
    with torch.no_grad():
        pi, mu, sigma = model(entradas_tensor)
    end_mdn = time.perf_counter()
    tiempo_total_mdn = end_mdn - start_mdn
    tiempo_promedio_mdn = tiempo_total_mdn / can_puntos

    # 3.5 Extraer la predicción (seleccionando la mezcla más probable)
    # asumo que mu tiene shape (N, num_mixtures, output_dim) o (N, num_mixtures*output_dim)
    # Hecho tal y como usabas: mu[i, top_pi_index] -> asumimos (N, M, D)
    if mu.dim() == 3:
        N, M, D = mu.shape
        predictions = np.zeros((N, D), dtype=np.float64)
        pi_cpu = pi.cpu().numpy()
        mu_cpu = mu.cpu().numpy()
        for i in range(N):
            top_pi_index = int(np.argmax(pi_cpu[i]))
            predictions[i, :] = mu_cpu[i, top_pi_index]
    else:
        # si mu viene aplanado, intentamos reconfigurar: (N, M*D)
        mu_cpu = mu.cpu().numpy()
        pi_cpu = pi.cpu().numpy()
        N, K = mu_cpu.shape
        # infer D como output_dim (si tienes acceso al modelo, preferible usar model.output_dim)
        # en tu caso output_dim = 4 (t1..t4)
        D = 4
        M = K // D
        mu_cpu = mu_cpu.reshape(N, M, D)
        predictions = np.zeros((N, D), dtype=np.float64)
        for i in range(N):
            top_pi_index = int(np.argmax(pi_cpu[i]))
            predictions[i, :] = mu_cpu[i, top_pi_index]

    # 3.6 Afinamiento con optimización (affine)
    # Opcional: definir bounds de las articulaciones (por ejemplo, [-pi, pi] para cada una)
    joint_bounds = [(-np.pi, np.pi)] * predictions.shape[1]  # ajustar si tus límites son distintos
    predictions_affine, ik_times, failed_cases = affine(predictions, values, method, bounds=joint_bounds, tol=1e-12, options={'maxiter':200})

    # 3.7 Cálculo de errores y tiempos totales
    errors = np.zeros(can_puntos, dtype=np.float64)
    total_times = np.zeros(can_puntos, dtype=np.float64)

    for i in range(can_puntos):
        pred_cart = MGD(predictions_affine[i][0], predictions_affine[i][1], predictions_affine[i][2], predictions_affine[i][3], 0, 0)
        errors[i] = np.linalg.norm(values[i][:3] - np.array(pred_cart)[0:3])
        total_times[i] = tiempo_promedio_mdn + ik_times[i]

    # 3.8 Filtrado de outliers (IQR)
    Q1, Q3 = np.percentile(errors, [25, 75])
    IQR = Q3 - Q1
    umbral = 1.5 * IQR
    valid_mask = (errors >= Q1 - umbral) & (errors <= Q3 + umbral)
    valid_errors = errors[valid_mask]
    valid_times = total_times[valid_mask]

    # 3.9 Resultados, métricas y gráficos
    porcentaje_validos = valid_errors.size / errors.size
    print(f"Porcentaje de válidos: {porcentaje_validos:.2%}")
    print(f"Tiempo total MDN inf (s): {tiempo_total_mdn:.6f} s")
    print(f"Tiempo promedio MDN por muestra (ms): {tiempo_promedio_mdn*1000:.6f} ms")
    print(f"Tiempo promedio total por muestra (MDN+IK) (ms): {np.mean(valid_times)*1000:.6f} ms")
    print(f"Número de casos fallidos en optimización: {len(failed_cases)}")

    # Error individual (log scale)
    plt.figure(figsize=(8,5))
    plt.plot(np.arange(len(errors)), errors, marker='.', linestyle='', markersize=3, label='Errores individuales')
    plt.yscale('log')
    plt.title(f'Error IA: {method}')
    plt.xlabel('Índice de muestra')
    plt.ylabel('Error [m] (escala log)')
    plt.grid(True)
    plt.legend()
    plt.show()

    # Tiempos IK por muestra
    plt.figure(figsize=(10,5))
    plt.plot(ik_times, label="Tiempo IK por muestra (s)")
    plt.plot(total_times, label="Tiempo total (MDN+IK) por muestra (s)", alpha=0.7)
    plt.xlabel("Índice de muestra")
    plt.ylabel("Tiempo [s]")
    plt.title("Tiempos de resolución")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 3.10 Guardado de resultados

    filename = os.path.join(OUTPUT_MAT_DIR, f"resultados.mat")
    data_to_save = {
        "values": values,
        "predictions_initial": predictions,
        "predictions_affine": predictions_affine,
        "errors": errors,
        "valid_errors": valid_errors,
        "ik_times": ik_times,
        "total_times": total_times,
        "valid_times": valid_times,
        "failed_cases": failed_cases,
        "num_samples": can_puntos,
        "mdn_total_time_s": tiempo_total_mdn,
        "mdn_time_per_sample_s": tiempo_promedio_mdn,
        "method": method
    }
    savemat(filename, data_to_save)
    print(f"✅ Resultados guardados en: {filename}")

# ---------------------------------------------------------------------
# 4) Ejecución principal
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Carga del modelo (ajusta la construcción de MDN si tu constructor difiere)
    modelo = MDN(input_dim=6, output_dim=4, num_mixtures=6)  # ajusta si tu MDN difiere
    modelo.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))

    list_methods = ["Nelder-Mead"]  # puedes añadir otros métodos
    for method in list_methods:
        init(method, modelo, device=device)
