import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch
import torch.nn as nn
import torch.nn.functional as F
from mdn_precise_train import MDN

def MGD(t1, t2, t3, t4, t5, t6):
    d3 = 0.45
    r4 = 0.4

    # Calcular componentes de la matriz de rotación ---------------------HAY QUE REVIAR----------------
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


    # Crear la matriz de rotación
    rotation_matrix = np.array([[sx, nx, ax],
                                [sy, ny, ay],
                                [sz, nz, az]])

    # Convertir la matriz de rotación a ángulos de Euler
    eulerAngles = R.from_matrix(rotation_matrix).as_euler('ZYX')

    # Crear el vector de salida con las coordenadas y ángulos de Euler
    return [px, py, pz]

def optimization_function (valores_articulares, posicion_objetivo):
    posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                                valores_articulares[2], 0, 0, 0)

    error = np.sqrt(np.sum((posicion_actual-posicion_objetivo)**2))
    return error

def affine (predictions, values, cant_puntos, method):
    predictions_affine = []
    # afinar la predicción
    for i in range(cant_puntos):
        posicion_objetivo = values[i,0:3]
        prediction_affine = minimize(optimization_function,
                                    predictions[i],
                                    args=(posicion_objetivo.numpy(),),
                                    tol=1e-16,
                                    method=method)


        predictions_affine.append(prediction_affine.x)

    return predictions_affine



def init(method, model):

    # Predicción de nuevos datos

    range_px = [0.1, 0.3]
    range_py = [0.1, 0.3]
    range_pz = [0.2, 0.3]

    can_puntos = 200
    values = [np.random.uniform(range_px[0], range_px[1], can_puntos),np.random.uniform(range_py[0], range_py[1], can_puntos),
            np.random.uniform(range_pz[0], range_pz[1], can_puntos)]

    values = np.transpose(values)
    values = torch.tensor(values, dtype=torch.float64)
    # ========================
    # Predicción con el modelo MDN
    # ========================
    model.eval()
    model = model.double()
    predictions = []

    with torch.no_grad():
        pi, mu, sigma = model(values)  # entradas_tensor debe tener shape (200, 6)

        for i in range(can_puntos):
            # Índice del modo más probable
            top_pi_index = torch.argmax(pi[i])  # scalar

            # Extraer la media correspondiente al modo más probable
            pred = mu[i, top_pi_index]  # shape: (output_dim,)

            predictions.append(pred.numpy())

    predictions = np.array(predictions)
    predictions_affine= affine(predictions, values, can_puntos, method)

    # # Comrpare outputs
    mses = []
    for i in range(can_puntos):
        pow_error = 0
        prediction_cart = MGD(predictions_affine[i][0], predictions_affine[i][1], predictions_affine[i][2], 0, 0, 0)
        for j in range(3):
            pow_error = pow_error + (values[i][j] - prediction_cart[j])**2
        mses.append(np.sqrt(pow_error))


    Q1 = np.percentile(mses, 25)
    Q3 = np.percentile(mses, 75)
    IQR = Q3 - Q1
    umbral = 1.5 * IQR  # Puedes ajustar este valor

    msess = [valor for valor in mses if Q1 - umbral <= valor <= Q3 + umbral]
    print(len(msess)/len(mses))
    plt.plot(msess)
    plt.title(f'Error IA: {method}')
    plt.xlabel('Número de muestras')
    plt.ylabel('Metros')
    plt.grid(True)
    plt.show()


list_methods = ["Nelder-Mead"]
modelo = MDN(input_dim=3, output_dim=3, num_mixtures=3)
modelo.load_state_dict(torch.load("final_mdn_model_puma.pth"))
for method in list_methods:
    init(method, modelo)
