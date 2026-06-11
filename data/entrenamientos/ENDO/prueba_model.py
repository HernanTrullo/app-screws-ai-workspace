import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
from numpy import sin, cos, tan,sqrt, pi
from numpy import arctan2 as atan2
import torch.nn as nn
import torch.nn.functional as F

class MDN(nn.Module):
    def __init__(self, input_dim=6, output_dim=5, num_mixtures=5):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.num_mixtures = num_mixtures
        self.output_dim = output_dim

        self.pi = nn.Linear(128, num_mixtures)
        self.mu = nn.Linear(128, num_mixtures * output_dim)
        self.sigma = nn.Linear(128, num_mixtures * output_dim)

    def forward(self, x):
        h = self.hidden(x)
        pi = F.softmax(self.pi(h), dim=1)                      # (B, K)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)  # (B, K, D)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)  # (B, K, D)
        return pi, mu, sigma


def MGD(t1, t2, t3, r4, r5):
     # Expresiones limpias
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

    # Matriz de rotación: columnas s, n, a
    R = np.array([[sx, nx, ax],
                  [sy, ny, ay],
                  [sz, nz, az]])

    rotx = atan2(R[2,1], R[2,2])
    roty = atan2(-R[2,0], sqrt(R[2,1]**2 + R[2,2]**2))
    rotz = atan2(R[1,0], R[0,0])

    return [px, py, pz, rotx, roty, rotz]

def optimization_function (valores_articulares, posicion_objetivo):
     posicion_actual = MGD(valores_articulares[0], valores_articulares[1],
                                   valores_articulares[2], valores_articulares[3], valores_articulares[4])

     error = np.sqrt(np.sum((posicion_actual[0:3]-posicion_objetivo)**2))
     return error

def affine (predictions, values, cant_puntos, method):
     predictions_affine = []
     # afinar la predicción
     for i in range(cant_puntos):
          posicion_objetivo = values[i,0:3]
          prediction_affine = minimize(optimization_function,
                                        predictions[i],
                                        args=(posicion_objetivo,),
                                        tol=1e-12,
                                        method=method)


          predictions_affine.append(prediction_affine.x)

     return predictions_affine

def init(method, model):
    # ========================
    # Generar puntos aleatorios (x, y, z)
    # ========================
    range_px = [-0.1, 0.1]
    range_py = [-0.1, 0.1]
    range_pz = [0, 0.1]

    can_puntos = 200
    values = [np.random.uniform(range_px[0], range_px[1], can_puntos),
              np.random.uniform(range_py[0], range_py[1], can_puntos),
              np.random.uniform(range_pz[0], range_pz[1], can_puntos)]

    values = np.transpose(values)  # shape: (200, 3)

    # ========================
    # Construir entradas para el modelo (rellenar con ceros o datos constantes para rotX, rotY, rotZ si es necesario)
    # ========================
    rot = np.zeros((can_puntos, 3))  # rotX, rotY, rotZ (asumimos 0 si no hay rotaciones aleatorias)
    entradas = np.hstack((values, rot))  # shape: (200, 6)

    entradas_tensor = torch.tensor(entradas, dtype=torch.float64)

    # ========================
    # Predicción con el modelo MDN
    # ========================
    model.eval()
    model = model.double()
    predictions = []

    with torch.no_grad():
        pi, mu, sigma = model(entradas_tensor)  # entradas_tensor debe tener shape (200, 6)
        
        for i in range(can_puntos):
            # Índice del modo más probable
            top_pi_index = torch.argmax(pi[i])  # scalar
            
            # Extraer la media correspondiente al modo más probable
            pred = mu[i, top_pi_index]  # shape: (output_dim,)
            
            predictions.append(pred.numpy())

    predictions = np.array(predictions) 

    # ========================
    # Aplicar función affine (según tu lógica) para transformar predicciones
    # ========================
    predictions_affine = affine(predictions, values, can_puntos, method)

    # ========================
    # Comparar contra la MGD (error cartesiano)
    # ========================
    mses = []
    for i in range(can_puntos):
        pow_error = 0
        prediction_cart = MGD(predictions_affine[i][0], predictions_affine[i][1], predictions_affine[i][2], predictions_affine[i][3], predictions_affine[i][4])
        for j in range(3):
            pow_error += (values[i][j] - prediction_cart[j])**2
        mses.append(np.sqrt(pow_error))

    # ========================
    # Filtrar outliers y graficar
    # ========================
    Q1 = np.percentile(mses, 25)
    Q3 = np.percentile(mses, 75)
    IQR = Q3 - Q1
    umbral = 1.5 * IQR

    msess = [valor for valor in mses if Q1 - umbral <= valor <= Q3 + umbral]
    print(len(msess) / len(mses))
    
    plt.plot(msess)
    plt.title(f'Error IA: {method}')
    plt.xlabel('Número de muestras')
    plt.ylabel('Metros')
    plt.grid(True)
    plt.show()

modelo = MDN(input_dim=6, output_dim=5, num_mixtures=5)
modelo.load_state_dict(torch.load("mdn_model_UNDO.pth"))
list_methods = ["Nelder-Mead"]
init(list_methods[0], modelo)