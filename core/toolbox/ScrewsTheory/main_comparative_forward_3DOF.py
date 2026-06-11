from scr.forward_kinematic import ForwardKinematicsPOE, ForwardKinematicDHParameter, detect_rotation_axis, detect_translation_axis
import numpy as np
from scr.utlis import joint2twist


num_articulaciones = 3
Mag = np.zeros(num_articulaciones)
R2 = 0.3
for i in range(1, num_articulaciones+1):
    Mag[i-1] = np.pi/4
    
print("Magnitudes (Theta):", np.round(Mag, 2))

dh_parameters = np.array([
    np.array([0, 0, Mag[0], 0, 0]),
    np.array([-np.pi/2, 0, 0, Mag[1], 1]),
    np.array([np.pi/2, 0, Mag[2], 0, 0])
])

## Cinemática directa con Dh parametros
forwardDh = ForwardKinematicDHParameter(dh_parameters)
print(np.round(forwardDh, 4))


## Cinematica directa con Screw Theory
# Configuración inicial del TCP (Herramienta)
cte_r = None
dh_parameters_init = dh_parameters.copy()
if cte_r:
    dh_parameters_init[:, 2] = 0
else:
    dh_parameters_init[:, [2,3]] = 0
Hst0 = ForwardKinematicDHParameter(dh_parameters_init)
print(np.round(Hst0, 4))
# Características mecánicas del robot (Aquí se aplica un algoritmo para poder transformar de dh a twist)
# Paso 1: Hallar los puntos cartesinos po, pf, pg ... 
q_points = []

for i in range(num_articulaciones):
    T_ = ForwardKinematicDHParameter(dh_parameters_init[0:i+1])
    q_points.append(T_[0:3, 3])
    
Point = np.column_stack(q_points)

# Paso 2: Hallar los ejes de giro o movimiento de cada articulacion
Axis = []
T_init = ForwardKinematicDHParameter(dh_parameters_init)       # Pose inicial
for i in range(num_articulaciones):
    gama_i = dh_parameters[i, 4]
    dh_param_move = dh_parameters_init.copy()
    if (gama_i==0): #rot
        
        dh_param_move[i, 2] = dh_parameters[i, 2] # El 2 es por valor de la columna (theta)
        T_ = ForwardKinematicDHParameter(dh_param_move)              # Pose de movimiento 
        T_dif = T_ - T_init
        axis, angle = detect_rotation_axis(T_dif[0:3, 0:3])
        Axis.append(axis)
    else: #tra
        dh_param_move[i, 3] = dh_parameters[i, 3]
        T_ = ForwardKinematicDHParameter(dh_param_move)              # Pose de movimiento 
        T_dif = T_ - T_init
        axis, tra = detect_translation_axis(T_dif[0:3, 3])
        Axis.append(axis)
Axis = np.column_stack(Axis)
# Joints tipo 'rot', pero en este caso lo ponemos fijo ya que todas son rotacionales
Joint = ["tra" if row[4] else "rot" for row in dh_parameters]

# Calcular los twists
Twist = np.zeros((6, num_articulaciones))
for i in range(num_articulaciones):
    Twist[:, i] = joint2twist(Axis[:, i], Point[:, i], Joint[i])


# STEP1: Aplicar cinemática directa
TwMag = np.vstack((Twist, Mag))
HstR = ForwardKinematicsPOE(TwMag)

# Pose final del TCP respecto al sistema estacionario
noap = HstR @ Hst0

print("Matriz noap (Base -> TCP): ")
print(np.round(noap, 4))







