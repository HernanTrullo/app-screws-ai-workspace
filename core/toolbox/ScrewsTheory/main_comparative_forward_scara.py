from scr.forward_kinematic import ForwardKinematicsPOE, ForwardKinematicDHParameter, extract_twist_parameters
import numpy as np
from scr.utlis import joint2twist

num_articulaciones = 4
D2 = 0.6
D3 = 0.4
Mag = np.zeros(num_articulaciones)
for i in range(1, num_articulaciones):
    Mag[i-1] = np.pi/4
Mag[3] = 0.1 #metros

print("Magnitudes (Theta):", np.round(Mag, 2))

dh_parameters = np.array([
    np.array([0, 0, Mag[0], 0, 0]),
    np.array([0, D2, Mag[1], 0, 0]),
    np.array([0, D3, Mag[2], 0, 0]),
    np.array([0, 0, 0, Mag[3], 1])
])
dh_parameters_init = np.array([
    np.array([0, 0, 0, 0, 0]),
    np.array([0, D2, 0, 0, 0]),
    np.array([0, D3, 0, 0, 0]),
    np.array([0, 0, 0, 0, 1])
])

## Cinemática directa con Dh parametros
forwardDh = ForwardKinematicDHParameter(dh_parameters)
print(np.round(forwardDh, 4))

## Cinematica directa con Screw Theory
Point, Axis, Joint = extract_twist_parameters(np.array(dh_parameters), dh_parameters_init)

# Calculate Pose initial
Hst0 = ForwardKinematicDHParameter(dh_parameters_init)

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







