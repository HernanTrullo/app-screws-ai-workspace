from scr.forward_kinematic import ForwardKinematicsPOE
import numpy as np
from scr.utlis import joint2twist

Mag = np.zeros(7)
for i in range(1, 8):
    Mag[i-1] = np.pi / (2 + (i / 10))
print(Mag)
print("Magnitudes (Theta):", np.round(Mag, 4))

    # Características mecánicas del robot
po = np.array([0, 0, 0])
pk = np.array([0, 0, 0.36])
pr = np.array([0, 0, 0.78])
pf = np.array([0, 0, 1.18])
pp = np.array([0.2, 0, 1.18])

    # Ejes y puntos de paso
AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])

Point = np.column_stack((po, pk, po, pr, po, pf, pf))
Axis = np.column_stack((AxisZ, AxisY, AxisZ, -AxisY, AxisZ, -AxisY, AxisX))

    # Joints tipo 'rot', pero en este caso lo ponemos fijo ya que todas son rotacionales
Joint = ['rot'] * 7

# Calcular los twists
Twist = np.zeros((6, 7))
for i in range(7):
    Twist[:, i] = joint2twist(Axis[:, i], Point[:, i], Joint[i])

# Configuración inicial del TCP (Herramienta)
Hst0 = np.eye(4)
Hst0[0:3, 3] = pp

# STEP1: Aplicar cinemática directa
TwMag = np.vstack((Twist, Mag))  # (7x7)
HstR = ForwardKinematicsPOE(TwMag)

# Pose final del TCP respecto al sistema estacionario
noap = HstR @ Hst0


print("Matriz noap (Base -> TCP): ")
print(np.round(noap, 4))