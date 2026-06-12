import numpy as np
import sys
import os

# Agregar el directorio toolbox al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data.Screws_ik_version_final.toolbox.screws_code import tform2eul, geo_jacobian_s, joint2twist, forward_kinematics_poe, axis2skew
# ----------------------
# Datos del robot (posición de referencia)
# ----------------------
po = np.array([0, 0, 0])
pu = np.array([1088, 2500, 0])
pk = np.array([1.468, 2.500, 0])
pr = np.array([2.443, 2.500, 0])
pf = np.array([2.643, 1.613, 0])
pp = np.array([3.000, 1.613, 0])

AxisX = np.array([1, 0, 0])
AxisY = np.array([0, 1, 0])
AxisZ = np.array([0, 0, 1])

Point = np.column_stack([pu, pk, pr, pf, pf, pf])
Joint = ['tra', 'rot', 'rot', 'rot', 'rot', 'rot']
Axis = np.column_stack([AxisZ, -AxisZ, -AxisZ, -AxisY, -AxisZ, AxisX])

# ----------------------
# Twist de cada articulación
# ----------------------

# Inicializar el primer twist
Twist = joint2twist(Axis[:, 0], Point[:, 0], Joint[0])
n = len(Joint)
# Recorrer las demás articulaciones y acumular sus twists
for i in range(1, n):
    twist_i = joint2twist(Axis[:, i], Point[:, i], Joint[i])
    Twist = np.column_stack((Twist, twist_i)) 

# ----------------------
# Pose home de la herramienta (matriz homogénea)
# ----------------------
Hst0 = np.array([
    [0, 0, 1, 3],
    [-1, 0, 0, 1.6130],
    [0, -1, 0, 0],
    [0, 0, 0, 1]
])

# ----------------------
# Análisis de Manipulabilidad en 200 configuraciones
# ----------------------
num_samples = 200
np.random.seed(42)  # Para reproducibilidad

# Generar 200 configuraciones aleatorias en el rango [-pi/2, pi/2]
# Convertir a grados para trabajar consistentemente
theta_min = -90  # -pi/2 en grados
theta_max = 90   # pi/2 en grados

manipulabilities = []
configurations = []
det_values = []

print("Calculando manipulabilidad para 200 configuraciones...")
print("Rango: [-π/2, π/2] radianes = [-90°, 90°]")
print("="*60)

for i in range(num_samples):
    # Generar configuración aleatoria
    Theta = np.random.uniform(theta_min, theta_max, 6)
    configurations.append(Theta.copy())
    
    # Calcular cinemática directa
    TwMag = np.vstack([Twist, Theta * np.pi / 180])
    noap = forward_kinematics_poe(TwMag) @ Hst0
    
    # Calcular jacobiano geométrico espacial
    JstS = geo_jacobian_s(TwMag)
    
    # Calcular JJ^T
    JJT = JstS @ JstS.T
    
    # Determinante de JJ^T
    det_JJT = np.linalg.det(JJT)
    det_values.append(det_JJT)
    
    # Manipulabilidad: sqrt(det(JJ^T))
    manipulability = np.sqrt(np.abs(det_JJT))
    manipulabilities.append(manipulability)

# Convertir a arrays numpy para análisis
manipulabilities = np.array(manipulabilities)
configurations = np.array(configurations)
det_values = np.array(det_values)

# ----------------------
# Estadísticas
# ----------------------
print("\n" + "="*60)
print("ESTADÍSTICAS DE MANIPULABILIDAD")
print("="*60)
print(f"Número de configuraciones: {num_samples}")
print(f"\nManipulabilidad:")
print(f"  Mínima:  {np.min(manipulabilities):.6f}")
print(f"  Máxima:  {np.max(manipulabilities):.6f}")
print(f"  Media:   {np.mean(manipulabilities):.6f}")
print(f"  Mediana: {np.median(manipulabilities):.6f}")
print(f"  Desv.Est: {np.std(manipulabilities):.6f}")

print(f"\nDeterminante de JJ^T:")
print(f"  Mínimo: {np.min(det_values):.6e}")
print(f"  Máximo: {np.max(det_values):.6e}")
print(f"  Media:  {np.mean(det_values):.6e}")

# ----------------------
# Configuraciones extremas
# ----------------------
idx_min = np.argmin(manipulabilities)
idx_max = np.argmax(manipulabilities)

print(f"\n" + "="*60)
print("CONFIGURACIÓN CON MENOR MANIPULABILIDAD (peor postura)")
print("="*60)
print(f"Manipulabilidad: {manipulabilities[idx_min]:.6f}")
print(f"Ángulos (grados): {configurations[idx_min]}")
print(f"Ángulos (radianes): {configurations[idx_min] * np.pi / 180}")

print(f"\n" + "="*60)
print("CONFIGURACIÓN CON MAYOR MANIPULABILIDAD (mejor postura)")
print("="*60)
print(f"Manipulabilidad: {manipulabilities[idx_max]:.6f}")
print(f"Ángulos (grados): {configurations[idx_max]}")
print(f"Ángulos (radianes): {configurations[idx_max] * np.pi / 180}")

# ----------------------
# Histograma de valores
# ----------------------
print(f"\n" + "="*60)
print("DISTRIBUCIÓN DE MANIPULABILIDAD (histograma)")
print("="*60)

bins = 10
hist, bin_edges = np.histogram(manipulabilities, bins=bins)
for i in range(bins):
    bar = '█' * int(hist[i] / max(hist) * 40)
    print(f"{bin_edges[i]:.4f} - {bin_edges[i+1]:.4f}: {bar} ({hist[i]})")

print("="*60)
