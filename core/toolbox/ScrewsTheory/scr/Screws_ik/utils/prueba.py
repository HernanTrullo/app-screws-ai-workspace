import numpy as np
import matplotlib.pyplot as plt

# Definimos los vectores
omega = np.array([0, 0, 1])  # eje de rotación
r = np.array([0, 0, 0])      # punto sobre el eje
p = np.array([1, 0, 0])      # punto inicial
k = np.array([0, 1, 0])      # punto destino

# Paso 1: diferencias
u = p - r
v = k - r

# Paso 2: proyecciones ortogonales
u_p = u - omega * np.dot(omega, u)
v_p = v - omega * np.dot(omega, v)

# Paso 3: ángulo
seno = np.dot(omega, np.cross(u_p, v_p))
coseno = np.dot(u_p, v_p)
theta = np.arctan2(seno, coseno)
theta_deg = np.degrees(theta)

print(f"Ángulo θ = {theta:.4f} rad ({theta_deg:.2f}°)")

# Visualización
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.quiver(*r, *u_p, color='blue', label='u_p')
ax.quiver(*r, *v_p, color='green', label='v_p')
ax.quiver(*r, *omega, color='red', label='ω (eje)')
ax.set_xlim([-1, 1])
ax.set_ylim([-1, 1])
ax.set_zlim([-1, 1])
ax.set_title(f'Rotación θ = {theta_deg:.1f}° alrededor de ω')
ax.legend()
plt.show()
