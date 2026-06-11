import numpy as np
from robot_scara import mgd_scara


def test_mgd_scara():
    """
    Prueba de la función mgd_scara (Modelo Geométrico Directo del SCARA)
    """
    print("=" * 60)
    print("PRUEBA: Modelo Geométrico Directo SCARA")
    print("=" * 60)
    
    # Prueba 1: Configuración en cero
    print("\nPrueba 1: Configuración en cero (q1=0, q2=0, q3=0, q4=0)")
    q1, q2, q3, q4 = 0, 0, 0, 0
    resultado = mgd_scara(q1, q2, q3, q4)
    print(f"Articulaciones: q1={q1}, q2={q2}, q3={q3}, q4={q4}")
    print(f"Posición cartesiana: x={resultado[0]:.4f}, y={resultado[1]:.4f}, z={resultado[2]:.4f}")
    print(f"Resultado esperado: x=0.8000, y=0.0000, z=0.0000")
    
    # Prueba 2: Configuración con q1=π/2
    print("\nPrueba 2: Configuración con q1=π/2, q2=0, q3=0, q4=0.1")
    q1, q2, q3, q4 = np.pi/2, 0, 0, 0.1
    resultado = mgd_scara(q1, q2, q3, q4)
    print(f"Articulaciones: q1={q1:.4f}, q2={q2}, q3={q3}, q4={q4}")
    print(f"Posición cartesiana: x={resultado[0]:.4f}, y={resultado[1]:.4f}, z={resultado[2]:.4f}")
    
    # Prueba 3: Configuración con q1=π/4, q2=π/4
    print("\nPrueba 3: Configuración con q1=π/4, q2=π/4, q3=π/4, q4=0.2")
    q1, q2, q3, q4 = np.pi/4, np.pi/4, np.pi/4, 0.2
    resultado = mgd_scara(q1, q2, q3, q4)
    print(f"Articulaciones: q1={q1:.4f}, q2={q2:.4f}, q3={q3:.4f}, q4={q4}")
    print(f"Posición cartesiana: x={resultado[0]:.4f}, y={resultado[1]:.4f}, z={resultado[2]:.4f}")
    
    # Prueba 4: Configuración con valores negativos
    print("\nPrueba 4: Configuración con q1=-π/6, q2=π/3, q3=-π/4, q4=0.15")
    q1, q2, q3, q4 = -np.pi/6, np.pi/3, -np.pi/4, 0.15
    resultado = mgd_scara(q1, q2, q3, q4)
    print(f"Articulaciones: q1={q1:.4f}, q2={q2:.4f}, q3={q3:.4f}, q4={q4}")
    print(f"Posición cartesiana: x={resultado[0]:.4f}, y={resultado[1]:.4f}, z={resultado[2]:.4f}")
    
    # Prueba 5: Verificar que z siempre es igual a q4
    print("\nPrueba 5: Verificación de que z = q4 (articulación prismática)")
    q1, q2, q3, q4 = 0.5, 0.3, -0.2, 0.25
    resultado = mgd_scara(q1, q2, q3, q4)
    print(f"Articulaciones: q1={q1:.4f}, q2={q2:.4f}, q3={q3:.4f}, q4={q4}")
    print(f"Posición cartesiana: x={resultado[0]:.4f}, y={resultado[1]:.4f}, z={resultado[2]:.4f}")
    print(f"Verificación: z == q4 -> {np.isclose(resultado[2], q4)}")
    
    # Prueba 6: Múltiples configuraciones
    print("\nPrueba 6: Evaluación de múltiples configuraciones")
    configuraciones = [
        (0, 0, 0, 0),
        (np.pi/2, 0, 0, 0),
        (0, np.pi/2, 0, 0),
        (np.pi/4, np.pi/4, np.pi/4, 0.1),
        (-np.pi/4, -np.pi/4, -np.pi/4, 0.2)
    ]
    
    print(f"{'q1':>8} {'q2':>8} {'q3':>8} {'q4':>8} | {'x':>10} {'y':>10} {'z':>10}")
    print("-" * 70)
    for q1, q2, q3, q4 in configuraciones:
        resultado = mgd_scara(q1, q2, q3, q4)
        print(f"{q1:>8.4f} {q2:>8.4f} {q3:>8.4f} {q4:>8.4f} | {resultado[0]:>10.4f} {resultado[1]:>10.4f} {resultado[2]:>10.4f}")
    
    print("\n" + "=" * 60)
    print("PRUEBAS COMPLETADAS")
    print("=" * 60)


if __name__ == "__main__":
    test_mgd_scara()
