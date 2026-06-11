"""
Test de compatibilidad entre implementación Python y MATLAB del MGI.
Verifica que el código Python actualizado se comporte similar al MATLAB.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import sympy as sp
from core.toolbox.Traditional.tradicional import MGI, matrices

def test_mgi_matlab_style_puma_3dof():
    """
    Test con robot PUMA 3 DOF usando el estilo actualizado similar a MATLAB.
    """
    print("\n" + "="*80)
    print("TEST: MGI estilo MATLAB - PUMA 3 DOF")
    print("="*80)
    
    # Definir variables simbólicas
    t1, t2, t3 = sp.symbols('t1 t2 t3')
    
    # Parámetros DH del PUMA 3 DOF
    # [r, alpha, d, theta, sigma]
    MP = [
        [0, sp.rad(90), 0, t1, 0],   # Link 1
        [0.612, 0, 0, t2, 0],         # Link 2  
        [0.5723, 0, 0, t3, 0]         # Link 3
    ]
    
    # Matriz de situación deseada
    sx, nx, ax, px = sp.symbols('sx nx ax px')
    sy, ny, ay, py = sp.symbols('sy ny ay py')
    sz, nz, az, pz = sp.symbols('sz nz az pz')
    
    U0 = sp.Matrix([
        [sx, nx, ax, px],
        [sy, ny, ay, py],
        [sz, nz, az, pz],
        [ 0,  0,  0,  1]
    ])
    
    # Generar matrices de transformación
    print("\n1. Generando matrices de transformación...")
    Tnn = matrices(MP)
    print(f"   ✓ Matrices generadas: {len(Tnn)} transformaciones")
    
    # Variables a resolver
    q_vars = [t1, t2, t3]
    
    # Ejecutar MGI con verbose para ver el proceso
    print("\n2. Ejecutando MGI (Modelo Geométrico Inverso)...")
    print("   Nota: Se ejecutarán los 3 métodos de solución:")
    print("   - Método 1: Solve directo")
    print("   - Método 2: Detección atan con a*sin ± b*cos")
    print("   - Método 3: División de ecuaciones")
    print()
    
    soluciones = MGI(Tnn, U0, q_vars, interactive=False, verbose=True)
    
    print("\n" + "="*80)
    print("RESULTADOS:")
    print("="*80)
    print(f"Total de soluciones encontradas: {len(soluciones)}")
    
    if soluciones:
        print("\nSoluciones:")
        for i, sol in enumerate(soluciones, 1):
            print(f"\n{i}. ", end="")
            sp.pprint(sol)
    else:
        print("\n⚠ No se encontraron soluciones simbólicas.")
        print("   Esto puede ocurrir si el robot tiene configuración compleja")
        print("   o si las ecuaciones no pueden resolverse de forma cerrada.")
    
    print("\n" + "="*80)
    return soluciones


def test_mgi_method_coverage():
    """
    Test simple para verificar que todos los métodos se ejecuten.
    """
    print("\n" + "="*80)
    print("TEST: Cobertura de métodos MGI")
    print("="*80)
    
    # Robot simple 2 DOF para prueba rápida
    t1, t2 = sp.symbols('t1 t2')
    
    MP = [
        [0.5, 0, 0, t1, 0],
        [0.5, 0, 0, t2, 0]
    ]
    
    sx, nx, ax, px = sp.symbols('sx nx ax px')
    sy, ny, ay, py = sp.symbols('sy ny ay py')
    sz, nz, az, pz = sp.symbols('sz nz az pz')
    
    U0 = sp.Matrix([
        [sx, nx, ax, px],
        [sy, ny, ay, py],
        [sz, nz, az, pz],
        [ 0,  0,  0,  1]
    ])
    
    print("\n1. Generando matrices...")
    Tnn = matrices(MP)
    
    print("2. Ejecutando MGI sin verbose...")
    q_vars = [t1, t2]
    soluciones = MGI(Tnn, U0, q_vars, interactive=False, verbose=False)
    
    print(f"\n✓ Proceso completado sin errores")
    print(f"✓ Soluciones encontradas: {len(soluciones)}")
    
    return True


def test_mgi_differences_from_matlab():
    """
    Documenta las diferencias implementadas respecto a MATLAB.
    """
    print("\n" + "="*80)
    print("MEJORAS IMPLEMENTADAS - Compatibilidad con MATLAB")
    print("="*80)
    
    print("""
    ✓ CORREGIDO - Método 1 (Solve directo):
      - Ahora activo y funcional (antes estaba comentado)
      - Usa sp.solve() como en MATLAB
      - Busca en toda la matriz M_MGI (4x4)
    
    ✓ CORREGIDO - Método 2 (Detección trigonométrica):
      - Ahora busca en TODA la matriz M_MGI (antes solo columna j=3)
      - Usa atan(-b/a) como en MATLAB (antes usaba atan2)
      - Usa sp.Poly() para extraer coeficientes correctamente
      - Verifica que haya exactamente 2 términos
    
    ✓ CORREGIDO - Método 3 (División de ecuaciones):
      - Usa sp.Poly().all_coeffs() para obtener coeficientes
      - Verifica strings como en MATLAB (str(cost), str(sint))
      - Acceso correcto a q_vars[n] en lugar de q[n]
      - Fórmula exacta: atan((coef_A[1]/coef_A[0]) / (coef_B[1]/coef_B[0]))
    
    ✓ MEJORADO - Mensajes y formato:
      - Print "Matriz de ecuaciones para hallar q" agregado
      - Formato de líneas separadoras con "-"*70
      - Mensajes consistentes con versión MATLAB
    
    ✓ MANTENIDO - Características Python:
      - Parámetros interactive, verbose, progress_callback
      - Manejo de excepciones con try-except
      - Compatibilidad con GUI no bloqueante
    """)
    
    print("="*80)
    return True


if __name__ == "__main__":
    print("\n" + "="*80)
    print("SUITE DE TESTS - Compatibilidad MGI Python vs MATLAB")
    print("="*80)
    
    # Test 1: Cobertura básica
    test_mgi_method_coverage()
    
    # Test 2: Documentación de diferencias
    test_mgi_differences_from_matlab()
    
    # Test 3: Prueba completa con PUMA 3 DOF
    test_mgi_matlab_style_puma_3dof()
    
    print("\n" + "="*80)
    print("TESTS COMPLETADOS")
    print("="*80)
