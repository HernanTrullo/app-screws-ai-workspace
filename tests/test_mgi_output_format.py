"""
Test para verificar el formato de salida del MGI simplificado.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import sympy as sp
from core.toolbox.Traditional.tradicional import modelo_geometrico_inverso

def test_puma_3dof_simplified():
    """
    Test con PUMA 3 DOF mostrando soluciones simplificadas.
    """
    print("\n" + "="*70)
    print("TEST: PUMA 3 DOF - Soluciones Simplificadas")
    print("="*70)
    
    # Definir variables simbólicas
    t1, t2, t3 = sp.symbols('t1 t2 t3')
    
    # Parámetros DH del PUMA 3 DOF
    # [r, alpha, d, theta, sigma]
    MP = [
        [0, sp.rad(90), 0, t1, 0],   # Link 1
        [0.612, 0, 0, t2, 0],         # Link 2  
        [0.5723, 0, 0, t3, 0]         # Link 3
    ]
    
    print("\nEjecutando MGI con verbose=True...\n")
    soluciones = modelo_geometrico_inverso(MP)
    
    print("\n" + "="*70)
    print("FORMATO DE SALIDA COMPACTO:")
    print("="*70)
    
    # Agrupar por variable
    vars_dict = {}
    for sol in soluciones:
        var = sol.lhs
        if var not in vars_dict:
            vars_dict[var] = []
        vars_dict[var].append(sol.rhs)
    
    # Mostrar en formato t1 = expr, t2 = expr, t3 = expr
    for var in sorted(vars_dict.keys(), key=lambda x: str(x)):
        print(f"\n{var}:")
        for i, expr in enumerate(vars_dict[var], 1):
            print(f"  {var} = {expr}")
    
    print("\n" + "="*70)
    return soluciones


if __name__ == "__main__":
    test_puma_3dof_simplified()
