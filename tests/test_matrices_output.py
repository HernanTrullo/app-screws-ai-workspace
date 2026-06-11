"""
Test para mostrar la salida de la función matrices() de tradicional.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import sympy as sp
from core.toolbox.Traditional.tradicional import matrices

def test_matrices_puma_3dof():
    t1, t2, t3 = sp.symbols('t1 t2 t3')
    # Parámetros DH del PUMA 3 DOF
    # [r, alpha, d, theta, sigma]
    MP = [
        [0, sp.rad(90), 0, t1, 0],
        [0.612, 0, 0, t2, 0],
        [0.5723, 0, 0, t3, 0]
    ]
    Tnn = matrices(MP)
    print("\n======= CLAVES DE Tnn =======")
    print(list(Tnn.keys()))
    print("\n======= MATRICES (join) =======")
    for k, v in Tnn.items():
        print(f"\n{k} =\n{sp.simplify(v)}\n")

if __name__ == "__main__":
    test_matrices_puma_3dof()
