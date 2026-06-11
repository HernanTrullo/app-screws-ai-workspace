from core.toolbox.Traditional.tradicional import modelo_geometrico_inverso as MGI
from core.toolbox.Traditional.tradicional import matrices, MGI as MGI_function
from controller.controller_screws import build_dh_array
import sympy as sp
import numpy as np


def evaluate_symbolic_solutions(solutions, pose_values):
    """
    Evalúa soluciones simbólicas con valores numéricos de pose.
    
    Args:
        solutions: Lista de ecuaciones simbólicas [Eq(t1, expr), ...]
        pose_values: Dict con valores de pose {px: 0.5, py: 0.3, pz: 0.2, ...}
    
    Returns:
        q_values: Dict con valores articulares {t1: valor, t2: valor, ...}
        success: True si todas las evaluaciones fueron exitosas
    """
    q_values = {}
    all_success = True
    
    for sol in solutions:
        var = sol.lhs  # Variable articular (t1, t2, etc.)
        expr = sol.rhs  # Expresión simbólica
        
        try:
            # Sustituir valores de pose y evaluar numéricamente
            valor = float(expr.subs(pose_values).evalf())
            q_values[str(var)] = valor
        except Exception as e:
            q_values[str(var)] = None
            all_success = False
            print(f"Error evaluando {var}: {e}")
    
    return q_values, all_success


def calculate_ik_tradicional(list_dh_parameter, pose_target=None, interactive=False, 
                             verbose=False, progress_callback=None):
    """
    Calcula la cinemática inversa usando el método tradicional (simbólico).
    
    Args:
        list_dh_parameter: Diccionario con parámetros DH
        pose_target: Dict con pose objetivo {px, py, pz, ...} (opcional)
        interactive: Si True, espera input() en cada iteración
        verbose: Si True, imprime información detallada
        progress_callback: Función para reportar progreso (opcional)
    
    Returns:
        Si pose_target es None: Lista de ecuaciones simbólicas
        Si pose_target es dado: Diccionario con valores articulares numéricos
    """
    dh_parameter, _, _ = build_dh_array(list_dh_parameter)
    
    # Declarar variables simbólicas
    t = sp.symbols('t1:7')
    r = sp.symbols('r1:7')
    D = sp.symbols('D1:7')
    R = sp.symbols('R1:7')
    vars_sym = list(t) + list(r) + list(D) + list(R)
    
    # Mapeo de nombres string a símbolos
    var_map = {f'th{i+1}': t[i] for i in range(6)}
    var_map.update({f't{i+1}': t[i] for i in range(6)})
    var_map.update({f'r{i+1}': r[i] for i in range(6)})
    var_map.update({f'D{i+1}': D[i] for i in range(6)})
    var_map.update({f'R{i+1}': R[i] for i in range(6)})
    
    # Convertir array DH al formato MP
    MP = []
    for row in dh_parameter:
        sigma = int(row[4])
        alpha = float(row[0])
        d = var_map.get(str(row[1]), float(row[1]) if str(row[1]) not in var_map else row[1])
        theta = var_map.get(str(row[2]), float(row[2]) if str(row[2]) not in var_map else row[2])
        r_val = var_map.get(str(row[3]), float(row[3]) if str(row[3]) not in var_map else row[3])
        MP.append([sigma, alpha, d, theta, r_val])
    
    # Generar matrices simbólicas
    if verbose:
        print("Generando matrices de transformación...")
    Tnn = matrices(MP)
    
    # Preparar matriz objetivo U0
    sx, nx, ax, px = sp.symbols('sx nx ax px')
    sy, ny, ay, py = sp.symbols('sy ny ay py')
    sz, nz, az, pz = sp.symbols('sz nz az pz')
    
    U0 = sp.Matrix([
        [sx, nx, ax, px],
        [sy, ny, ay, py],
        [sz, nz, az, pz],
        [0,  0,  0,  1]
    ])
    
    # Extraer variables articulares
    q_vars = []
    for row in MP:
        for val in row:
            if val in vars_sym and val not in q_vars:
                q_vars.append(val)
    
    # Ejecutar MGI
    if verbose:
        print(f"Resolviendo cinemática inversa para {len(q_vars)} variables...")
    
    soluciones = MGI_function(Tnn, U0, q_vars, interactive=interactive, 
                             verbose=verbose, progress_callback=progress_callback)
    
    # Si se proporciona pose objetivo, evaluar numéricamente
    if pose_target is not None:
        if verbose:
            print("Evaluando soluciones con pose objetivo...")
        
        # Crear diccionario de símbolos para sustitución
        pose_symbols = {
            px: pose_target.get('px', 0),
            py: pose_target.get('py', 0),
            pz: pose_target.get('pz', 0),
            sx: pose_target.get('sx', 1),
            sy: pose_target.get('sy', 0),
            sz: pose_target.get('sz', 0),
            nx: pose_target.get('nx', 0),
            ny: pose_target.get('ny', 1),
            nz: pose_target.get('nz', 0),
            ax: pose_target.get('ax', 0),
            ay: pose_target.get('ay', 0),
            az: pose_target.get('az', 1)
        }
        
        q_values, success = evaluate_symbolic_solutions(soluciones, pose_symbols)
        
        if success:
            return q_values
        else:
            return {"error": "No se pudieron evaluar todas las soluciones", 
                    "partial_results": q_values}
    
    # Si no hay pose objetivo, retornar ecuaciones simbólicas
    return soluciones


def calculate_ik_tradicional_old(list_dh_parameter):
    """Versión antigua mantenida por compatibilidad"""
    dh_parameter, _, _ = build_dh_array(list_dh_parameter)
    # Declarar variables simbólicas
    t1, t2, t3, t4, t5, t6 = sp.symbols('t1 t2 t3 t4 t5 t6')
    D3 = sp.Symbol('D3')
    R4 = sp.Symbol('R4')

    # Crear la matriz MP como lista de listas (equivalente a matriz de parámetros DH modificados)
    MP = [
        [0,   0,   0,   t1,  0],
        [0,  90,   0,   t2,  0],
        [0,   0,  D3,   t3,  0],
        [0, -90,   0,   t4, R4],
        [0,  90,   0,   t5,  0],
        [0, -90,   0,   t6,  0]
    ]
    # Ejecutar el modelo geométrico inverso
    print(MGI(MP))
    return None
    # Mostrar las soluciones encontradas
    for sol in soluciones:
        sp.pprint(sol)
        

    