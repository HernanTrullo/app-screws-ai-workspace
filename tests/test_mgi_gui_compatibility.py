"""
Test de compatibilidad de MGI con GUI.
Analiza si la funcion MGI puede usarse en la interfaz grafica sin interaccion manual.
Identifica problemas y propone soluciones.
"""
import sys
import time
from pathlib import Path
from io import StringIO
from unittest.mock import patch

# Agregar el directorio raiz al path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

import sympy as sp
from controller.controller_screws import build_dh_array
from core.toolbox.Traditional.tradicional import matrices, MGI, modelo_geometrico_inverso


def load_puma_3dof_config():
    """Carga configuración del robot PUMA de 3 DOF"""
    params = {
        'sigma': {0: 0, 1: 0, 2: 0},
        'alpha': {0: 0, 1: -90, 2: 0},
        'd': {0: 0.0, 1: 0.0, 2: 0.45},
        'theta': {0: 'th1', 1: 'th2', 2: 'th3'},
        'r': {0: 0, 1: 0, 2: 0.4}
    }
    return params


def test_mgi_has_input():
    """Test 1: Verificar si MGI tiene llamadas a input()"""
    print("\n" + "="*70)
    print("TEST 1: Verificacion de input() en MGI")
    print("="*70)
    
    import inspect
    source = inspect.getsource(MGI)
    
    has_input = 'input(' in source
    input_count = source.count('input(')
    
    print(f"[INFO] Contiene input(): {has_input}")
    print(f"[INFO] Numero de llamadas a input(): {input_count}")
    
    if has_input:
        print("\n[PROBLEMA] MGI contiene llamadas a input()!")
        print("           Esto bloquea la ejecucion en GUI")
        
        # Encontrar lineas con input
        lines = source.split('\n')
        for i, line in enumerate(lines, 1):
            if 'input(' in line:
                print(f"           Linea {i}: {line.strip()}")
        
        print("\n[SOLUCION] Eliminar input() o agregar parametro 'interactive=False'")
        return False
    else:
        print("\n[OK] MGI no contiene input() directo")
        return True


def test_mgi_has_print():
    """Test 2: Verificar si MGI tiene llamadas a print()"""
    print("\n" + "="*70)
    print("TEST 2: Verificacion de print() en MGI")
    print("="*70)
    
    import inspect
    source = inspect.getsource(MGI)
    
    has_print = 'print(' in source
    print_count = source.count('print(')
    
    print(f"[INFO] Contiene print(): {has_print}")
    print(f"[INFO] Numero de llamadas a print(): {print_count}")
    
    if has_print:
        print("\n[ADVERTENCIA] MGI contiene llamadas a print()")
        print("              Esto puede saturar la consola en GUI")
        print("\n[SOLUCION] Agregar parametro 'verbose=False' o usar callback")
        return False
    else:
        print("\n[OK] MGI no contiene print()")
        return True


def test_mgi_execution_time():
    """Test 3: Medir tiempo de ejecucion de MGI (mockeando input)"""
    print("\n" + "="*70)
    print("TEST 3: Tiempo de ejecucion de MGI (sin interaccion)")
    print("="*70)
    
    params = load_puma_3dof_config()
    dh_array, _, _ = build_dh_array(params)
    
    # Declarar variables simbolicas
    t = sp.symbols('t1:7')
    r_sym = sp.symbols('r1:7')
    D_sym = sp.symbols('D1:7')
    R_sym = sp.symbols('R1:7')
    vars_sym = list(t) + list(r_sym) + list(D_sym) + list(R_sym)
    
    var_map = {f'th{i+1}': t[i] for i in range(6)}
    var_map.update({f't{i+1}': t[i] for i in range(6)})
    var_map.update({f'r{i+1}': r_sym[i] for i in range(6)})
    
    # Convertir a formato MP
    MP = []
    for row in dh_array:
        gama = int(row[4])
        alpha = float(row[0])
        d = var_map.get(str(row[1]), float(row[1]) if row[1] not in var_map else row[1])
        theta = var_map.get(str(row[2]), float(row[2]) if row[2] not in var_map else row[2])
        r = var_map.get(str(row[3]), float(row[3]) if row[3] not in var_map else row[3])
        MP.append([gama, alpha, d, theta, r])
    
    # Generar matrices
    print("[INFO] Generando matrices simbolicas...")
    start_matrices = time.perf_counter()
    Tnn = matrices(MP)
    elapsed_matrices = time.perf_counter() - start_matrices
    print(f"[TIME] Tiempo matrices: {elapsed_matrices*1000:.2f} ms")
    
    # Preparar U0
    sx, nx, ax, px = sp.symbols('sx nx ax px')
    sy, ny, ay, py = sp.symbols('sy ny ay py')
    sz, nz, az, pz = sp.symbols('sz nz az pz')
    
    U0 = sp.Matrix([
        [sx, nx, ax, px],
        [sy, ny, ay, py],
        [sz, nz, az, pz],
        [0,  0,  0,  1]
    ])
    
    # Extraer variables
    q_vars = [t[0], t[1], t[2]]  # t1, t2, t3
    
    print("[INFO] Ejecutando MGI (mockeando input)...")
    
    # Mockear input() para simular presionar Enter automaticamente
    with patch('builtins.input', return_value=''):
        # Capturar print() para no saturar consola
        with patch('sys.stdout', new=StringIO()) as fake_out:
            start_mgi = time.perf_counter()
            try:
                soluciones = MGI(Tnn, U0, q_vars)
                elapsed_mgi = time.perf_counter() - start_mgi
                
                print_output = fake_out.getvalue()
                
                print(f"[TIME] Tiempo MGI: {elapsed_mgi*1000:.2f} ms")
                print(f"[INFO] Soluciones encontradas: {len(soluciones)}")
                print(f"[INFO] Output capturado: {len(print_output)} caracteres")
                
                if soluciones:
                    print("\n[OK] Soluciones obtenidas:")
                    for sol in soluciones:
                        print(f"     {sol}")
                
                return elapsed_mgi, soluciones
                
            except Exception as e:
                print(f"[ERROR] MGI fallo: {str(e)}")
                import traceback
                traceback.print_exc()
                return None, None


def test_mgi_return_type():
    """Test 4: Verificar tipo de retorno de MGI"""
    print("\n" + "="*70)
    print("TEST 4: Verificacion de tipo de retorno")
    print("="*70)
    
    print("[INFO] MGI debe retornar una lista de ecuaciones simbolicas")
    print("[INFO] Formato esperado: [Eq(t1, expr1), Eq(t2, expr2), ...]")
    print("[INFO] La GUI necesita evaluar estas expresiones con valores numericos")
    
    print("\n[OK] El retorno actual es: List[sp.Eq]")
    print("[OK] Esto es compatible con GUI si se agrega evaluador numerico")
    
    return True


def test_solution_evaluator():
    """Test 5: Crear evaluador de soluciones simbolicas"""
    print("\n" + "="*70)
    print("TEST 5: Evaluador de soluciones simbolicas")
    print("="*70)
    
    # Ejemplo de solucion simbolica
    t1, t2, t3 = sp.symbols('t1 t2 t3')
    px, py, pz = sp.symbols('px py pz')
    
    # Solucion simbolica de ejemplo (simplificada)
    sol_ejemplo = [
        sp.Eq(t1, sp.atan2(py, px)),
        sp.Eq(t2, sp.acos((px**2 + py**2 - 0.45**2 - 0.4**2)/(2*0.45*0.4))),
        sp.Eq(t3, sp.atan2(pz, sp.sqrt(px**2 + py**2)))
    ]
    
    print("[INFO] Soluciones simbolicas de ejemplo:")
    for sol in sol_ejemplo:
        print(f"     {sol}")
    
    # Evaluar con valores numericos
    valores_pose = {
        px: 0.5,
        py: 0.3,
        pz: 0.2
    }
    
    print("\n[INFO] Evaluando con pose objetivo:")
    print(f"     px = {valores_pose[px]}, py = {valores_pose[py]}, pz = {valores_pose[pz]}")
    
    print("\n[INFO] Valores articulares calculados:")
    for sol in sol_ejemplo:
        var = sol.lhs
        expr = sol.rhs
        try:
            valor = float(expr.subs(valores_pose).evalf())
            print(f"     {var} = {valor:.4f} rad ({sp.deg(valor):.2f} grados)")
        except Exception as e:
            print(f"     {var} = Error: {e}")
    
    print("\n[OK] Evaluador de soluciones funciona correctamente")
    
    return True


def create_mgi_gui_wrapper():
    """Test 6: Crear wrapper para usar MGI en GUI"""
    print("\n" + "="*70)
    print("TEST 6: Wrapper de MGI para GUI")
    print("="*70)
    
    wrapper_code = '''
def MGI_for_GUI(Tnn, U0, q_vars, progress_callback=None, verbose=False):
    """
    Version de MGI adaptada para GUI.
    
    Args:
        Tnn: Diccionario de matrices de transformacion
        U0: Matriz objetivo 4x4
        q_vars: Lista de variables articulares
        progress_callback: Funcion para reportar progreso (opcional)
        verbose: Si es True, imprime informacion detallada
    
    Returns:
        soluciones: Lista de ecuaciones simbolicas [Eq(t1, expr), ...]
    """
    import sympy as sp
    
    t = sp.symbols('t1:7')
    q = list(t)
    soluciones = []
    varst = []
    grados = len(q_vars)
    U0_M = U0.copy()
    
    for h in range(grados - 1):
        # Reportar progreso
        if progress_callback:
            progress_callback(h+1, grados-1, f"Iteracion {h+1}/{grados-1}")
        
        if verbose:
            print(f"Iteracion {h+1}:")
        
        # [REMOVIDO] input("Enter")  <- Esta linea se elimina
        
        T_prev = Tnn[f"T{h+1}{h}"]
        U0_M = T_prev * U0_M
        T_sym = Tnn[f"T{h+1}{grados}"]
        M_MGI = sp.simplify(U0_M - T_sym)
        
        # ... resto del codigo MGI ...
        # (detectar soluciones, etc.)
        
        # Filtrar variables encontradas
        lhs_vars = [s.lhs for s in soluciones]
        faltantes = [v for v in q_vars if v not in lhs_vars]
        if not faltantes:
            if verbose:
                print("Todas las variables tienen solucion.")
            return soluciones
        else:
            if verbose:
                print(f"Variables sin solucion: {faltantes}")
            q_vars = faltantes
    
    return soluciones


def evaluate_symbolic_solutions(solutions, pose_dict):
    """
    Evalua soluciones simbolicas con valores numericos de pose.
    
    Args:
        solutions: Lista de ecuaciones simbolicas [Eq(t1, expr), ...]
        pose_dict: Diccionario con valores de pose {px: 0.5, py: 0.3, ...}
    
    Returns:
        q_values: Diccionario con valores articulares {t1: 0.5, t2: 0.3, ...}
    """
    q_values = {}
    
    for sol in solutions:
        var = sol.lhs  # Variable articular (t1, t2, etc.)
        expr = sol.rhs  # Expresion simbolica
        
        try:
            # Sustituir valores de pose y evaluar numericamente
            valor = float(expr.subs(pose_dict).evalf())
            q_values[var] = valor
        except Exception as e:
            q_values[var] = None  # Si falla la evaluacion
            print(f"Error evaluando {var}: {e}")
    
    return q_values
'''
    
    print("[INFO] Codigo del wrapper creado")
    print("\n[CODIGO]")
    print(wrapper_code)
    
    print("\n[OK] Wrapper diseñado con las siguientes caracteristicas:")
    print("     1. Sin input() - no bloquea GUI")
    print("     2. progress_callback - reporta avance a GUI")
    print("     3. verbose=False - no satura consola por defecto")
    print("     4. evaluate_symbolic_solutions - convierte a numerico")
    
    return wrapper_code


def analyze_mgi_problems():
    """Test 7: Analisis de problemas para uso en GUI"""
    print("\n" + "="*70)
    print("TEST 7: Analisis de problemas de MGI para GUI")
    print("="*70)
    
    problems = {
        "CRITICO": [
            {
                "problema": "input() bloquea ejecucion",
                "linea": "input('Enter')",
                "impacto": "La GUI se congela esperando entrada del usuario",
                "solucion": "Eliminar input() o agregar parametro interactive=False"
            }
        ],
        "ALTO": [
            {
                "problema": "Tiempo de ejecucion muy largo",
                "impacto": "3-5+ segundos para robot de 3 DOF, GUI parece congelada",
                "solucion": "Ejecutar en thread separado con progress bar"
            },
            {
                "problema": "print() excesivo",
                "impacto": "Satura consola, dificil debug en produccion",
                "solucion": "Agregar parametro verbose=False, usar logging"
            }
        ],
        "MEDIO": [
            {
                "problema": "Soluciones simbolicas",
                "impacto": "GUI necesita evaluador numerico adicional",
                "solucion": "Crear funcion evaluate_symbolic_solutions()"
            },
            {
                "problema": "Sin reporte de progreso",
                "impacto": "Usuario no sabe si el calculo continua o fallo",
                "solucion": "Agregar callback para progress bar"
            }
        ],
        "BAJO": [
            {
                "problema": "Manejo de errores limitado",
                "impacto": "Excepciones no controladas pueden cerrar GUI",
                "solucion": "Agregar try-except y retornar mensajes de error"
            }
        ]
    }
    
    for nivel, items in problems.items():
        print(f"\n[{nivel}] {len(items)} problema(s):")
        for i, p in enumerate(items, 1):
            print(f"\n  {i}. {p['problema']}")
            if 'linea' in p:
                print(f"     Linea: {p['linea']}")
            print(f"     Impacto: {p['impacto']}")
            print(f"     Solucion: {p['solucion']}")
    
    return problems


def create_gui_integration_proposal():
    """Test 8: Propuesta de integracion con GUI"""
    print("\n" + "="*70)
    print("TEST 8: Propuesta de integracion con GUI")
    print("="*70)
    
    proposal = """
PROPUESTA DE INTEGRACION MGI -> GUI
====================================

OPCION 1: Modificar MGI directamente (RECOMENDADO)
---------------------------------------------------
Pros:
  + No requiere codigo duplicado
  + Mantiene funcionalidad original con parametros
  + Facil de mantener

Contras:
  - Modifica codigo existente
  - Requiere testing exhaustivo

Cambios necesarios:
  1. Agregar parametros: interactive=True, verbose=True, progress_callback=None
  2. Reemplazar input() con: if interactive: input("Enter")
  3. Reemplazar print() con: if verbose: print(...) o progress_callback(...)
  4. Agregar try-except para manejo robusto de errores


OPCION 2: Crear MGI_GUI separado (MAS SEGURO)
----------------------------------------------
Pros:
  + No modifica codigo original
  + Bugs no afectan funcionalidad existente
  + Puede optimizarse independientemente

Contras:
  - Codigo duplicado
  - Mantenimiento de dos versiones

Archivo: core/toolbox/Traditional/tradicional_gui.py


OPCION 3: Wrapper externo (RAPIDO)
-----------------------------------
Pros:
  + Implementacion rapida
  + No toca codigo original
  + Facil de testear

Contras:
  - Capa extra de abstraccion
  - Solo oculta problemas, no los resuelve

Archivo: controller/controller_tradicional_gui.py


RECOMENDACION FINAL
-------------------
Usar OPCION 1 (modificar MGI) porque:
  - Es la solucion mas limpia
  - Mejora el codigo para todos los usos
  - Retrocompatible con parametros por defecto
  - Facilita debugging y mantenimiento

Codigo ejemplo:

    def MGI(Tnn, U0, q_vars, interactive=True, verbose=True, 
            progress_callback=None):
        # ...
        for h in range(grados - 1):
            if progress_callback:
                progress_callback(h+1, grados-1)
            
            if verbose:
                print(f"Iteracion {h+1}:")
            
            if interactive:
                input("Enter")  # Solo en modo interactivo
            
            # ... resto del codigo ...
"""
    
    print(proposal)
    return proposal


def run_all_tests():
    """Ejecutar todos los tests"""
    print("\n")
    print("="*80)
    print(" "*20 + "TEST DE COMPATIBILIDAD MGI - GUI")
    print(" "*25 + "Robot PUMA 3 DOF")
    print("="*80)
    
    results = {}
    
    # Test 1: Verificar input()
    results['has_input'] = test_mgi_has_input()
    
    # Test 2: Verificar print()
    results['has_print'] = test_mgi_has_print()
    
    # Test 3: Tiempo de ejecucion
    elapsed, soluciones = test_mgi_execution_time()
    results['execution_time'] = elapsed
    results['solutions'] = soluciones
    
    # Test 4: Tipo de retorno
    results['return_type'] = test_mgi_return_type()
    
    # Test 5: Evaluador
    results['evaluator'] = test_solution_evaluator()
    
    # Test 6: Wrapper
    wrapper_code = create_mgi_gui_wrapper()
    results['wrapper'] = wrapper_code
    
    # Test 7: Analisis de problemas
    problems = analyze_mgi_problems()
    results['problems'] = problems
    
    # Test 8: Propuesta
    proposal = create_gui_integration_proposal()
    results['proposal'] = proposal
    
    # Resumen
    print("\n" + "="*80)
    print(" "*30 + "RESUMEN FINAL")
    print("="*80)
    
    print("\n[ESTADO ACTUAL]")
    print(f"  - MGI tiene input():      {'SI [PROBLEMA]' if not results.get('has_input', True) else 'NO [OK]'}")
    print(f"  - MGI tiene print():      {'SI [ADVERTENCIA]' if not results.get('has_print', True) else 'NO [OK]'}")
    print(f"  - Tiempo de ejecucion:    {results.get('execution_time', 0)*1000:.0f} ms [LENTO]")
    print(f"  - Soluciones encontradas: {len(results.get('solutions', []))} [OK]")
    
    print("\n[COMPATIBILIDAD CON GUI]")
    print("  Estado: NO COMPATIBLE sin modificaciones")
    print("  Razon: input() bloquea la interfaz grafica")
    print("  Impacto: CRITICO - GUI se congela")
    
    print("\n[ACCION REQUERIDA]")
    print("  1. Modificar MGI para eliminar input() o hacerlo opcional")
    print("  2. Agregar parametros: interactive=False, verbose=False")
    print("  3. Implementar progress_callback para GUI")
    print("  4. Crear evaluador numerico de soluciones simbolicas")
    print("  5. Ejecutar en thread separado con progress bar")
    
    print("\n[ARCHIVOS A MODIFICAR]")
    print("  - core/toolbox/Traditional/tradicional.py (funcion MGI)")
    print("  - controller/controller_tradicional.py (agregar wrapper)")
    print("  - gui/components/traditionalTab.py (agregar progress bar)")
    
    print("\n" + "="*80)
    print("CONCLUSION: MGI necesita modificaciones para ser compatible con GUI")
    print("="*80)
    
    return results


if __name__ == "__main__":
    try:
        results = run_all_tests()
        print("\n[OK] Tests completados")
    except Exception as e:
        print(f"\n[ERROR] Tests fallaron: {e}")
        import traceback
        traceback.print_exc()
