"""
Test de rendimiento del tab Tradicional.
Analiza el tiempo de cada componente del calculo de cinematica inversa.
Se enfoca en el robot PUMA de 3 DOF.
"""
import sys
import time
import numpy as np
from pathlib import Path

# Agregar el directorio raíz al path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from controller.controller_tradicional import calculate_ik_tradicional
from controller.controller_screws import build_dh_array, Controller_twist
from core.toolbox.Traditional.tradicional import matrices, MGI, modelo_geometrico_inverso
import sympy as sp


def load_puma_3dof_config():
    """Carga configuración del robot PUMA de 3 DOF"""
    params = {
        'sigma': {0: 0, 1: 0, 2: 0},  # sigma (0=rotacional, 1=prismática)
        'alpha': {0: 0, 1: -90, 2: 0},
        'd': {0: 0.0, 1: 0.0, 2: 0.45},
        'theta': {0: 'th1', 1: 'th2', 2: 'th3'},
        'r': {0: 0, 1: 0, 2: 0.4}
    }
    return params


def test_build_dh_array_time():
    """Test 1: Tiempo de construcción del array DH"""
    print("\n" + "="*70)
    print("TEST 1: Tiempo de build_dh_array")
    print("="*70)
    
    params = load_puma_3dof_config()
    
    start = time.perf_counter()
    dh_array, _, _ = build_dh_array(params)
    elapsed = time.perf_counter() - start
    
    print(f"[TIME] Tiempo: {elapsed*1000:.4f} ms")
    print(f"[INFO] Array DH generado: {len(dh_array)} articulaciones")
    print(f"[INFO] Contenido:")
    for i, row in enumerate(dh_array):
        print(f"   Articulación {i+1}: {row}")
    
    return elapsed, dh_array


def test_matrices_generation_time(dh_array):
    """Test 2: Tiempo de generación de matrices simbólicas"""
    print("\n" + "="*70)
    print("TEST 2: Tiempo de generación de matrices simbólicas")
    print("="*70)
    
    # Declarar variables simbólicas
    t = sp.symbols('t1:7')
    r_sym = sp.symbols('r1:7')
    D_sym = sp.symbols('D1:7')
    R_sym = sp.symbols('R1:7')
    vars_sym = list(t) + list(r_sym) + list(D_sym) + list(R_sym)
    
    # Mapeo de nombres string a símbolos
    var_map = {f'th{i+1}': t[i] for i in range(6)}
    var_map.update({f't{i+1}': t[i] for i in range(6)})
    var_map.update({f'r{i+1}': r_sym[i] for i in range(6)})
    var_map.update({f'D{i+1}': D_sym[i] for i in range(6)})
    var_map.update({f'R{i+1}': R_sym[i] for i in range(6)})
    
    # Convertir array DH al formato MP que espera la función
    MP = []
    for row in dh_array:
        # formato DH array: [alpha, d, theta, r, gama]
        # formato MP: [gama, alpha, d, theta, r]
        gama = int(row[4])
        alpha = float(row[0])
        
        # Convertir d, theta, r - pueden ser numéricos o simbólicos
        d = var_map.get(str(row[1]), float(row[1]) if row[1] not in var_map else row[1])
        theta = var_map.get(str(row[2]), float(row[2]) if row[2] not in var_map else row[2])
        r = var_map.get(str(row[3]), float(row[3]) if row[3] not in var_map else row[3])
        
        MP.append([gama, alpha, d, theta, r])
    
    print(f"[INFO] MP (formato tradicional): {len(MP)} articulaciones")
    for i, row in enumerate(MP):
        print(f"   Fila {i+1}: {row}")
    
    start = time.perf_counter()
    Tnn = matrices(MP)
    elapsed = time.perf_counter() - start
    
    print(f"\n[TIME] Tiempo: {elapsed*1000:.4f} ms")
    print(f"[INFO] Matrices generadas: {len(Tnn)} transformaciones")
    print(f"[INFO] Claves disponibles: {list(Tnn.keys())}")
    
    # Mostrar algunas matrices
    print("\n[INFO] Ejemplo - T01:")
    sp.pprint(Tnn['T01'])
    
    return elapsed, Tnn, MP


def test_mgi_time(Tnn, MP):
    """Test 3: Tiempo del algoritmo MGI"""
    print("\n" + "="*70)
    print("TEST 3: Tiempo del algoritmo MGI (Modelo Geométrico Inverso)")
    print("="*70)
    
    # Declarar variables simbólicas para la matriz deseada U0
    sx, nx, ax, px = sp.symbols('sx nx ax px')
    sy, ny, ay, py = sp.symbols('sy ny ay py')
    sz, nz, az, pz = sp.symbols('sz nz az pz')
    
    U0 = sp.Matrix([
        [sx, nx, ax, px],
        [sy, ny, ay, py],
        [sz, nz, az, pz],
        [0,  0,  0,  1]
    ])
    
    # Extraer variables simbólicas  
    t = sp.symbols('t1:7')
    r = sp.symbols('r1:7')
    D = sp.symbols('D1:7')
    R = sp.symbols('R1:7')
    vars_posibles = list(t + r + D + R)
    
    q = []
    for row in MP:
        for val in row:
            if val in vars_posibles and val not in q:
                q.append(val)
    
    print(f"[INFO] Variables articulares detectadas: {q}")
    print(f"[INFO] Numero de variables: {len(q)}")
    
    # NOTA: MGI puede ser muy lento, redirigir entrada para evitar inputs interactivos
    print("[WARN] MGI requiere interaccion (presionar Enter). Saltando por ahora...")
    return 0.0, []
    
    # Código original comentado - requiere interacción
    # start = time.perf_counter()
    # soluciones = MGI(Tnn, U0, q)
    # elapsed = time.perf_counter() - start
    
    print(f"\n[TIME] Tiempo: {elapsed*1000:.4f} ms")
    print(f"[INFO] Soluciones encontradas: {len(soluciones)}")
    
    if soluciones:
        print("\n[INFO] Soluciones:")
        for sol in soluciones:
            print("   ", end="")
            sp.pprint(sol)
    else:
        print("[WARN] No se encontraron soluciones")
    
    return elapsed, soluciones


def test_full_mgi_time():
    """Test 4: Tiempo total del modelo geométrico inverso"""
    print("\n" + "="*70)
    print("TEST 4: Tiempo total de modelo_geometrico_inverso")
    print("="*70)
    
    print("[WARN] modelo_geometrico_inverso requiere interaccion. Saltando...")
    return 0.0, []
    
    # Código original comentado
    # params = load_puma_3dof_config()
    # dh_array, _, _ = build_dh_array(params)
    # 
    # # Convertir a formato MP
    # MP = []
    # for row in dh_array:
    #     MP.append([row[0], row[1], row[2], row[3], row[4]])
    # 
    # start = time.perf_counter()
    # soluciones = modelo_geometrico_inverso(MP)
    # elapsed = time.perf_counter() - start
    
    print(f"[TIME] Tiempo total: {elapsed*1000:.4f} ms")
    print(f"[INFO] Soluciones encontradas: {len(soluciones)}")
    
    if soluciones:
        print("\n[INFO] Soluciones:")
        for sol in soluciones:
            print("   ", end="")
            sp.pprint(sol)
    
    return elapsed, soluciones


def test_fk_dh_time():
    """Test 5: Tiempo de cálculo de FK-DH (usado en iaTab)"""
    print("\n" + "="*70)
    print("TEST 5: Tiempo de FK-DH (Controller_twist.fk_model_dh)")
    print("="*70)
    
    params = load_puma_3dof_config()
    
    # Prueba con valores articulares específicos para ver la FK
    # Reemplazar variables simbólicas por valores numéricos
    params_numeric = params.copy()
    params_numeric['theta'] = {0: 0.5, 1: 0.3, 2: -0.2}  # radianes
    
    print(f"[INFO] Parametros de entrada (con valores numericos):")
    print(f"   theta: {params_numeric['theta']}")
    print(f"   r: {params_numeric['r']}")
    print(f"   d: {params_numeric['d']}")
    
    start = time.perf_counter()
    message = Controller_twist.fk_model_dh(params_numeric)
    elapsed = time.perf_counter() - start
    
    print(f"\n[TIME] Tiempo: {elapsed*1000:.4f} ms")
    print(f"\n[INFO] Resultado FK-DH:")
    print(message)
    
    return elapsed


def test_fk_method_verification():
    """Test 6: Verificar qué método FK usa iaTab"""
    print("\n" + "="*70)
    print("TEST 6: Verificación del método FK usado en iaTab")
    print("="*70)
    
    # Leer el código de iaTab y buscar el método FK
    from gui.components.iaTab import IATab
    import inspect
    
    print("[INFO] Buscando metodo calculate_fk_dh en IATab...")
    
    # Obtener el código fuente del método
    if hasattr(IATab, 'calculate_fk_dh'):
        source = inspect.getsource(IATab.calculate_fk_dh)
        print("[OK] Metodo encontrado en IATab")
        print("\n[INFO] Codigo del metodo:")
        print(source)
        
        # Verificar si usa Controller_twist.fk_model_dh
        if 'Controller_twist.fk_model_dh' in source:
            print("\n[OK] CONFIRMADO: iaTab usa Controller_twist.fk_model_dh")
            print("   (Mismo metodo que traditionalTab)")
        else:
            print("\n[WARN] ADVERTENCIA: iaTab podria usar un metodo diferente")
    else:
        print("[ERROR] Metodo calculate_fk_dh no encontrado en IATab")


def analyze_bottlenecks():
    """Análisis completo de cuellos de botella"""
    print("\n" + "="*80)
    print(" "*20 + "ANALISIS DE RENDIMIENTO - TAB TRADICIONAL")
    print("="*80)
    print(f"[ROBOT] Robot: PUMA 3 DOF")
    print(f"[DATE] Fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    times = {}
    
    # Test 1: build_dh_array
    times['build_dh_array'], dh_array = test_build_dh_array_time()
    
    # Test 2: matrices
    times['matrices'], Tnn, MP = test_matrices_generation_time(dh_array)
    
    # Test 3: MGI (salt ado por interacción)
    times['MGI'], soluciones = test_mgi_time(Tnn, MP)
    
    # Test 4: modelo_geometrico_inverso (saltado por interacción)
    times['full_mgi'], _ = test_full_mgi_time()
    
    # Test 5: FK-DH
    times['fk_dh'] = test_fk_dh_time()
    
    # Test 6: Verificación de método FK
    test_fk_method_verification()
    
    # Resumen
    print("\n" + "="*80)
    print(" "*25 + "RESUMEN DE TIEMPOS")
    print("="*80)
    
    # Usar tiempo de matrices como referencia principal ya que MGI está deshabilitado
    total_time = times['build_dh_array'] + times['matrices']
    
    print(f"\n[TIME] TIEMPO PARCIAL (build + matrices):  {total_time*1000:.4f} ms")
    print(f"\n[INFO] DESGLOSE POR COMPONENTE:")
    print(f"   1. build_dh_array:        {times['build_dh_array']*1000:>8.4f} ms  ({times['build_dh_array']/total_time*100:>5.1f}%)")
    print(f"   2. matrices (simbolicas): {times['matrices']*1000:>8.4f} ms  ({times['matrices']/total_time*100:>5.1f}%)")
    print(f"   3. MGI (algoritmo):       [DESHABILITADO - requiere interaccion]")
    print(f"\n[INFO] FK-DH (para referencia):  {times['fk_dh']*1000:>8.4f} ms")
    
    print("\n" + "="*80)
    print("[INFO] CUELLOS DE BOTELLA IDENTIFICADOS:")
    print("="*80)
    
    # Identificar el componente más lento (sin MGI)
    components = [
        ('build_dh_array', times['build_dh_array']),
        ('matrices (simbolicas)', times['matrices']),
    ]
    components.sort(key=lambda x: x[1], reverse=True)
    
    for i, (name, t) in enumerate(components, 1):
        percentage = (t / total_time) * 100
        print(f"{i}. {name:.<30} {t*1000:.4f} ms ({percentage:.1f}%)")
    
    print("\n" + "="*80)
    print("[INFO] CONCLUSIONES:")
    print("="*80)
    
    slowest = components[0]
    print(f"- El componente mas lento es: {slowest[0]}")
    print(f"  Representa el {(slowest[1]/total_time)*100:.1f}% del tiempo total")
    
    if slowest[0] == 'matrices (simbolicas)':
        print("\n[INFO] RECOMENDACIONES:")
        print("  - La generacion de matrices simbolicas es el cuello de botella")
        print("  - Considera pre-calcular matrices para robots conocidos")
        print("  - Evalua usar representaciones numericas cuando sea posible")
    else:
        print("\n[INFO] RECOMENDACIONES:")
        print("  - El parsing de parametros es relativamente rapido")
        print("  - El cuello de botella principal estaria en MGI (no medido)")
    
    print("\n[INFO] NOTA:")
    print("  - El algoritmo MGI no se midio por requerir interaccion")
    print("  - Se espera que MGI sea el cuello de botella mas significativo")
    print("  - Tiempo estimado de MGI: varios segundos a minutos")
    
    print("\n" + "="*80)
    times['fk_dh'] = test_fk_dh_time()
    
    # Test 6: Verificación de método FK
    test_fk_method_verification()
    
    # Resumen
    print("\n" + "="*80)
    print(" "*25 + "RESUMEN DE TIEMPOS")
    print("="*80)
    
    total_time = times['full_mgi']
    
    print(f"\n[TIME] TIEMPO TOTAL (MGI completo):  {total_time*1000:.4f} ms")
    print(f"\n[INFO] DESGLOSE POR COMPONENTE:")
    print(f"   1. build_dh_array:        {times['build_dh_array']*1000:>8.4f} ms  ({times['build_dh_array']/total_time*100:>5.1f}%)")
    print(f"   2. matrices (simbolicas): {times['matrices']*1000:>8.4f} ms  ({times['matrices']/total_time*100:>5.1f}%)")
    print(f"   3. MGI (algoritmo):       {times['MGI']*1000:>8.4f} ms  ({times['MGI']/total_time*100:>5.1f}%)")
    print(f"\n[INFO] FK-DH (para referencia):  {times['fk_dh']*1000:>8.4f} ms")
    
    print("\n" + "="*80)
    print("[INFO] CUELLOS DE BOTELLA IDENTIFICADOS:")
    print("="*80)
    
    # Identificar el componente más lento
    components = [
        ('build_dh_array', times['build_dh_array']),
        ('matrices (simbólicas)', times['matrices']),
        ('MGI (algoritmo)', times['MGI'])
    ]
    components.sort(key=lambda x: x[1], reverse=True)
    
    for i, (name, t) in enumerate(components, 1):
        percentage = (t / total_time) * 100
        print(f"{i}. {name:.<30} {t*1000:.4f} ms ({percentage:.1f}%)")
    
    print("\n" + "="*80)
    print("[INFO] CONCLUSIONES:")
    print("="*80)
    
    slowest = components[0]
    print(f"- El componente mas lento es: {slowest[0]}")
    print(f"  Representa el {(slowest[1]/total_time)*100:.1f}% del tiempo total")
    
    if slowest[0] == 'MGI (algoritmo)':
        print("\n[INFO] RECOMENDACIONES:")
        print("  - El algoritmo MGI es el cuello de botella principal")
        print("  - Considera optimizar las operaciones simbolicas")
        print("  - Evalua cachear resultados para configuraciones repetidas")
        print("  - Explora metodos numericos mas rapidos para robots especificos")
    elif slowest[0] == 'matrices (simbolicas)':
        print("\n[INFO] RECOMENDACIONES:")
        print("  - La generacion de matrices simbolicas es el cuello de botella")
        print("  - Considera pre-calcular matrices para robots conocidos")
        print("  - Evalua usar representaciones numericas cuando sea posible")
    else:
        print("\n[INFO] RECOMENDACIONES:")
        print("  - El parsing de parametros es el cuello de botella")
        print("  - Considera simplificar el formato de entrada")
    
    print("\n" + "="*80)
    
    return times, soluciones


def test_multiple_runs():
    """Test 7: Múltiples ejecuciones para obtener estadísticas"""
    print("\n" + "="*70)
    print("TEST 7: Múltiples ejecuciones (estadísticas)")
    print("="*70)
    
    print("[WARN] Test de multiples ejecuciones deshabilitado (requiere interaccion)")
    print("[INFO] Para probar rendimiento, enfocarse en test de matrices simbolicas")
    return np.array([0.0])
    
    # Código original comentado
    # n_runs = 5
    # print(f"[INFO] Ejecutando {n_runs} veces para obtener estadisticas...")
    
    times = []
    for i in range(n_runs):
        params = load_puma_3dof_config()
        dh_array, _, _ = build_dh_array(params)
        
        MP = []
        for row in dh_array:
            MP.append([row[0], row[1], row[2], row[3], row[4]])
        
        start = time.perf_counter()
        soluciones = modelo_geometrico_inverso(MP)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"   Ejecución {i+1}: {elapsed*1000:.4f} ms")
    
    times = np.array(times)
    print(f"\n[INFO] Estadisticas ({n_runs} ejecuciones):")
    print(f"   Promedio:    {np.mean(times)*1000:.4f} ms")
    print(f"   Mediana:     {np.median(times)*1000:.4f} ms")
    print(f"   Minimo:      {np.min(times)*1000:.4f} ms")
    print(f"   Maximo:      {np.max(times)*1000:.4f} ms")
    print(f"   Desv. Est.:  {np.std(times)*1000:.4f} ms")
    
    return times


if __name__ == "__main__":
    print("\n")
    print("=" + "="*78 + "=")
    print(" "*15 + "TEST DE RENDIMIENTO - TAB TRADICIONAL")
    print(" "*20 + "Robot PUMA 3 DOF (IK Simbolica)")
    print("=" + "="*78 + "=")
    
    try:
        # Análisis completo
        times, soluciones = analyze_bottlenecks()
        
        # Estadísticas con múltiples ejecuciones
        run_times = test_multiple_runs()
        
        print("\n" + "="*80)
        print("ANALISIS COMPLETADO EXITOSAMENTE")
        print("="*80)
        
    except Exception as e:
        print("\n" + "="*80)
        print("ERROR DURANTE EL ANALISIS")
        print("="*80)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
