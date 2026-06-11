import sympy as sp

def matrices(MP):
    # Declarar variables simbólicas
    t = sp.symbols('t1:7')   # t1, t2, ..., t6
    r = sp.symbols('r1:7')   # r1, r2, ..., r6
    D = sp.symbols('D1:7')   # D1, ..., D6
    R = sp.symbols('R1:7')   # R1, ..., R6
    vars_sym = list(t) + list(r) + list(D) + list(R)

    # Funciones seno y coseno
    c = sp.cos
    s = sp.sin

    Tnn = {}  # Diccionario para almacenar matrices

    n_links = len(MP)
    Tnn["T00"] = sp.eye(4)
    for n in range(n_links):
        # Extraer parámetros y convertir si es necesario
        alpha = MP[n][1]
        # Si es numérico, convertir de grados a radianes
        if isinstance(alpha, (int, float)):
            a = alpha * sp.pi / 180
        else:
            a = alpha
        ca = c(a).evalf() if isinstance(a, (int, float, sp.Float)) else c(a)
        sa = s(a).evalf() if isinstance(a, (int, float, sp.Float)) else s(a)

        theta = MP[n][3]
        if isinstance(theta, (int, float)):
            teta = theta * sp.pi / 180
        else:
            teta = theta
        ct = c(teta).evalf() if isinstance(teta, (int, float, sp.Float)) else c(teta)
        st = s(teta).evalf() if isinstance(teta, (int, float, sp.Float)) else s(teta)

        d = MP[n][2]
        gamma = MP[n][4]

        T = sp.Matrix([
            [ct,     -st,     0,      d],
            [ca*st,  ca*ct,  -sa,  -gamma*sa],
            [sa*st,  sa*ct,   ca,   gamma*ca],
            [0,       0,      0,       1]
        ])

        # Evaluar sin/cos de ángulos numéricos a valores exactos
        T = T.applyfunc(lambda x: x.simplify() if hasattr(x, 'simplify') else x)
        T = T.applyfunc(lambda x: x.evalf() if x.is_number else x)
        Tnn[f'T{n}{n+1}'] = T

        # Inversa de la transformación
        A = T[:3, :3]
        AT = A.T
        d_inv = -AT @ T[:3, 3]
        T_inv = sp.Matrix.vstack(
            sp.Matrix.hstack(AT, d_inv),
            sp.Matrix([[0, 0, 0, 1]])
        )
        T_inv = T_inv.applyfunc(lambda x: x.simplify() if hasattr(x, 'simplify') else x)
        T_inv = T_inv.applyfunc(lambda x: x.evalf() if x.is_number else x)
        Tnn[f'T{n+1}{n}'] = T_inv

        # Acumulación por derecha
        prev_key = f'T0{n}'
        Tnn[f'T0{n+1}'] = sp.trigsimp(Tnn[prev_key] @ Tnn[f'T{n}{n+1}'])

    # Acumulación inversa: desde T66 hacia T16
    Tnn[f'T{n_links}{n_links}'] = sp.eye(4)  # T66 = identidad

    for n in reversed(range(1, n_links)):
        next_key = f'T{n+1}{n_links}'  # Ej: T46
        inverse_key = f'T{n}{n+1}'     # Ej: T34
        current_key = f'T{n}{n_links}' # Ej: T36 = T34 * T46

        Tnn[current_key] = sp.simplify(Tnn[inverse_key] @ Tnn[next_key])

    return Tnn

# Función auxiliar: detecta expresiones del tipo a*sin(var) ± b*cos(var)
def detect_trig_form(expr, var):
    expr = sp.expand(expr)
    terms = expr.as_ordered_terms()

    # Aceptar solo si hay 2 términos
    if len(terms) != 2:
        return None

    sin_term = cos_term = None

    for term in terms:
        coeff, func = term.as_independent(var, as_Add=False)

        if func == sp.sin(var):
            sin_term = (coeff, func)
        elif func == sp.cos(var):
            cos_term = (coeff, func)

    if sin_term and cos_term:
        a_val = sin_term[0]
        b_val = cos_term[0]
        # Nota: usamos atan2 con el signo correcto para la ecuación a*sin(x) + b*cos(x) = 0
        return sp.atan2(-b_val, a_val)  # Negativo para trasladar el coseno al otro lado

    return None

def MGI(Tnn: dict, U0: sp.Matrix, q_vars, interactive=True, verbose=True, progress_callback=None):
    """
    Modelo Geométrico Inverso - Resuelve IK de forma simbólica.
    
    Args:
        Tnn: Diccionario de matrices de transformación
        U0: Matriz objetivo 4x4 (pose deseada)
        q_vars: Lista de variables articulares a resolver
        interactive: Si True, espera input() en cada iteración (modo debug)
        verbose: Si True, imprime información detallada
        progress_callback: Función callback(current, total, message) para reportar progreso
    
    Returns:
        soluciones: Lista de ecuaciones simbólicas [Eq(t1, expr1), Eq(t2, expr2), ...]
    """
    # Declarar variables simbólicas
    t = sp.symbols('t1:7')  # t1, t2, t3, t4, t5, t6
    vars_sym = list(t)      # Lista de variables simbólicas disponibles
    soluciones = []
    
    varst = []
    grados = len(q_vars)
    U0_M = U0.copy()

    # Determinar el número de eslabones reales (n_links) a partir de las claves Tnn
    n_links = 0
    for k in Tnn.keys():
        if k.startswith('T') and len(k) == 3 and k[1].isdigit() and k[2].isdigit():
            n_links = max(n_links, int(k[1]), int(k[2]))

    # El ciclo debe ser sobre el número de eslabones reales, no sobre grados-1
    for h in range(n_links):
        # Reportar progreso
        if progress_callback:
            progress_callback(h+1, n_links, f"Resolviendo articulación {h+1}/{n_links}")
        
        if verbose:
            print(f"Iteración {h+1}:")
        
        if interactive:
            input("Enter")
        
        # Actualizar U0_M con la transformación anterior
        # MATLAB: U0_M = Tnn.T{h}{h-1}*U0_M;
        t_prev_key = f"T{h+1}{h}"
        if t_prev_key not in Tnn:
            raise KeyError(f"No existe la clave {t_prev_key} en Tnn (robot con {n_links} DOF)")
        T_prev = Tnn[t_prev_key]
        U0_M = T_prev * U0_M

        # Buscar la clave T{h+1}{n_links} (del eslabón actual al último)
        t_key = f"T{h+1}{n_links}"
        if t_key not in Tnn:
            # Si no existe, buscar la mayor T{h+1}{j} con j <= n_links
            found = False
            for j in range(n_links, h, -1):
                alt_key = f"T{h+1}{j}"
                if alt_key in Tnn:
                    t_key = alt_key
                    found = True
                    break
            if not found:
                raise KeyError(f"No existe la clave {t_key} en Tnn (robot con {n_links} DOF)")
        T_sym = Tnn[t_key]
        # Simplificar evaluando funciones trigonométricas con valores numéricos
        M_MGI = sp.simplify(U0_M - T_sym)
        # Evaluar constantes trigonométricas (sin(pi/2), cos(0), etc.)
        M_MGI = M_MGI.evalf()
        
        if verbose:
            print("Matriz de ecuaciones para hallar q:")
            sp.pprint(M_MGI)

        # --- Método 1: Solve directo (como en MATLAB) ---
        # DESHABILITADO: Este método es extremadamente lento en Python/SymPy para ecuaciones complejas
        # MATLAB tiene mejor optimización del solver simbólico
        # En pruebas, este método toma >30 segundos por ecuación vs <1 segundo en MATLAB
        # Los métodos 2 y 3 son suficientes y más eficientes
        """
        # Despejar incógnitas directamente con solve
        for i in range(M_MGI.rows):
            for j in range(M_MGI.cols):
                for k in range(len(q_vars)):
                    try:
                        # Resolver la ecuación directamente
                        sol = sp.solve(M_MGI[i, j], q_vars[k])
                        
                        # Verificar si la solución directa existe y no es trivial
                        if sol and all(s != 0 for s in sol):
                            # Simplificar expresiones trigonométricas directamente
                            sol_simplified = sp.simplify(sol[0])
                            sol_str = str(sol_simplified)
                            
                            # Filtrar soluciones específicas
                            if not any(f in sol_str for f in ["asin", "acos", "log"]):
                                sol_eq = sp.Eq(q_vars[k], sol_simplified)
                                
                                if verbose:
                                    print("-" * 70)
                                    sp.pprint(sol_eq)
                                    print(f"de la expresión ({i+1},{j+1}):")
                                    sp.pprint(M_MGI[i, j])
                                    print()
                                
                                soluciones.append(sol_eq)
                    except Exception:
                        continue
        """
        
        # --- Método 2: Despejar t1 t2 ... tn con atan(...) ---
        # Detecta ecuaciones de la forma a*sin(variable) ± b*cos(variable) = 0
        # y encuentra la solución x = atan(±b/a)
        for i in range(M_MGI.rows):
            for j in range(M_MGI.cols):
                for k in range(len(q_vars)):
                    try:
                        # Reorganizar la ecuación para igualarla a 0
                        eqn = M_MGI[i, j]
                        eqn = sp.expand(eqn)
                        
                        # Extraer términos y coeficientes simbólicos
                        try:
                            coeffs_list = sp.Poly(eqn, sp.sin(q_vars[k]), sp.cos(q_vars[k])).as_dict()
                        except:
                            continue
                        
                        # Inicializar coeficientes
                        a = 0  # Coef sin(variable)
                        b = 0  # Coef cos(variable)
                        
                        # Buscar coeficientes de sin y cos
                        for key, coeff in coeffs_list.items():
                            if len(key) == 2:  # (sin_exp, cos_exp)
                                if key[0] == 1 and key[1] == 0:  # Solo sin
                                    a = coeff
                                elif key[0] == 0 and key[1] == 1:  # Solo cos
                                    b = coeff
                        
                        # Verificar si los coeficientes son válidos
                        if a != 0 and b != 0 and len(coeffs_list) == 2:
                            # Calcular la solución simbólica (como en MATLAB: atan(-b/a))
                            sol = sp.atan(-b/a)
                            sol_simplified = sp.simplify(sol)
                            # Evaluar constantes trigonométricas
                            sol_simplified = sol_simplified.evalf()
                            sol_str = str(sol_simplified)
                            
                            # Filtrar soluciones específicas
                            if not any(f in sol_str for f in ["asin", "acos", "log"]):
                                sol_eq = sp.Eq(q_vars[k], sol_simplified)
                                
                                if verbose:
                                    print("-" * 70)
                                    sp.pprint(sol_eq)
                                    print(f"de la expresión ({i+1},{j+1}):")
                                    sp.pprint(M_MGI[i, j])
                                    print()
                                
                                soluciones.append(sol_eq)
                    except Exception:
                        continue

        # --- Método 3: Despejar t1 t2 ... tn dividiendo ecuaciones ---
        # Identificar variables que están en vars_sym
        varst = []
        for o in range(len(q_vars)):
            if q_vars[o] in vars_sym:
                varst.append(o)
        
        for n in varst:
            variable = q_vars[n]
            cost = sp.cos(variable)
            sint = sp.sin(variable)
            
            for i in range(M_MGI.rows):
                for j in range(M_MGI.cols):
                    expA = M_MGI[i, j]
                    expAD = sp.expand(expA)
                    expADS = str(expAD)
                    
                    # Buscar ecuación sin cos pero con sin
                    if str(cost) not in expADS and str(sint) in expADS:
                        equation = expA
                        eqn = sp.expand(equation)
                        
                        # Extraer coeficientes de sin
                        try:
                            coef_A = sp.Poly(eqn, sint).all_coeffs()
                        except:
                            continue
                        
                        for k in range(M_MGI.rows):
                            for l in range(M_MGI.cols):
                                if not (i == k and j == l):
                                    expB = M_MGI[k, l]
                                    expBD = sp.expand(expB)
                                    expBDS = str(expBD)
                                    
                                    # Buscar ecuación sin sin pero con cos y no nula
                                    if str(sint) not in expBDS and str(cost) in expBDS and expBDS != "0":
                                        equation_B = expB
                                        eqn_B = sp.expand(equation_B)
                                        
                                        # Extraer coeficientes de cos
                                        try:
                                            coef_B = sp.Poly(eqn_B, cost).all_coeffs()
                                        except:
                                            continue
                                        
                                        if len(coef_A) >= 2 and len(coef_B) >= 2:
                                            try:
                                                # MATLAB: atan((coef_A(2)/coef_A(1))/(coef_B(2)/coef_B(1)))
                                                sol = sp.atan((coef_A[1]/coef_A[0]) / (coef_B[1]/coef_B[0]))
                                                sol = sp.simplify(sol)
                                                # Evaluar constantes trigonométricas
                                                sol = sol.evalf()
                                                sol_eq = sp.Eq(variable, sol)
                                                
                                                if verbose:
                                                    print("-" * 70)
                                                    sp.pprint(sol_eq)
                                                    print(f"de la expresión ({i+1},{j+1})/({k+1},{l+1}):")
                                                    sp.pprint(expA / expB)
                                                    print()
                                                
                                                soluciones.append(sol_eq)
                                            except Exception:
                                                continue

        # --- Determinar si se encontró solución para todas las ecuaciones ---
        lhs_vars = [s.lhs for s in soluciones]
        faltantes = [v for v in q_vars if v not in lhs_vars]
        
        # Mostrar resultados
        if not faltantes:
            if verbose:
                print("Todas las variables tienen solución.")
            return soluciones
        else:
            if verbose:
                print("Variables sin solución:")
                print(faltantes)
            # En tal caso que se quiera obviar las demás soluciones, para las
            # variables ya encontradas, en futuras iteraciones.
            q_vars = faltantes
    
    # Agrupar soluciones por variable y mostrar de forma organizada
    if verbose and soluciones:
        print("\n" + "="*70)
        print("SOLUCIONES FINALES (agrupadas por variable):")
        print("="*70)
        
        # Agrupar por variable
        vars_dict = {}
        for sol in soluciones:
            var = sol.lhs
            if var not in vars_dict:
                vars_dict[var] = []
            vars_dict[var].append(sol.rhs)
        
        # Mostrar agrupadas
        for var in sorted(vars_dict.keys(), key=lambda x: str(x)):
            print(f"\n{var} tiene {len(vars_dict[var])} solución(es):")
            for i, expr in enumerate(vars_dict[var], 1):
                print(f"  Solución {i}: {var} = {expr}")
        print("="*70 + "\n")
    
    return soluciones




def modelo_geometrico_inverso(MP):
    # 1. Declarar variables simbólicas para la matriz deseada U0
    sx, nx, ax, px = sp.symbols('sx nx ax px')
    sy, ny, ay, py = sp.symbols('sy ny ay py')
    sz, nz, az, pz = sp.symbols('sz nz az pz')

    # 2. Matriz de situación deseada (matriz homogénea 4x4)
    U0 = sp.Matrix([
        [sx, nx, ax, px],
        [sy, ny, ay, py],
        [sz, nz, az, pz],
        [ 0,  0,  0,  1]
    ])

    # 3. Declarar posibles variables simbólicas que aparecen en MP
    t = sp.symbols('t1:7')  # t1, t2, ..., t6
    r = sp.symbols('r1:7')
    vars_posibles = list(t + r)

    # 4. Extraer variables q que aparecen efectivamente en MP
    q = []
    for row in MP:
        for val in row:
            if val in vars_posibles and val not in q:
                q.append(val)

    # 5. Crear la estructura Tnn a partir de MP
    Tnn = matrices(MP)
    # 6. Llamar a la función MGI
    soluciones = MGI(Tnn, U0, q)

    return soluciones



