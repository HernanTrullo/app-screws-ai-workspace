# Mejora en Generación de Dataset: Rangos vs Valores Únicos para Variables Simbólicas

## Problema Identificado

Anteriormente, cuando se utilizaban variables simbólicas en los parámetros DH (como `D4`, `th1`, `r2`, etc.), el sistema asignaba rangos por defecto **sin solicitar confirmación al usuario**:

- Variables `theta` (th): Rango fijo de -180° a 180°
- Variables de desplazamiento (`D`, `r`, `R`): Rango fijo de 0 a 0.5 metros

Esto era problemático porque:
1. No permitía personalización según las especificaciones del robot
2. Los rangos fijos podrían no ser apropiados para todos los robots
3. **No distinguía entre parámetros geométricos fijos (D) y variables de articulación (theta, r)**

## Solución Implementada

Se implementó un sistema de diálogo interactivo que **diferencia entre dos tipos de variables**:

### Tipo 1: Variables D (Parámetros Geométricos Fijos)
- **Solicitan valor único** (no rango)
- Representan dimensiones fijas del robot (ej. longitud de eslabón, offset)
- Se mantienen **constantes en todo el dataset**
- Ejemplo: `D4 = 0.25 m` (todas las muestras usan 0.25 m)

### Tipo 2: Variables theta/r (Variables de Articulación)
- **Solicitan rango** (min, max)
- Representan el espacio de movimiento de la articulación
- Se generan **valores aleatorios dentro del rango** para cada muestra
- Ejemplo: `th1 = [-150°, 150°]` (cada muestra tiene un ángulo diferente)

### Componentes Nuevos

#### 1. `symbolicRangesDialog.py`
Nuevo componente de GUI que:
- Detecta todas las variables simbólicas en los parámetros DH
- Presenta un formulario para cada variable con campos min/max
- Proporciona valores sugeridos según el tipo de parámetro
- Valida los rangos ingresados (min < max, valores razonables)
- Convierte automáticamente grados a radianes para variables theta
- Muestra información contextual sobre cada variable

**Características del diálogo:**
- Formulario scrolleable para múltiples variables
- **Interfaz diferenciada:**
  - Variables `D`: Campo único "Valor: [___] metros"
  - Variables `theta/r`: Campos "Mínimo: [___]" y "Máximo: [___]"
- Valores por defecto sugeridos:
  - `D`: 0.2 metros (valor único)
  - `theta`: -180° a 180° (rango)
  - `r`: 0.0 a 0.5 metros (rango)
- Validación de valores/rangos
- Advertencias para valores inusuales
- Información de la articulación y tipo de parámetro

#### 2. Función `detect_symbolic_variables()`
Nueva función en `controller_dataset_dh.py` que:
- Analiza los parámetros DH de entrada
- Identifica variables simbólicas usando expresiones regulares
- Retorna un diccionario con: `{var_name: (joint_index, param_type)}`

**Patrón de detección:** `^(th|D|r|R)(\d+)$`
- `th1`, `th2`, ...: Variables theta (rotacionales)
- `D1`, `D2`, ...: Variables de desplazamiento en X
- `r1`, `r2`, `R1`, `R2`, ...: Variables de desplazamiento en Z

### Modificaciones a Código Existente

#### 1. `controller_dataset_dh.py`

**Cambio en `parse_dh_parameters()`:**
```python
# ANTES: Asignación automática de rangos
symbolic_info['ranges'][d_str] = (0.0, 0.5)  # Hardcoded

# AHORA: No asigna rangos - se solicitan al usuario
# No asignar rango por defecto - se solicitará al usuario
symbolic_info['var_mapping'][d_str] = (i, 'd')
```

**Cambio en `generate_dataset_dh_standard()`:**
```python
# ANTES:
def generate_dataset_dh_standard(dh_parameters_dict, num_samples=10000, progress_callback=None):

# AHORA: Acepta rangos personalizados
def generate_dataset_dh_standard(dh_parameters_dict, num_samples=10000, 
                                 progress_callback=None, custom_ranges=None):
```

**Nueva validación:**
```python
# Si hay variables simbólicas y no se proporcionaron rangos, lanzar error
if symbolic_info['has_symbolic'] and not custom_ranges:
    raise ValueError("Se detectaron variables simbólicas pero no se proporcionaron rangos...")
```

#### 2. `gui/components/iaTab.py`

**Modificación en `generate_dataset_dialog()`:**
Se agregó un paso adicional en el flujo:
1. Validar restricción theta-r
2. **NUEVO:** Detectar variables simbólicas
3. **NUEVO:** Mostrar diálogo de rangos si hay variables simbólicas
4. **NUEVO:** Registrar rangos configurados en el log
5. Solicitar número de muestras
6. Solicitar nombre del dataset
7. Iniciar generación

**Código agregado:**
```python
# Detectar variables simbólicas
symbolic_vars = detect_symbolic_variables(params)

# Si hay variables simbólicas, solicitar rangos al usuario
custom_ranges = None
if symbolic_vars:
    self.log_message(f"Se detectaron {len(symbolic_vars)} variable(s) simbólica(s)")
    custom_ranges = ask_symbolic_ranges(self, symbolic_vars)
    
    if custom_ranges is None:
        # Usuario canceló
        self.log_message("✗ Generación de dataset cancelada por el usuario")
        return
    
    # Log de rangos configurados
    for var_name, (min_val, max_val) in custom_ranges.items():
        # ... mostrar rangos en el log
```

**Modificación en `start_dataset_generation()`:**
```python
# ANTES:
def start_dataset_generation(self, params, num_samples, filename):
    X, Y = generate_dataset(params, num_samples, progress_callback)

# AHORA:
def start_dataset_generation(self, params, num_samples, filename, custom_ranges=None):
    X, Y = generate_dataset(params, num_samples, progress_callback, custom_ranges)
```

## Flujo de Uso

### Caso 1: Robot sin Variables Simbólicas
Si el robot no tiene variables simbólicas (todos los parámetros son numéricos):
1. Validar restricción theta-r
2. Solicitar número de muestras
3. Solicitar nombre del dataset
4. Generar dataset

**No se muestra el diálogo de rangos.**

### Caso 2: Robot con Variables Simbólicas (ej. SCARA con D4)
Si el robot tiene variables simbólicas (ej. `D4`, `th1`, `th2`, `th3`):
1. Validar restricción theta-r
2. **Detectar variables simbólicas** → Encuentra: `th1`, `th2`, `th3`, `D4`
3. **Mostrar diálogo de valores/rangos personalizados**:
   ```
   Variable: th1
   Articulación 1 - Parámetro: theta
   Mínimo: [-150] grados
   Máximo: [150] grados
   💡 Ángulo de rotación (típico: -180° a 180°)
   
   Variable: th2
   Articulación 2 - Parámetro: theta
   Mínimo: [-90] grados
   Máximo: [90] grados
   💡 Ángulo de rotación (típico: -180° a 180°)
   
   Variable: th3
   Articulación 3 - Parámetro: theta
   Mínimo: [-120] grados
   Máximo: [120] grados
   💡 Ángulo de rotación (típico: -180° a 180°)
   
   Variable: D4
   Articulación 4 - Parámetro: d
   Valor: [0.25] metros
   💡 Parámetro geométrico fijo del robot (valor único)
   ```
4. Usuario configura los valores/rangos y acepta
5. Sistema registra en el log:
   ```
   ✓ Valores de variables simbólicas configurados
     • th1 (Articulación 1, theta): -150.0° a 150.0°
     • th2 (Articulación 2, theta): -90.0° a 90.0°
     • th3 (Articulación 3, theta): -120.0° a 120.0°
     • D4 (Articulación 4, d): 0.250 m (valor fijo)
   ```
6. Solicitar número de muestras
7. Solicitar nombre del dataset
8. Generar dataset:
   - **D4 = 0.25 m en TODAS las muestras** (valor constante)
   - **th1, th2, th3 varían aleatoriamente** dentro de sus rangos

### Cancelación
Si el usuario cancela el diálogo de rangos:
- Se registra en el log: "✗ Generación de dataset cancelada por el usuario"
- Se aborta el proceso de generación
- Los botones permanecen habilitados para intentar nuevamente

## Validaciones Implementadas

### Validaciones Básicas
- Campos no vacíos
- Valores numéricos válidos
- Para rangos: Mínimo < Máximo
- Para valores únicos: Valor >= 0

### Validaciones Avanzadas
- **Rangos theta extremos:** Si el rango excede ±360° se muestra advertencia
- **Desplazamientos muy grandes:** Si el valor/máximo > 10 metros, se solicita confirmación
- **Conversión automática:** Variables theta se convierten de grados a radianes internamente

### Mensajes de Error
```python
# Campo vacío (rango)
"Por favor complete los campos para la variable 'th1'"

# Campo vacío (valor único)
"Por favor complete el valor para la variable 'D4'"

# Valor no numérico
"Valores inválidos para 'th1'. Ingrese números válidos."

# Min >= Max (solo para rangos)
"Para 'th2': el valor mínimo debe ser menor que el máximo."

# Valor negativo (solo para D)
"El valor para 'D4' debe ser mayor o igual a 0."
```

## Ventajas de la Nueva Implementación

1. **Semántica Correcta:** Distingue entre parámetros geométricos fijos (D) y variables de articulación (theta, r)
2. **Control Total:** El usuario define exactamente el espacio de trabajo y los parámetros del robot
3. **Flexibilidad:** Valores/rangos personalizables según especificaciones del robot
4. **Transparencia:** Se registra en el log qué valores/rangos se usaron
5. **Validación:** Previene errores comunes (min > max, valores inválidos, negativos)
6. **Usabilidad:** Valores sugeridos facilitan la configuración
7. **Documentación:** El log permite reproducir datasets con los mismos parámetros
8. **Consistencia:** Variables D se mantienen constantes en todo el dataset (como debe ser)

## Ejemplo de Uso Real

### Robot SCARA 4DOF (3R1P)

**Parámetros DH:**
```
σ  | α    | d   | θ   | r
0  | 0°   | 0.1 | th1 | 0.3
0  | 180° | 0   | th2 | 0.25
0  | 0°   | 0   | th3 | 0
1  | 0°   | D4  | 0°  | 0
```

**Variables detectadas:**
- `th1`: Articulación 1 (rotacional)
- `th2`: Articulación 2 (rotacional)
- `th3`: Articulación 3 (rotacional)
- `D4`: Articulación 4 (prismática)

**Configuración de valores/rangos típica:**
- `th1`: -150° a 150° (± 2.618 rad) **[RANGO - varía en cada muestra]**
- `th2`: -90° a 90° (± 1.571 rad) **[RANGO - varía en cada muestra]**
- `th3`: -120° a 120° (± 2.094 rad) **[RANGO - varía en cada muestra]**
- `D4`: 0.25 metros **[VALOR ÚNICO - constante en todas las muestras]**

**Resultado:** Dataset con 100,000 muestras donde:
- Cada muestra tiene diferentes ángulos th1, th2, th3 (dentro de sus rangos)
- Todas las muestras usan D4 = 0.25 m (parámetro geométrico fijo)

**Ejemplo de 3 muestras generadas:**
```
Muestra 1: th1=45°,   th2=-30°, th3=80°,  D4=0.25m
Muestra 2: th1=-120°, th2=60°,  th3=-45°, D4=0.25m
Muestra 3: th1=90°,   th2=10°,  th3=-90°, D4=0.25m
```
Nota: D4 siempre es 0.25m (constante), mientras theta varía.

## Testing

Se incluye `test_symbolic_ranges.py` con 3 casos de prueba:
1. Robot SCARA con múltiples variables simbólicas
2. Robot sin variables simbólicas
3. Robot con variables `r` simbólicas

Todos los tests pasan exitosamente.

## Compatibilidad hacia Atrás

- Robots **sin variables simbólicas** funcionan exactamente igual que antes
- No se requieren cambios en configuraciones existentes
- El diálogo solo aparece cuando se detectan variables simbólicas

## Fecha de Implementación
26 de noviembre de 2025
