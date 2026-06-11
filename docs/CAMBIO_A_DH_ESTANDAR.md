# Generación de Datasets con Convención Khalil & Kleinfinger

## Resumen

El módulo de generación de datasets utiliza la **convención modificada de Denavit-Hartenberg según Khalil & Kleinfinger**, que es la más adecuada para los parámetros `[σ, α, d, θ, r]` usados en el proyecto.

## Convención Khalil & Kleinfinger (DH Modificada)

### Transformación
```
T = Rot(x, α) · Trans(x, d) · Rot(z, θ) · Trans(z, r)
```

### Parámetros por Eslabón
- **σ (sigma)**: Tipo de articulación (0 = rotacional, 1 = prismática)
- **α (alpha)**: Ángulo de torsión alrededor del eje X (radianes)
- **d**: Traslación a lo largo del eje X (metros)
- **θ (theta)**: Ángulo de rotación alrededor del eje Z (radianes)
- **r**: Traslación a lo largo del eje Z (metros)

### Matriz de Transformación
```python
T = [
    [cos(θ),       -sin(θ),        0,      d    ],
    [cos(α)sin(θ), cos(α)cos(θ),  -sin(α), -r·sin(α)],
    [sin(α)sin(θ), sin(α)cos(θ),   cos(α),  r·cos(α)],
    [0,            0,              0,       1    ]
]
```

## Rangos para Generación de Datasets

### Variables que Varían (Articulaciones)

| Tipo | σ | Variable | Rango | Descripción |
|------|---|----------|-------|-------------|
| **Rotacional** | 0 | θ (theta) | **(-π, π) rad** | **-180° a 180°** |
| **Prismática** | 1 | d | **(0, 0.5) m** | **0 a 500 mm** |

### Variables Simbólicas (Parámetros Constantes del Robot)

| Variable | Rango | Uso |
|----------|-------|-----|
| `th1, th2, ...` | (-π, π) rad | Offset angular para rotacionales |
| `D1, D2, ...` | (0, 0.5) m | Longitud fija en X para prismáticas |
| `r1, r2, ...` | (0, 0.5) m | Longitud fija en Z (eslabón) |

### Restricción theta-r

- **Si θ es simbólico** (th1) → **r debe ser numérico** (0, 90, -90)
- **Si r es simbólico** (r1) → **θ debe ser numérico** (0, 90, -90)
- **NO pueden ser ambos simbólicos** simultáneamente

Esto asegura que cada articulación tenga al menos un DOF definido.

## Archivos Creados/Modificados

### Nuevos Archivos

1. **`core/toolbox/Traditional/forward_kinematics_dh.py`**
   - Implementa cinemática directa con DH estándar y modificado
   - Funciones principales:
     - `dh_standard_transformation()`: Matriz de transformación DH estándar
     - `forward_kinematics_dh_standard()`: FK completa
     - `extract_pose_from_transform()`: Extrae [x,y,z,roll,pitch,yaw]
     - `rotation_matrix_to_euler_zyx()`: Conversión a ángulos de Euler

2. **`controller/controller_dataset_dh.py`**
   - Generador de datasets usando DH estándar
   - Funciones principales:
     - `generate_dataset_dh_standard()`: Genera pares (q, pose)
     - `parse_dh_parameters()`: Parsea parámetros desde GUI
     - `save_dataset()`: Guarda en formato .mat
     - `generate_recommended_filename()`: Nombre automático

3. **`tests/test_dh_forward_kinematics.py`**
   - Script de prueba y validación
   - Ejemplos: SCARA 4DOF, 3R planar

### Archivos Modificados

1. **`gui/components/iaTab.py`**
   - Cambio de import: `controller_dataset` → `controller_dataset_dh`
   - Usa `generate_dataset_dh_standard()` en lugar de versión Screws

## Manejo de Variables Simbólicas

El nuevo sistema mantiene soporte para variables simbólicas (th1, D2, r3, etc.):

### Detección Automática
```python
symbolic_pattern = re.compile(r"^(th|D|r|R)(\d+)$")
```

### Rangos por Defecto
- **th1, th2, ...**: (-π, π) radianes
- **D1, D2, ...**: (0, 0.5) metros
- **r1, r2, ...**: (0, 0.5) metros

### Generación de Muestras
1. Se detectan parámetros simbólicos
2. Para cada muestra, se genera valor aleatorio en el rango
3. Se calculan FK con esos valores
4. Se guarda la configuración articular resultante

## Restricción theta-r

Se mantiene la validación:
- **Si theta es simbólico** → r debe ser numérico (0, 90, -90)
- **Si r es simbólico** → theta debe ser numérico (0, 90, -90)
- **NO pueden ser ambos simbólicos**

Esto asegura que el robot tenga al menos un DOF definido por eslabón.

## Formato de Dataset

Archivo `.mat` con estructura:
```matlab
{
    'x': [n_samples × 6]  % [x, y, z, roll, pitch, yaw]
    'y': [n_samples × n_joints]  % Configuraciones articulares
    'timestamp': string
    'num_samples': int
    'num_joints': int
    'method': 'DH_Standard'  % Nuevo campo identificador
}
```

## Uso

### En la GUI
1. Agregar parámetros DH (σ, α, d, θ, r)
2. Clic en "Generar Dataset"
3. El sistema usa automáticamente DH estándar

### Programático
```python
from controller.controller_dataset_dh import generate_dataset_dh_standard

# Parámetros desde GUI
dh_params_dict = {
    'sigma': {0: 0, 1: 0, 2: 1},  # 2R1P
    'alpha': {0: 0, 1: 90, 2: 0},
    'd': {0: 0, 1: 0, 2: 'D3'},
    'theta': {0: 'th1', 1: 'th2', 2: 0},
    'r': {0: 0.3, 1: 0.2, 2: 0}
}

# Generar dataset
X, Y = generate_dataset_dh_standard(dh_params_dict, num_samples=10000)
```

## Verificación

Ejecutar prueba:
```bash
python tests/test_dh_forward_kinematics.py
```

## Ventajas del Cambio

1. **Claridad**: Código más legible y mantenible
2. **Estándar**: Compatible con toolboxes como Robotics Toolbox de Peter Corke
3. **Educativo**: Más fácil de entender para estudiantes
4. **Debugging**: Más sencillo verificar cálculos paso a paso
5. **Literatura**: Coincide con la mayoría de libros de robótica

## Compatibilidad hacia Atrás

- Los datasets antiguos (generados con Screws) siguen siendo válidos
- Se identifica el método con campo `'method'` en el archivo .mat
- El módulo de Screws Theory sigue disponible en `core/toolbox/ScrewsTheory/`

## Siguiente Paso

El método tradicional y el cálculo de IK también pueden migrar a DH estándar si se desea mayor consistencia en todo el proyecto.

---

**Autor**: Sistema de IA  
**Fecha**: 24 de noviembre de 2025  
**Versión**: 1.0
