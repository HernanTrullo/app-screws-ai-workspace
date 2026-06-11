# Sistema de Configuraciones de Robots

Este directorio contiene configuraciones predefinidas de robots en formato JSON que pueden ser cargadas directamente en la aplicación.

## Estructura de Archivos

```
data/robots/
├── index.json              # Índice con lista de robots disponibles
├── robot_3r_planar.json    # Robot 3R planar
└── robot_scara_4dof.json   # Robot SCARA 4DOF
```

## Formato de Archivo JSON

Cada archivo de configuración de robot tiene la siguiente estructura:

```json
{
  "name": "Nombre del Robot",
  "description": "Descripción detallada",
  "dof": 3,
  "type": "3R",
  "parameters": {
    "sigma": {"0": 0, "1": 0, "2": 0},
    "alpha": {"0": 0, "1": 0, "2": 0},
    "d": {"0": 0.3, "1": 0.25, "2": 0.2},
    "theta": {"0": "th1", "1": "th2", "2": "th3"},
    "r": {"0": 0, "1": 0, "2": 0}
  },
  "workspace": {
    "x_min": -0.15,
    "x_max": 0.75,
    "y_min": -0.45,
    "y_max": 0.45,
    "z_min": 0,
    "z_max": 0
  },
  "notes": "Notas adicionales sobre el robot"
}
```

### Campos

- **name**: Nombre descriptivo del robot
- **description**: Descripción detallada de las características
- **dof**: Grados de libertad (número de articulaciones)
- **type**: Tipo de configuración (ej: "3R", "3R1P", "6R")
- **parameters**: Parámetros DH según convención Khalil & Kleinfinger
  - **sigma**: Tipo de articulación (0=rotacional, 1=prismática)
  - **alpha**: Ángulo de torsión en X (grados)
  - **d**: Traslación en X (metros) - puede ser numérico o simbólico (D1, D2, ...)
  - **theta**: Rotación en Z (grados) - puede ser numérico o simbólico (th1, th2, ...)
  - **r**: Traslación en Z (metros) - puede ser numérico o simbólico (r1, r2, ...)
- **workspace**: Límites del espacio de trabajo (metros)
- **notes**: Información adicional

## Robots Disponibles

### 1. Robot 3R Planar
- **Archivo**: `robot_3r_planar.json`
- **DOF**: 3
- **Tipo**: 3R (3 rotacionales)
- **Descripción**: Robot planar que trabaja en el plano XY
- **Workspace**: 
  - x: [-0.15, 0.75] m
  - y: [-0.45, 0.45] m
- **Uso**: Ideal para aplicaciones en 2D, manipulación planar

### 2. Robot SCARA 4DOF
- **Archivo**: `robot_scara_4dof.json`
- **DOF**: 4
- **Tipo**: 3R1P (3 rotacionales + 1 prismática)
- **Descripción**: Robot SCARA típico con movimiento vertical
- **Workspace**:
  - x: [-0.3, 0.9] m
  - y: [-0.6, 0.75] m
  - z: [0, 0.5] m
- **Uso**: Operaciones pick-and-place, ensamblaje

## Uso en la Aplicación

### Cargar Configuración

1. Abrir la aplicación
2. Ir a cualquier pestaña (Screws, IA, o Tradicional)
3. Hacer clic en el botón **"📂 Cargar Robot"**
4. Seleccionar un robot de la lista
5. Los parámetros se cargarán automáticamente en los campos

### Guardar Nueva Configuración

1. Configurar los parámetros DH manualmente
2. Hacer clic en el botón **"💾 Guardar Robot"**
3. Ingresar nombre y descripción
4. La configuración se guardará automáticamente
5. Se agregará al índice de robots disponibles

## Uso Programático

```python
from controller.controller_robot_config import (
    get_available_robots,
    load_robot_config,
    save_robot_config
)

# Listar robots disponibles
robots = get_available_robots()

# Cargar configuración
config = load_robot_config("robot_3r_planar")

# Guardar nueva configuración
save_robot_config(config_dict, "mi_robot")
```

## Agregar Nuevos Robots

### Método 1: Usar la GUI
1. Configurar parámetros DH manualmente
2. Usar botón "💾 Guardar Robot"

### Método 2: Crear archivo JSON manualmente
1. Crear archivo en `data/robots/mi_robot.json`
2. Seguir el formato especificado arriba
3. Agregar entrada en `index.json`:

```json
{
  "id": "mi_robot",
  "file": "mi_robot.json",
  "name": "Mi Robot",
  "type": "6R",
  "dof": 6,
  "description": "Descripción de mi robot"
}
```

## Convención DH Utilizada

**Khalil & Kleinfinger (DH Modificada)**

Transformación: `Rot(x,α) · Trans(x,d) · Rot(z,θ) · Trans(z,r)`

Esta convención es consistente con los parámetros `[σ, α, d, θ, r]` usados en el proyecto.

## Validaciones

- Los valores numéricos se usan directamente
- Los valores simbólicos (th1, D2, r3) indican variables que variarán en rangos:
  - **th1, th2, ...**: (-π, π) radianes
  - **D1, D2, ...**: (0, 0.5) metros
  - **r1, r2, ...**: (0, 0.5) metros
- Restricción theta-r: si θ es simbólico, r debe ser numérico (y viceversa)

## Notas

- Todos los ángulos se especifican en **grados** en los archivos JSON
- Las distancias se especifican en **metros**
- Los valores simbólicos se detectan automáticamente por el patrón: `^(th|D|r|R)\d+$`
- Para generar datasets, al menos una variable debe ser simbólica por articulación
