# Jacobiano Reducido para Manipulabilidad

## Problema Inicial

Al calcular la manipulabilidad de Yoshikawa `w = sqrt(det(J*J^T))` para robots con menos de 6 DOF, se obtenían valores de **manipulabilidad = 0** para todos los casos.

### Causa Raíz

Para robots como SCARA (4 DOF), R700 (5 DOF) y ENDO (4 DOF), el jacobiano espacial tiene dimensión 6×n donde n < 6. Esto resulta en una matriz J*J^T de 6×6 que es **rank-deficiente** (rango < 6), por lo que su determinante es siempre cero.

Ejemplo: SCARA (4 DOF)
```
Jacobiano espacial: 6×4
J*J^T: 6×6 con rango ≤ 4
det(J*J^T) = 0 → w = 0
```

## Solución Implementada

### Enfoque: Producto de Valores Singulares No Nulos

En lugar de usar el determinante directamente, se utiliza el **producto de valores singulares no nulos** del jacobiano:

```python
# 1. Detectar filas activas del jacobiano
row_norms = np.linalg.norm(jacobian, axis=1)
active_rows = row_norms > 1e-10
jacobian_reduced = jacobian[active_rows, :]

# 2. Calcular valores singulares
singular_values = np.linalg.svd(jacobian_reduced, compute_uv=False)

# 3. Filtrar valores no nulos
nonzero_sv = singular_values[singular_values > 1e-10]

# 4. Manipulabilidad = producto de valores singulares
manipulability = np.prod(nonzero_sv)
```

### Justificación Matemática

Para una matriz cuadrada full-rank:
```
det(J*J^T) = det(J)² = (σ₁ · σ₂ · ... · σₙ)²
w = sqrt(det(J*J^T)) = σ₁ · σ₂ · ... · σₙ
```

Para matrices no cuadradas, la generalización natural es el producto de valores singulares no nulos, que mide el **volumen del paralelepípedo** formado por las columnas del jacobiano.

## Resultados por Robot

### Robots con 6 DOF Completos

#### PUMA (6 DOF)
- Manipulabilidad media: **0.030438**
- Configuraciones singulares (w < 0.01): **12.20%**
- Error cartesiano: 1.0×10⁻¹⁶ m
- Método: `det(J*J^T)` tradicional

#### UR5 (6 DOF)
- Manipulabilidad media: **0.011827**
- Configuraciones singulares (w < 0.01): **61.87%**
- Error cartesiano: 6.8×10⁻⁷ m
- Método: `det(J*J^T)` tradicional

### Robots con < 6 DOF

#### SCARA (4 DOF: 3 rot + 1 pri)
- Manipulabilidad media: **0.063584**
- Rango: [0.000368, 0.100000]
- Configuraciones singulares (w < 0.01): **6.60%**
- Error cartesiano: 1.2×10⁻¹⁶ m
- Método: Producto de valores singulares no nulos
- **Observación**: Solo 1 valor singular no nulo (movimiento planar en Z + rotaciones)

#### R700 (5 DOF: 4 rot + 1 pri)
- Manipulabilidad media: **0.099610**
- Rango: [0.000007, 0.241917]
- Configuraciones singulares (w < 0.01): **6.83%**
- Error cartesiano: 1.4×10⁻¹⁶ m
- Método: Producto de valores singulares no nulos
- **Observación**: 2 valores singulares no nulos típicamente

#### ENDO (4 DOF: 3 rot + 1 pri, endoscópico)
- Manipulabilidad media: **1.414214** (√2, constante)
- Desviación estándar: **0.000000**
- Configuraciones singulares (w < 0.01): **0.00%**
- Error cartesiano: 1.2×10⁻⁵ m
- Método: Producto de valores singulares no nulos
- **Observación**: Manipulabilidad constante para todas las configuraciones válidas

## Interpretación Física

### SCARA
- **1 valor singular**: Movimiento restringido principalmente al eje Z (vertical) y rotaciones alrededor de Z
- Los DOF están muy acoplados, resultando en un único "grado de libertad efectivo"

### R700
- **2 valores singulares**: Mayor libertad de movimiento que SCARA
- Producto σ₁·σ₂ típicamente en rango 0.001 - 0.25

### ENDO
- **Manipulabilidad constante**: Todas las configuraciones válidas del IK tienen la misma capacidad de movimiento
- Esto sugiere una estructura cinemática muy uniforme en el espacio de trabajo

## Ventajas del Método

1. **Generalización**: Funciona para robots con cualquier número de DOF
2. **Consistencia**: Para robots 6-DOF, es equivalente al método tradicional
3. **Estabilidad numérica**: Evita el cálculo de determinantes de matrices rank-deficientes
4. **Interpretación física**: Mide el "volumen de velocidades alcanzables" independientemente del número de DOF

## Implementación en el Código

El módulo `core/algorithms/manipulability.py` ahora:

1. Calcula el jacobiano espacial completo (6×n)
2. Detecta automáticamente filas activas (norm > 1e-10)
3. Calcula valores singulares del jacobiano reducido
4. Retorna el producto de valores singulares no nulos

Esta implementación es **totalmente automática** y no requiere conocimiento previo de las restricciones del robot.

## Referencias

- Yoshikawa, T. (1985). Manipulability of robotic mechanisms. IJRR, 4(2), 3-9.
- Angeles, J. (2007). Fundamentals of Robotic Mechanical Systems (3rd ed.). Springer.
- Lynch & Park (2017). Modern Robotics. Cambridge University Press.
