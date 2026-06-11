# PLAN DE IMPLEMENTACIÓN: ANÁLISIS DE MANIPULABILIDAD

## Objetivo
Medir y comparar la manipulabilidad de las soluciones de cinemática inversa generadas por:
1. **Algoritmo de Screws (Paden-Kahan)**
2. **Modelos de Inteligencia Artificial (MDN)**

---

## FASE 1: Módulo Core de Manipulabilidad
**Objetivo**: Crear función genérica para calcular manipulabilidad usando Teoría de Screws

### Entregables:
- `core/algorithms/manipulability.py` - Módulo de cálculo de manipulabilidad
- `tests/test_manipulability_core.py` - Test unitario del módulo

### Funcionalidad:
```python
def compute_manipulability(theta, twist_matrix, hst0):
    """
    Calcula la manipulabilidad de Yoshikawa: w = sqrt(det(J*J^T))
    
    Args:
        theta: array (n,) ángulos articulares en radianes
        twist_matrix: array (6, n) matriz de twists del robot
        hst0: array (4, 4) matriz homogénea en home position
    
    Returns:
        manipulability: float, índice de manipulabilidad
        jacobian: array (6, 6), jacobiano geométrico espacial
    """
```

---

## FASE 2: Adaptación para Screws (Multiple Solutions)
**Objetivo**: Integrar cálculo de manipulabilidad en scripts de simulación de Screws

### Robots a procesar:
- PUMA (8 soluciones por pose)
- UR5 (8 soluciones por pose)
- R700 (8 soluciones por pose)
- SCARA (4 soluciones por pose)
- ENDO (múltiples soluciones por pose)

### Modificaciones:
- Modificar `data/Screws_ik_version_final/simulaciones/final_prueba_*.py`
- Agregar cálculo de manipulabilidad para TODAS las soluciones encontradas
- Guardar resultados en `tornillos_data_probe/{robot_name}/resultados_manipulabilidad.mat`

### Estructura de archivo .mat:
```matlab
{
    'theta_all': (N_poses, N_solutions, N_joints),  % Todos los ángulos articulares
    'manipulability_all': (N_poses, N_solutions),   % Manipulabilidad de cada solución
    'poses_target': (N_poses, 6),                    % Poses objetivo (x,y,z,rx,ry,rz)
    'num_solutions_per_pose': (N_poses,),           % Cuántas soluciones válidas por pose
    'errors': (N_poses, N_solutions),                % Error cartesiano por solución
    'best_manipulability_idx': (N_poses,)           % Índice de mejor manipulabilidad
}
```

### Test:
- `tests/test_manipulability_screws.py`

---

## FASE 3: Adaptación para IA (Single Solution)
**Objetivo**: Calcular manipulabilidad de predicciones de modelos MDN

### Robots a procesar:
- PUMA: `data/entrenamientos/PUMA/`
- UR5: `data/entrenamientos/UR5/`
- R700: `data/entrenamientos/R700/`
- ENDO: `data/entrenamientos/ENDO/`

### Desafío:
- Los modelos IA generan **1 solución** por pose (o múltiples modos del MDN)
- Necesitamos cargar la configuración del robot (Twist, Hst0) desde JSON o configuración

### Modificaciones:
- Crear script `data/entrenamientos/{ROBOT}/compute_manipulability_ia.py`
- Cargar configuración del robot desde `controller/controller_robot_config.py`
- Leer predicciones desde `data_probe/` o modelo entrenado
- Calcular manipulabilidad para cada predicción

### Estructura de archivo .mat:
```matlab
{
    'theta_predicted': (N_poses, N_joints),         % Ángulos predichos por IA
    'manipulability': (N_poses,),                   % Manipulabilidad de cada predicción
    'poses_target': (N_poses, 6),                   % Poses objetivo
    'errors': (N_poses,),                           % Error cartesiano
    'model_name': string                            % Nombre del modelo MDN
}
```

### Test:
- `tests/test_manipulability_ia.py`

---

## FASE 4: Comparación y Análisis
**Objetivo**: Comparar manipulabilidad entre Screws y IA

### Entregables:
- `data/entrenamientos/compare_manipulability.py` - Script de comparación
- Gráficos comparativos
- Informe estadístico

### Métricas:
1. **Manipulabilidad promedio**: Screws (mejor solución) vs IA
2. **Distribución de manipulabilidad**: Histogramas
3. **Correlación con error cartesiano**: ¿Mayor manipulabilidad = menor error?
4. **Singularidades**: Detección de configuraciones cercanas a singularidad (w < umbral)

### Test:
- `tests/test_manipulability_comparison.py`

---

## Cronograma Estimado

| Fase | Descripción | Tiempo | Status |
|------|-------------|--------|--------|
| 1 | Módulo Core | 30 min | ⏳ Pendiente |
| 2 | Integración Screws | 1-2 hrs | ⏳ Pendiente |
| 3 | Integración IA | 1-2 hrs | ⏳ Pendiente |
| 4 | Comparación | 30 min | ⏳ Pendiente |

---

## Notas Técnicas

### Jacobiano en Screws
- Usar `geo_jacobian_s(TwMag)` del módulo `toolbox.screws_code`
- TwMag = np.vstack([Twist, theta])

### Consideraciones:
- **Robots con articulación prismática**: Asegurar que el twist esté bien definido
- **Normalización**: Considerar si normalizar por espacio de trabajo
- **Singularidades**: Manejar casos donde det(J*J^T) ≈ 0

### Dependencias:
```python
import numpy as np
from scipy.io import savemat, loadmat
from toolbox.screws_code import geo_jacobian_s, forward_kinematics_poe, joint2twist
```

---

## Autor
Plan creado: 1 de diciembre de 2025
