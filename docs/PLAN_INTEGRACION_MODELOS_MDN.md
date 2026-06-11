# 📊 PLAN DE INTEGRACIÓN: Modelos MDN Pre-entrenados

## 🎯 OBJETIVO
Integrar los 4 modelos MDN pre-entrenados (R700, UR5, PUMA, ENDO) a la aplicación principal, incluyendo:
1. Carga de modelos pre-entrenados
2. Predicción con refinamiento (optimización)
3. Interfaz unificada para selección de robot
4. Evaluación de rendimiento

---

## 📋 ANÁLISIS DE MODELOS EXISTENTES

### Estructura Identificada

| Robot | Input | Output | Mixtures | Hidden | Activación | Dataset |
|-------|-------|--------|----------|--------|------------|---------|
| **R700** | 3 | 5 | 6 | 256 | ReLU | dataset_fk.mat |
| **UR5** | 6 | 6 | 8 | 128 | GELU + LayerNorm | UR5_dataset.mat |
| **PUMA** | 3 | 3 | 3 | 128 | ReLU | resultados_python.mat |
| **ENDO** | 6 | 5 | 5 | 128 | ReLU | resultados_python.mat |

### Proceso de Predicción Actual

```
┌─────────────────────┐
│ Pose Cartesiana (X) │
│   [x, y, z, ...]    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Modelo MDN        │
│  Forward Pass       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  π, μ, σ            │
│  (mixtures)         │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Seleccionar modo    │
│ más probable (π)    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Predicción inicial  │
│ q_pred = μ[idx]     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ REFINAMIENTO        │
│ scipy.optimize      │
│ (Nelder-Mead)       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Configuración final │
│ q_refined           │
└─────────────────────┘
```

---

## 🏗️ ARQUITECTURA PROPUESTA

### Estructura de Archivos

```
data/
├── entrenamientos/
│   ├── robot_models_registry.json  ← NUEVO: Registro central
│   ├── R700/
│   │   ├── mdn_model_r700.pth
│   │   ├── dataset_fk.mat
│   │   └── mgd_r700.py            ← NUEVO: MGD específico
│   ├── UR5/
│   │   ├── mdn_model_UR5_v2_optimized.pth
│   │   ├── UR5_dataset.mat
│   │   └── mgd_ur5.py             ← NUEVO: MGD específico
│   ├── PUMA/
│   │   ├── final_mdn_model_puma.pth
│   │   ├── resultados_python.mat
│   │   └── mgd_puma.py            ← NUEVO: MGD específico
│   └── ENDO/
│       ├── mdn_model_UNDO.pth
│       ├── resultados_python.mat
│       └── mgd_endo.py            ← NUEVO: MGD específico
│
controller/
├── controller_ia_models.py         ← NUEVO: Gestor de modelos
└── controller_ia_refiner.py        ← NUEVO: Refinamiento

core/
└── toolbox/
    └── IA/
        └── src/
            ├── trainer.py          ← Ya existe (mejorar)
            ├── mdn_architectures.py ← NUEVO: Arquitecturas MDN
            └── predictor.py        ← NUEVO: Predicción unificada
```

---

## 🔧 IMPLEMENTACIÓN POR FASES

### **FASE 1: Infraestructura Base** ⏱️ 2-3 horas

#### 1.1 Crear Arquitecturas MDN Flexibles

**Archivo:** `core/toolbox/IA/src/mdn_architectures.py`

**Objetivo:** Soportar las diferentes arquitecturas de los 4 robots

```python
class MDN_Base(nn.Module):
    """Arquitectura base MDN - compatible con R700, PUMA, ENDO"""
    
class MDN_UR5(nn.Module):
    """Arquitectura específica UR5 con GELU + LayerNorm"""
    
def create_mdn_from_config(config: dict) -> nn.Module:
    """Factory para crear MDN según configuración"""
```

#### 1.2 Gestor de Modelos Pre-entrenados

**Archivo:** `controller/controller_ia_models.py`

**Funcionalidades:**
- Cargar registro de modelos (`robot_models_registry.json`)
- Listar modelos disponibles
- Cargar modelo específico con su configuración
- Validar integridad de archivos

```python
class ModelRegistry:
    def list_available_models() -> List[str]
    def get_model_config(robot_name: str) -> dict
    def load_model(robot_name: str) -> MDN
    def validate_model_files(robot_name: str) -> bool
```

---

### **FASE 2: Sistema de Refinamiento** ⏱️ 3-4 horas

#### 2.1 Funciones MGD por Robot

**Archivos:** `data/entrenamientos/{ROBOT}/mgd_{robot}.py`

**Contenido por robot:**
```python
def MGD_R700(q: np.ndarray) -> np.ndarray:
    """Cinemática directa para R700"""
    # Implementación específica
    return pose  # [x, y, z, ...]

def MGD_UR5(q: np.ndarray) -> np.ndarray:
    """Cinemática directa para UR5"""
    return pose

# ... etc
```

#### 2.2 Motor de Refinamiento Unificado

**Archivo:** `controller/controller_ia_refiner.py`

**Funcionalidades:**
- Optimización scipy.minimize
- Soporte múltiples métodos (Nelder-Mead, Powell, BFGS)
- Configuración por robot
- Métricas de rendimiento

```python
class RefinementEngine:
    def __init__(self, mgd_function, method='Nelder-Mead', 
                 tol=1e-15, max_iter=400)
    
    def refine(self, q_initial: np.ndarray, 
               target_pose: np.ndarray) -> tuple:
        """
        Returns:
            q_refined: configuración refinada
            error: error cartesiano final
            time: tiempo de optimización
            success: bool
        """
```

---

### **FASE 3: Predictor Unificado** ⏱️ 2-3 horas

#### 3.1 Módulo de Predicción

**Archivo:** `core/toolbox/IA/src/predictor.py`

**Pipeline completo:**
```python
class IKPredictor:
    def __init__(self, robot_name: str, use_refinement=True):
        self.model = ModelRegistry.load_model(robot_name)
        self.config = ModelRegistry.get_model_config(robot_name)
        self.refiner = RefinementEngine(...) if use_refinement else None
    
    def predict(self, pose: np.ndarray, 
                return_metrics=False) -> dict:
        """
        Predicción completa: MDN + Refinamiento
        
        Returns:
            {
                'q_predicted': configuración articular,
                'q_initial': predicción MDN sin refinar,
                'error_mm': error cartesiano,
                'time_mdn_ms': tiempo MDN,
                'time_refine_ms': tiempo refinamiento,
                'success': bool
            }
        """
```

---

### **FASE 4: Integración GUI** ⏱️ 3-4 horas

#### 4.1 Selector de Modelos

**Modificar:** `gui/components/iaTab.py`

**Agregar:**
1. Dropdown para seleccionar robot pre-entrenado
2. Botón "Cargar Modelo Pre-entrenado"
3. Checkbox "Usar refinamiento"
4. Display de configuración del modelo cargado

```
┌─────────────────────────────────────┐
│ Modelo Pre-entrenado               │
│ ┌─────────────────────────────────┐│
│ │ Seleccionar Robot: [▼]         ││
│ │   • R700                        ││
│ │   • UR5                         ││
│ │   • PUMA                        ││
│ │   • ENDO                        ││
│ └─────────────────────────────────┘│
│                                     │
│ ☑ Usar refinamiento por optimización│
│                                     │
│ [📥 Cargar Modelo]                  │
│                                     │
│ Estado: ✅ Modelo R700 cargado      │
│ Input: 3 | Output: 5 | Mixtures: 6 │
└─────────────────────────────────────┘
```

#### 4.2 Predicción con Modelo Cargado

**Flujo:**
1. Usuario ingresa pose cartesiana
2. Botón "Calcular IK-IA con Modelo Pre-entrenado"
3. Sistema ejecuta predicción + refinamiento
4. Muestra resultados detallados:
   - Configuración articular
   - Error cartesiano
   - Tiempo MDN / Refinamiento
   - Métricas

---

### **FASE 5: Evaluación y Métricas** ⏱️ 2 horas

#### 5.1 Script de Evaluación

**Archivo:** `tests/test_pretrained_models.py`

**Funcionalidades:**
- Evaluar cada modelo con N muestras aleatorias
- Calcular estadísticas:
  - Error promedio/mediana/percentiles
  - Tiempo promedio MDN/Refinamiento
  - Tasa de éxito
- Generar reporte comparativo
- Actualizar `robot_models_registry.json` con métricas

#### 5.2 Visualizaciones

- Histogramas de error por robot
- Curvas de tiempo
- Comparativa con/sin refinamiento

---

## 📊 REGISTRO DE MODELOS (`robot_models_registry.json`)

```json
{
  "version": "1.0",
  "models": {
    "R700": {
      "name": "R700",
      "model_file": "R700/mdn_model_r700.pth",
      "dataset_file": "R700/dataset_fk.mat",
      "architecture": {
        "input_dim": 3,
        "output_dim": 5,
        "num_mixtures": 6,
        "hidden_dim": 256
      },
      "refinement": {
        "enabled": true,
        "method": "Nelder-Mead",
        "tolerance": 1e-15,
        "max_iterations": 400
      },
      "performance": {
        "avg_error_mm": 0.XXX,
        "avg_time_ms": XX.X
      }
    }
  }
}
```

---

## 🧪 PLAN DE TESTING

### Tests Unitarios

1. **test_mdn_architectures.py**
   - Cargar cada arquitectura
   - Verificar forward pass
   - Validar dimensiones

2. **test_model_registry.py**
   - Cargar registry
   - Listar modelos
   - Validar archivos

3. **test_refinement_engine.py**
   - Probar optimización
   - Diferentes métodos
   - Casos extremos

4. **test_predictor.py**
   - Pipeline completo
   - Con/sin refinamiento
   - Métricas

### Tests de Integración

5. **test_pretrained_models.py**
   - Evaluar cada robot
   - 1000 muestras aleatorias
   - Generar reporte

---

## 📝 CHECKLIST DE IMPLEMENTACIÓN

### FASE 1: Infraestructura ✅
- [ ] Crear `mdn_architectures.py` con MDN_Base y MDN_UR5
- [ ] Crear `controller_ia_models.py` con ModelRegistry
- [ ] Crear `robot_models_registry.json`
- [ ] Tests unitarios fase 1

### FASE 2: Refinamiento ✅
- [ ] Crear `mgd_r700.py`
- [ ] Crear `mgd_ur5.py`
- [ ] Crear `mgd_puma.py`
- [ ] Crear `mgd_endo.py`
- [ ] Crear `controller_ia_refiner.py`
- [ ] Tests unitarios fase 2

### FASE 3: Predictor ✅
- [ ] Crear `predictor.py` con IKPredictor
- [ ] Integrar MDN + Refinamiento
- [ ] Tests unitarios fase 3

### FASE 4: GUI ✅
- [ ] Agregar selector de modelos en iaTab
- [ ] Botón "Cargar Modelo Pre-entrenado"
- [ ] Display de información del modelo
- [ ] Botón "Calcular IK con Modelo Pre-entrenado"
- [ ] Mostrar métricas detalladas

### FASE 5: Evaluación ✅
- [ ] Script `test_pretrained_models.py`
- [ ] Evaluación de 4 robots
- [ ] Generar reportes
- [ ] Actualizar registry con métricas
- [ ] Documentación final

---

## 🎯 ENTREGABLES

1. **Código:**
   - Módulos nuevos funcionando
   - Tests pasando
   - Documentación inline

2. **Documentación:**
   - README de uso
   - Guía de evaluación
   - Ejemplos de uso

3. **Reportes:**
   - Métricas de rendimiento por robot
   - Comparativas con/sin refinamiento
   - Gráficas de error y tiempo

4. **GUI:**
   - Interfaz funcional
   - Selección de modelos
   - Visualización de resultados

---

## ⏰ ESTIMACIÓN DE TIEMPO

| Fase | Tiempo | Prioridad |
|------|--------|-----------|
| Fase 1: Infraestructura | 2-3 h | Alta |
| Fase 2: Refinamiento | 3-4 h | Alta |
| Fase 3: Predictor | 2-3 h | Alta |
| Fase 4: GUI | 3-4 h | Media |
| Fase 5: Evaluación | 2 h | Media |
| **TOTAL** | **12-16 h** | |

---

## 🚀 PRÓXIMOS PASOS

1. **Revisar y aprobar** este plan
2. **Decidir prioridades**: ¿Qué fase implementar primero?
3. **Comenzar con Fase 1**: Infraestructura base
4. **Iteración incremental**: Fase por fase con testing

---

## 💡 CONSIDERACIONES ADICIONALES

### Mejoras Futuras
- [ ] Cache de predicciones
- [ ] Batch prediction para múltiples poses
- [ ] Visualización 3D del robot
- [ ] Export de configuraciones
- [ ] Histórico de predicciones
- [ ] Comparación entre modelos

### Optimizaciones
- [ ] GPU acceleration (si disponible)
- [ ] Paralelización de refinamiento
- [ ] Warm start para optimización
- [ ] Adaptive tolerance

---

**Fecha de creación:** 29 de noviembre de 2025  
**Versión:** 1.0  
**Estado:** Propuesta inicial
