# Actualización del Sistema de Entrenamiento de IA

## Cambios Realizados

### 1. **Nuevo Flujo de Entrenamiento**

El sistema ahora funciona de la siguiente manera:

1. **Generar Dataset** (FK: q → x,y,z)
   - Se generan configuraciones articulares aleatorias
   - Se calcula la cinemática directa (FK)
   - Se guarda: X = poses cartesianas (x,y,z,...), Y = configs articulares (q1,q2,...)

2. **Entrenar Modelo** (IK: x,y,z → q)
   - Se carga un dataset existente
   - Se invierte: Entrada = x,y,z, Salida = q1,q2,...
   - Se entrena red neuronal MDN (Mixture Density Network)
   - Se guarda modelo entrenado

3. **Predecir IK** (pendiente de implementar)
   - Dada una posición (x,y,z)
   - El modelo predice configuración articular (q1,q2,...)

### 2. **Archivos Modificados**

#### `controller/controller_ia.py`
- ✓ Agregada función `get_available_datasets()` - Lista datasets en directorio
- ✓ Reescrita función `train_model()` con nuevos parámetros:
  - `dataset_path`: ruta al archivo .mat
  - `epochs`: número de épocas (default: 100)
  - `batch_size`: tamaño del batch (default: 256)
  - `lr`: learning rate (default: 0.001)
  - `log_callback`: callback para mostrar logs en interfaz
- ✓ El entrenamiento ahora usa solo x,y,z como entrada (3D)
- ✓ Las articulaciones (q1,q2,...,qn) son la salida

#### `core/toolbox/IA/src/trainer.py`
- ✓ Constructor `MDNTrainer.__init__()` modificado:
  - Acepta datos directamente (`X`, `Y`) o archivo (`data_path`)
  - Parámetros `input_dim` y `output_dim` configurables
- ✓ Método `train()` actualizado:
  - Parámetro `log_callback` para logging en interfaz
  - Muestra progreso cada 5 épocas
  - Calcula y muestra loss promedio por época

#### `gui/components/iaTab.py`
- ✓ Función `train_model_ia()` completamente reescrita:
  - Abre diálogo para seleccionar dataset
  - Muestra información del dataset (muestras, articulaciones, tamaño)
  - Permite configurar: épocas, batch size, learning rate
  - Validación de parámetros de entrada
- ✓ Nueva función `start_training()`:
  - Ejecuta entrenamiento en thread separado
  - Muestra logs en tiempo real en la interfaz
  - Deshabilita botones durante entrenamiento
  - Muestra mensaje de éxito/error al finalizar

### 3. **Nueva Funcionalidad en la GUI**

Al hacer clic en **"🎓 Entrenar Modelo IA"**:

1. Se abre un diálogo mostrando:
   - Lista de datasets disponibles (ordenados por fecha)
   - Información del dataset seleccionado:
     - Número de muestras
     - Número de articulaciones
     - Método usado (Khalil & Kleinfinger)
     - Tamaño del archivo
   
2. Configuración de entrenamiento:
   - **Épocas**: Número de iteraciones (default: 100)
   - **Batch Size**: Tamaño del lote (default: 256)
   - **Learning Rate**: Tasa de aprendizaje (default: 0.001)

3. Durante el entrenamiento:
   - Los logs se muestran en tiempo real en el área de resultados
   - Se muestra el progreso de las épocas
   - Se muestra el loss en cada época
   - Los botones se deshabilitan para evitar conflictos

4. Al finalizar:
   - Se guarda el modelo como `modelo_ik_entrenado.pth`
   - Se muestra mensaje de éxito con información del modelo
   - Se rehabilitan los botones

### 4. **Arquitectura del Modelo**

**Red Neuronal MDN (Mixture Density Network)**:
- Entrada: 3 valores (x, y, z)
- Capas ocultas: 128 → 128 (con ReLU)
- Salida: n valores (q1, q2, ..., qn) donde n = número de articulaciones
- Mixtura: 5 componentes gaussianos

**Ventajas de MDN**:
- Puede manejar múltiples soluciones (ambigüedades de IK)
- Aprende la distribución de probabilidad de las soluciones
- Más robusto que una red neuronal simple

### 5. **Ejemplo de Uso**

```
1. Configurar parámetros DH del robot (o cargar config)
2. Generar Dataset (ej: 100,000 muestras)
   → Se guarda: dataset_DH_4DOF_3R1P_20251124_181459.mat
   
3. Entrenar Modelo:
   - Seleccionar dataset generado
   - Configurar épocas (ej: 100)
   - Iniciar entrenamiento
   → Logs aparecen en tiempo real
   → Se guarda: modelo_ik_entrenado.pth
   
4. Usar modelo (próxima implementación):
   - Ingresar posición deseada (x, y, z)
   - El modelo predice configuración articular
```

### 6. **Test Automatizado**

Archivo: `tests/test_training_ik.py`
- ✓ Lista datasets disponibles
- ✓ Muestra información de cada dataset
- ✓ Ejecuta entrenamiento rápido (10 épocas)
- ✓ Verifica que el modelo se guarde correctamente

**Ejecutar test**:
```bash
python tests/test_training_ik.py
```

### 7. **Resultados del Test**

```
Dataset: dataset_DH_4DOF_3R1P_20251124_181459.mat
Muestras: 1,000,000
Entrada: 3D (x, y, z)
Salida: 4 articulaciones (q1, q2, q3, q4)

Entrenamiento (10 épocas):
- Época 1:  Loss = 3.818134
- Época 5:  Loss = 3.300522
- Época 10: Loss = 3.205772

✓ Modelo guardado: modelo_ik_entrenado.pth (93 KB)
```

### 8. **Próximos Pasos**

- [ ] Implementar función de predicción IK
- [ ] Agregar visualización de resultados
- [ ] Comparar soluciones IK-IA vs IK-Tradicional
- [ ] Métricas de precisión y tiempo de cómputo
- [ ] Guardar múltiples modelos (histórico)

## Notas Técnicas

- **Convención DH**: Khalil & Kleinfinger (DH Modificada)
- **Framework**: PyTorch
- **Formato de datos**: MATLAB .mat (scipy.io)
- **Arquitectura**: Completamente modular y reutilizable
- **Threading**: Entrenamiento no bloquea la interfaz
- **Logging**: Callback system para mostrar progreso en GUI

## Archivos Generados

- `modelo_ik_entrenado.pth` - Modelo entrenado (raíz del proyecto)
- `data/data_articular_cartesiano/*.mat` - Datasets generados
- `~/Documents/ScrewsTheory_IA_Datasets/*.mat` - Copia de seguridad
