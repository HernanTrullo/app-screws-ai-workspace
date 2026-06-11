# Generación de Datasets para Entrenamiento

## 📊 Funcionalidad de Generación de Datos

La pestaña de **Inteligencia Artificial** ahora incluye la capacidad de generar datasets personalizados para entrenar el modelo de red neuronal.

## 🎯 Características

### 1. **Generación Automática**
- Calcula cinemática directa para configuraciones articulares aleatorias
- Genera pares de datos (configuración articular → pose cartesiana)
- Configurable desde 1,000 hasta 10,000,000 de muestras

### 2. **Configuración del Robot**
- Usa los parámetros DH definidos en la interfaz
- Soporta articulaciones rotacionales y prismáticas
- Valida configuración antes de generar

### 3. **Nombre Inteligente**
- Genera nombre recomendado automáticamente
- Formato: `dataset_[DOF]_[R/P]_[timestamp].mat`
- Ejemplo: `dataset_6DOF_5R1P_20251124_143052.mat`

### 4. **Almacenamiento Dual**
- **Ubicación 1**: `data/data_articular_cartesiano/` (proyecto)
- **Ubicación 2**: `~/Documents/ScrewsTheory_IA_Datasets/` (respaldo)

### 5. **Monitoreo en Tiempo Real**
- Barra de progreso visual
- Contador de muestras procesadas
- Tiempo estimado restante
- Opción de cancelar en cualquier momento

## 📝 Estructura del Dataset

### Formato: `.mat` (MATLAB)

```python
{
    'x': numpy.array (N, 6)    # Poses cartesianas
         # [x, y, z, roll, pitch, yaw]
    
    'y': numpy.array (N, n_joints)  # Configuraciones articulares
         # [q1, q2, ..., qn]
    
    'timestamp': str            # Fecha y hora de generación
    'num_samples': int          # Número de muestras
    'num_joints': int           # Número de articulaciones
}
```

### Datos Cartesianos (X)
- **x, y, z**: Posición del efector final (metros)
- **roll, pitch, yaw**: Orientación en ángulos de Euler (radianes)

### Datos Articulares (Y)
- **Rotacionales**: Ángulos en el rango [-π, π] radianes
- **Prismáticas**: Desplazamientos en el rango [0, 0.5] metros

## 🚀 Uso

### Paso 1: Configurar Robot
1. Seleccionar número de articulaciones
2. Ingresar parámetros DH (σ, α, d, θ, r)
3. Clic en "Agregar Parámetros"

### Paso 2: Generar Dataset
1. Clic en "🗂 Generar Dataset"
2. Ingresar número de muestras deseado
3. Confirmar o modificar nombre sugerido
4. Esperar generación (se muestra progreso)

### Paso 3: Entrenar Modelo
1. Clic en "🎓 Entrenar Modelo IA"
2. El modelo se entrena con el dataset generado
3. Se guarda como `modelo_entrenado.pth`

## 📈 Recomendaciones

### Número de Muestras
- **10,000 - 50,000**: Pruebas rápidas (1-5 min)
- **100,000 - 500,000**: Entrenamiento básico (10-50 min)
- **1,000,000+**: Alta precisión (1-2 horas)

### Tamaño del Archivo
- Aproximadamente: `num_samples × (6 + n_joints) × 4 bytes`
- Ejemplo: 1M muestras, 6 DOF ≈ 48 MB

## 💡 Ejemplos

### Robot 3DOF (RRR)
```
Nombre sugerido: dataset_3DOF_3R_20251124_143052.mat
Tiempo estimado (100k): ~10 minutos
Tamaño: ~3.6 MB
```

### Robot SCARA (RRRP)
```
Nombre sugerido: dataset_4DOF_3R1P_20251124_143052.mat
Tiempo estimado (100k): ~12 minutos
Tamaño: ~4.8 MB
```

### Robot 6DOF (RRRRRR)
```
Nombre sugerido: dataset_6DOF_6R_20251124_143052.mat
Tiempo estimado (100k): ~15 minutos
Tamaño: ~5.8 MB
```

## ⚙️ Archivos Relacionados

- `controller/controller_dataset.py`: Lógica de generación
- `gui/components/datasetDialog.py`: Diálogos de interfaz
- `gui/components/iaTab.py`: Pestaña de IA (incluye botón)

## 🔍 Notas Técnicas

- Usa **Screws Theory** para cinemática directa
- Configuraciones aleatorias con distribución uniforme
- Conversión de matriz de rotación a ángulos de Euler (ZYX)
- Generación en thread separado (no bloquea GUI)
- Manejo robusto de errores y cancelaciones
