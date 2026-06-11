# Mejoras al Diálogo de Variables Simbólicas

## Problema Reportado
Los botones "Aceptar" y "Cancelar" no eran visibles en la primera ventana del diálogo.

## Causa del Problema
1. Ventana con tamaño fijo pequeño (650x500)
2. Canvas con altura fija (250px) que podía ocupar demasiado espacio
3. Falta de separadores visuales entre secciones
4. Ventana no redimensionable

## Soluciones Implementadas

### 1. Tamaño de Ventana Mejorado
```python
# ANTES:
self.geometry("650x500")
self.resizable(False, False)

# AHORA:
self.geometry("700x600")          # Más grande
self.resizable(True, True)        # Redimensionable
self.minsize(650, 500)            # Tamaño mínimo
```

### 2. Altura Dinámica del Canvas
```python
# ANTES:
canvas = tk.Canvas(canvas_frame, height=250)  # Fijo

# AHORA:
# Se ajusta según el número de variables
max_height = min(300, 80 * len(self.symbolic_vars) + 50)
canvas = tk.Canvas(canvas_frame, height=max_height)
```

**Ejemplos:**
- 1 variable: height = 130px
- 2 variables: height = 210px
- 3 variables: height = 290px
- 4+ variables: height = 300px (máximo)

### 3. Separadores Visuales
Se agregaron separadores para mejorar la estructura visual:

```
┌─────────────────────────────────────────┐
│ Título                                  │
├─────────────────────────────────────────┤
│ Instrucciones                           │
├─────────────────────────────────────────┤
│ ╔═════════════════════════════════════╗ │
│ ║ [Canvas con scroll]                 ║ │
│ ║   Variable: th1                     ║ │
│ ║   Variable: th2                     ║ │
│ ║   Variable: D4                      ║ │
│ ╚═════════════════════════════════════╝ │
├─────────────────────────────────────────┤ <- Nuevo separador
│ ┌─────────────────────────────────────┐ │
│ │ Nota Importante                     │ │
│ │ • Variables D: ...                  │ │
│ └─────────────────────────────────────┘ │
├─────────────────────────────────────────┤ <- Nuevo separador
│        [✓ Aceptar]  [✗ Cancelar]       │ <- Siempre visible
└─────────────────────────────────────────┘
```

### 4. Botones Centrados y Siempre Visibles
```python
# Se agregó doble frame para centrado
button_frame = ttk.Frame(main_frame)
button_frame.pack(pady=10, padx=20, fill="x")

button_container = ttk.Frame(button_frame)
button_container.pack(expand=True)

# Botones con más padding
ttk.Button(...).pack(side="left", padx=10)  # Antes: padx=5
```

### 5. Manejo de Cierre de Ventana
Ya existía, pero se asegura que funcione:
```python
self.protocol("WM_DELETE_WINDOW", self.cancel)
```

## Verificación

### Test Visual Incluido
Se creó `test_dialog_visual.py` para verificar:

✅ **Test 1: 4 variables (SCARA)** - th1, th2, th3, D4  
✅ **Test 2: 2 variables** - th1, D2  
✅ **Test 3: 6 variables** - th1, th2, th3, D4, th5, r6 (caso extremo)  
✅ **Test 4: 1 variable** - D1 (caso mínimo)  

### Checklist de Verificación
- [x] Botones "Aceptar" y "Cancelar" siempre visibles
- [x] Ventana con tamaño adecuado
- [x] Scroll funciona si hay muchas variables
- [x] Botones centrados en la parte inferior
- [x] Ventana redimensionable
- [x] Separadores visuales claros
- [x] Responsive al contenido

## Estructura Final del Diálogo

```
┌─────────────────────────────────────────────────┐
│ ⚙️ Configuración de Variables Simbólicas       │ <- 700x600 (redimensionable)
├─────────────────────────────────────────────────┤
│ Se han detectado variables simbólicas...       │
├─────────────────────────────────────────────────┤
│ ╔════════════════════════════════════════════╗  │
│ ║ [Área con Scroll - Altura Dinámica]       ║  │ <- max 300px
│ ║                                            ║  │
│ ║ ┌────────────────────────────────────────┐ ║  │
│ ║ │ Variable: th1                          │ ║  │
│ ║ │ Articulación 1 - Parámetro: theta      │ ║  │
│ ║ │ Mínimo: [-180] grados                  │ ║  │
│ ║ │ Máximo: [180] grados                   │ ║  │
│ ║ └────────────────────────────────────────┘ ║  │
│ ║                                            ║  │
│ ║ ┌────────────────────────────────────────┐ ║  │
│ ║ │ Variable: D4                           │ ║  │
│ ║ │ Articulación 4 - Parámetro: d          │ ║  │
│ ║ │ Valor: [0.25] metros                   │ ║  │
│ ║ └────────────────────────────────────────┘ ║  │
│ ╚════════════════════════════════════════════╝  │
├─────────────────────────────────────────────────┤ <- Separador
│ ┌─────────────────────────────────────────────┐ │
│ │ Nota Importante                             │ │
│ │ • Variables D: Parámetros geométricos...   │ │
│ │ • Variables theta (th): Rango de...        │ │
│ └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤ <- Separador
│              ┌───────────────────┐              │
│              │  ✓ Aceptar        │              │ <- Siempre visible
│              │  ✗ Cancelar       │              │ <- padding=10
│              └───────────────────┘              │
└─────────────────────────────────────────────────┘
```

## Casos de Uso

### Caso 1: Pocas Variables (1-2)
- Canvas pequeño (~130-210px)
- Sobra espacio para botones
- No se necesita scroll

### Caso 2: Variables Moderadas (3-4)
- Canvas mediano (~290px)
- Botones claramente visibles
- Scroll disponible si es necesario

### Caso 3: Muchas Variables (5+)
- Canvas máximo (300px)
- Scroll activo
- Botones siempre visibles debajo del canvas
- Usuario puede redimensionar ventana si necesita más espacio

## Comandos de Prueba

```bash
# Test visual interactivo
python test_dialog_visual.py

# Test con aplicación completa
python main.py
# Luego ir a: Pestaña IA → Generar Dataset (con robot que tenga variables simbólicas)
```

## Resultado Final

✅ **Problema resuelto:** Los botones "Aceptar" y "Cancelar" ahora son **siempre visibles**  
✅ **Mejora adicional:** Ventana redimensionable para mayor flexibilidad  
✅ **UX mejorada:** Separadores visuales claros entre secciones  
✅ **Responsive:** Se adapta al número de variables detectadas  

---

**Fecha de implementación:** 29 de noviembre de 2025
