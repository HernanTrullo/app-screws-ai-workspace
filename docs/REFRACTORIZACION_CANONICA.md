# Refactorizacion Canonica de Robotica

## Estado implementado

- La API canonica inicia en `core.robotics`.
- `RobotRepository` carga PUMA, UR/UR5, SCARA, ENDO y R700 desde `data/robots/robot_configs.json`.
- `RobotSpec` normaliza ejes, puntos, tipos articulares, twists, `hst0` y limites articulares.
- `fk_poe(robot, q)` y `space_jacobian(robot, q)` usan Screws/POE como fuente principal.
- `solve_ik("UR5", pose)` usa un solver UR dedicado basado en PG5, PG3, PG8 y PK1.

## Manipulabilidad

La manipulabilidad principal se calcula desde el Jacobiano geometrico espacial:

```text
TwMag = vstack([twist_matrix, q])
J_s = geo_jacobian_s(TwMag)
```

Para robots con menos de 6 DOF efectivos, la medida por defecto es
`yoshikawa_active`: producto de los valores singulares no nulos del Jacobiano
reducido a filas activas. Cada `ManipulabilityResult` registra valor, metodo,
filas activas, valores singulares, tolerancia SVD, dimension efectiva y marco
del Jacobiano.

Los valores crudos no deben compararse entre robots sin declarar tarea
cartesiana: posicion, orientacion o espacio completo.

Referencias metodologicas:

- Yoshikawa, T. (1985). Manipulability of robotic mechanisms.
- Lynch, K. M. y Park, F. C. Modern Robotics, seccion 5.4.

## Datasets

La generacion DH conserva compatibilidad con la GUI, pero ahora puede producir
un `DatasetManifest` reproducible con robot, generador, convencion, tamano,
rangos articulares, semilla, columnas de pose y columnas articulares.

Las variables simbolicas requieren rangos explicitos mediante `custom_ranges`.
El guardado `.mat` puede incluir `manifest_json`.

La ruta canonica para nuevos experimentos es `generate_poe_dataset(robot, ...)`.
Esta funcion muestrea los limites de `RobotSpec`, calcula cada pose con
`fk_poe` y devuelve datos mas manifiesto sin escribir archivos. El adaptador
`save_dataset_mat` concentra el guardado.

## GUI cientifica

La aplicacion principal usa un shell lateral con contexto global de robot:

- Screws: FK, IK, Jacobiano espacial, SVD, manipulabilidad y esqueleto 3D.
- IA: Dataset, configuracion de modelos, entrenamiento y evaluacion.
- Tradicional: tabla Khalil-Kleinfinger editable y comparacion FK con POE.
- Configuracion: diagnostico del robot y registro canonico activos.

El estado comun expone robot, DOF, convencion, modelo, progreso, advertencias y
tiempo. Las operaciones largas usan workers que publican eventos en colas; solo
el hilo principal consume esas colas mediante `after()`.

El sistema visual usa `ttkbootstrap` con tema claro `flatly` y conserva un
fallback `ttk/clam` para entornos sin la dependencia.

## Conversion Khalil-POE

La convencion activa es:

```text
RotX(alpha) TransX(d) RotZ(theta) TransZ(r)
```

`khalil_to_robot_spec` reconstruye ejes espaciales, puntos, twists y `hst0`.
`poe_to_khalil` selecciona marcos deterministas mediante normales comunes y
reporta ejes paralelos, coincidentes y el gauge geometrico de juntas
prismaticas como ambiguedades explicitas.

Toda conversion se valida con FK sobre 100 configuraciones, semilla 42 y
tolerancia `1e-8`. La sincronizacion de la tabla Tradicional se habilita solo
si esa validacion pasa.

## Verificacion del rediseño

- PUMA, UR, SCARA, ENDO y R700 pasan POE -> Khalil con 100 configuraciones.
- La construccion GUI abre los cuatro workspaces sin entrar al `mainloop`.
- La prueba GUI espera la conversion asincrona y comprueba su validacion.
- Los modulos nuevos no contienen emojis ni texto con mojibake.

## Legado Screws

`data/Screws_ik_version_final` queda tratado como referencia heredada para
comparacion y extraccion, no como API activa. El codigo canonico no importa
`core.toolbox.ScrewsTheory.scr.Screws_ik.screws_code`.

## Legado IA

Los checkpoints de `data/entrenamientos` conservan sus MGD historicas mediante
`LegacyModelProfile`. La auditoria reproducible de permutaciones, signos,
offsets y marcos se documenta en
`docs/AUDITORIA_EQUIVALENCIA_IA_POE.md`.

Los checkpoints genericos anteriores al registro se conservan en
`data/models/legacy`, con hashes documentados. Los modelos creados desde la GUI
se escriben en `data/models/generated`, que se trata como salida reproducible y
no se versiona. Los analisis manuales viven en `scripts/analysis` y los
diagnosticos en `scripts/diagnostics`.

La primera comparacion clasifica los cinco modelos como `geometry_mismatch`
respecto a los `RobotSpec` actuales. Esto no invalida los resultados
historicos, pero impide usar `fk_poe` como refinador de esos checkpoints sin
una equivalencia validada.

La FK de cada entrenamiento fue convertida por ingenieria inversa a un POE
propio y validada con errores numericos menores a `2e-10 m`. Estos POE se
materializan como `RobotSpec` con identificadores `AI_LEGACY_<modelo>`.

El predictor IA usa por defecto ese `RobotSpec` heredado para el refinamiento.
La interfaz muestra separadamente el error del modelo de entrenamiento y el
error diagnostico contra el robot POE canonico. Ninguna proyeccion entre ambos
se presenta como equivalencia validada.

Nota Git: `data/Screws_ik_version_final` se conserva como snapshot archivado
normal, no como submodulo. Su origen y commit base estan documentados en
`data/Screws_ik_version_final/LEGACY_SNAPSHOT.md`. La metadata Git anidada se
mantiene solo como respaldo local ignorado y el codigo canonico no depende de
este directorio.
