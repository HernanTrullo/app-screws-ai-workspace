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

## Legado Screws

`data/Screws_ik_version_final` queda tratado como referencia heredada para
comparacion y extraccion, no como API activa. El codigo canonico no importa
`core.toolbox.ScrewsTheory.scr.Screws_ik.screws_code`.

Nota Git: el repositorio muestra el antiguo gitlink `Screws_ik_version_final`
en raiz como eliminado y una copia normal bajo `data/Screws_ik_version_final`.
Antes de cerrar esta fase en commit conviene decidir si esa copia se registra
como archivo archivado o si se restaura el submodulo externo.
