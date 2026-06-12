# Auditoria de Equivalencia entre Entrenamientos IA y POE

## Objetivo

Determinar si las MGD usadas por los checkpoints historicos representan los
mismos robots que `RobotSpec`, considerando diferencias que no implican una
geometria distinta:

- permutacion de articulaciones compatibles;
- cambio de signo articular;
- offset constante de cero articular;
- transformacion rigida del marco base;
- transformacion fija de herramienta cuando existe pose completa.

Los archivos de `data/entrenamientos` no se modifican. Cada experimento se
describe mediante un `LegacyModelProfile` reproducible.

## Implementacion

- Perfiles heredados: `core/robotics/legacy_kinematics.py`.
- Auditor: `core/robotics/equivalence.py`.
- Pruebas unitarias: `tests/unit/test_legacy_equivalence_audit.py`.
- Regresion comparativa: `tests/regression/test_legacy_poe_equivalence.py`.

La busqueda de offsets es coordenada y acotada. Evalua desplazamientos
angulares alrededor de multiplos de `pi/2` y los refina hasta `pi/8`; para
juntas prismaticas utiliza pasos equivalentes en metros. No usa una
optimizacion continua sin limite.

## Resultado Inicial

Ejecucion con 8 configuraciones por robot, semilla 42:

| Robot | Clasificacion | RMS directo | RMS tras alinear base |
|---|---|---:|---:|
| PUMA | `geometry_mismatch` | 0.7749 m | 0.3120 m |
| R700 | `geometry_mismatch` | 0.8347 m | 0.0481 m |
| UR5 | `geometry_mismatch` | 1.1651 m | 0.0597 m |
| ENDO | `geometry_mismatch` | 0.7451 m | 0.4570 m |
| SCARA | `geometry_mismatch` | 0.7138 m | 0.0984 m |

La ejecucion completa termino en 12.45 segundos.

## Ingenieria Inversa FK a POE

Se aplico una segunda prueba independiente. Para cada MGD historica se
extrajeron directamente:

```text
M = FK(0)
S_i^ = (d FK / d q_i)|_0 inv(M)
FK_POE(q) = exp(S_1^ q_1) ... exp(S_n^ q_n) M
```

La reconstruccion se valido tanto con exponenciales matriciales como con
`forward_kinematics_poe` del proyecto.

| Robot | RMS posicion FK heredada vs POE extraido | RMS orientacion |
|---|---:|---:|
| PUMA | 4.61e-11 m | 9.42e-9 rad |
| R700 | 4.28e-11 m | 9.42e-9 rad |
| UR5 | 1.87e-10 m | 1.33e-8 rad |
| ENDO | 2.11e-13 m | 1.69e-8 rad |
| SCARA | 1.98e-13 m | 9.42e-9 rad |

Por tanto, las cinco MGD heredadas son representables mediante Screws/POE.
La discrepancia no procede del metodo POE, sino de los parametros geometricos,
marcos home, ejes u orden articular cargados actualmente en `RobotSpec`.

Diferencias home respecto al registro canonico:

| Robot | Posicion home | Orientacion home |
|---|---:|---:|
| PUMA | 0.2735 m | 90 grados |
| R700 | 1.2379 m | 0 grados |
| UR5 | 0.5276 m | 180 grados |
| ENDO | 0.7036 m | 90 grados |
| SCARA | 0.1953 m | 180 grados |

La estructura recuperada tambien aclara varios casos:

- PUMA heredado: cadena reducida `Rz-Ry-Ry`.
- R700 heredado: cadena reducida `Rz-Ry-Ry`; no utiliza q4 ni q5.
- UR5 heredado: cadena reducida de cuatro juntas `Rz-Ry-Ry-Ry`.
- ENDO heredado: `R-R-R-P-P`, con ambas prismaticas colineales.
- SCARA heredado: `Rz-Rz-Rz-Pz`, mientras el RobotSpec actual declara
  `R-R-P-R`.

## Interpretacion

La evidencia descarta que la diferencia observada sea solamente un cambio
directo de marco o de cero articular dentro de la busqueda realizada.

Esto no demuestra que los checkpoints sean incorrectos. Demuestra que:

1. Los checkpoints son coherentes con sus MGD historicas.
2. No deben refinarse directamente con `fk_poe(RobotSpec)` mientras no exista
   una equivalencia validada.
3. Los errores historicos deben reportarse contra la MGD que genero el
   dataset.
4. La comparacion contra POE debe presentarse como una validacion externa
   adicional.

R700 y UR5 son candidatos para una segunda revision geometrica porque sus
errores alineados son mucho menores que los de PUMA y ENDO. Pueden existir
parametros dimensionales, herramientas o definiciones de punto terminal
distintas que la auditoria general no conoce.

SCARA confirma una incompatibilidad estructural importante: el entrenamiento
usa el orden `R, R, R, P`, mientras el RobotSpec actual declara `R, R, P, R`.

## Evidencia de interfaz UR5

La captura historica del caso UR5 se conserva en
[`assets/ur5_ai_six_input_example.png`](assets/ur5_ai_six_input_example.png).
Muestra que el checkpoint recibe seis componentes cartesianas
`x, y, z, rx, ry, rz`, pero devuelve solamente cuatro articulaciones
entrenadas. Este contrato parcial se mantiene explicito en
`robot_models_registry.json`; las dos articulaciones restantes no deben
inferirse como salidas aprendidas.

## Limites

- Ocho configuraciones sirven para diagnostico, no para certificacion.
- La busqueda de offsets es discreta y deliberadamente acotada.
- Una alineacion de puntos no reemplaza una comparacion completa de poses y
  Jacobianos.
- Los perfiles UR5 y ENDO reciben orientacion, pero sus pruebas historicas
  refinan solamente posicion.
- Los scripts disponibles pueden no ser exactamente los que generaron todos
  los checkpoints; por eso el registro debe conservar procedencia y hash.

## Integracion Aplicada

Los POE identificados se materializan como `RobotSpec` mediante
`build_legacy_robot_spec` y se almacenan en memoria mediante
`LegacyRobotRepository`.

Cada entrada de `robot_models_registry.json` declara ahora:

- tipos y unidades de las salidas articulares;
- perfil POE heredado asociado;
- robot canonico de referencia;
- estado de equivalencia;
- tarea usada por el refinamiento.

El predictor resuelve automaticamente el `RobotSpec` heredado cuando no recibe
una FK explicita. El refinamiento se ejecuta con `fk_poe` sobre ese modelo.

La GUI presenta dos resultados separados:

1. Error legado: calculado con el POE identificado desde la FK de entrenamiento.
2. Error canonico: comparacion diagnostica, marcada como no equivalente.

Para SCARA, el contrato registra la salida heredada `R,R,R,P` y la proyeccion
tipada al orden canonico `R,R,P,R` mediante indices `[0,1,3,2]`.

## Trabajo Pendiente

1. Guardar hash y procedencia exacta de cada checkpoint.
2. Evaluar checkpoints sin filtrar outliers.
3. Comparar Jacobianos heredados y canonicos por tarea.
4. Crear nuevos checkpoints sobre datasets POE canonicos.
