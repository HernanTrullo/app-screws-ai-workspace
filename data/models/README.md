# Model Storage

This directory separates model artifacts by provenance.

## `legacy/`

Historical generic checkpoints created before the robot model registry was
introduced. They are preserved for traceability, but are not loaded by
`ModelRegistry`.

| Checkpoint | SHA-256 |
|---|---|
| `legacy/modelo_entrenado.pth` | `536CF440BCE05B03DC94C7F05D5AC64F16998CEF50A205BEC83170DDECD59998` |
| `legacy/modelo_ik_entrenado.pth` | `A113429271A6E81285B04704A635B9EC30EADE7F9C67241874F6034102668EC4` |

## `generated/`

Runtime output for models trained from the GUI or `controller_ia.train_model`.
This directory is ignored by Git because its checkpoints are reproducible
artifacts.

Robot-specific validated checkpoints remain under `data/entrenamientos/<robot>`
and are declared in `data/entrenamientos/robot_models_registry.json`.
