"""Generic dataset discovery and MDN training controller."""

from pathlib import Path

from core.toolbox.IA.src.trainer import MDNTrainer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "data" / "data_articular_cartesiano"
GENERATED_MODELS_DIR = PROJECT_ROOT / "data" / "models" / "generated"


def get_available_datasets():
    """Return project datasets ordered by modification time."""
    if not DATASETS_DIR.exists():
        return []

    datasets = [
        {
            "filename": file_path.name,
            "path": str(file_path),
            "size": file_path.stat().st_size,
        }
        for file_path in DATASETS_DIR.glob("*.mat")
    ]
    datasets.sort(
        key=lambda item: Path(item["path"]).stat().st_mtime,
        reverse=True,
    )
    return datasets


def train_model(
    dataset_path,
    epochs=100,
    batch_size=256,
    lr=0.001,
    log_callback=None,
):
    """Train a generic IK MDN and store it outside the project root."""

    def log(message):
        print(message)
        if log_callback:
            log_callback(message)

    dataset_path = Path(dataset_path)
    log("=" * 60)
    log("Iniciando entrenamiento de modelo de IA")
    log(f"Dataset: {dataset_path.name}")
    log("=" * 60)

    import scipy.io as sio

    data = sio.loadmat(dataset_path)
    X = data["x"]
    Y = data["y"]

    log("Dataset cargado correctamente:")
    log(f"  Muestras: {X.shape[0]:,}")
    log(f"  Dimension entrada (pose): {X.shape[1]}")
    log(f"  Dimension salida (articulaciones): {Y.shape[1]}")
    log("")
    log("Configuracion de entrenamiento:")
    log(f"  Entrada: {X.shape[1]} componentes cartesianas")
    log(f"  Salida: q1, q2, ..., q{Y.shape[1]}")
    log(f"  Epocas: {epochs}")
    log(f"  Batch size: {batch_size}")
    log(f"  Learning rate: {lr}")
    log("=" * 60)
    log("")

    trainer = MDNTrainer(
        X=X,
        Y=Y,
        input_dim=X.shape[1],
        output_dim=Y.shape[1],
        num_mixtures=5,
        batch_size=batch_size,
        lr=lr,
    )

    log("Modelo creado exitosamente")
    log(f"Arquitectura: {X.shape[1]} -> 128 -> 128 -> {Y.shape[1]} (MDN)")
    log("")
    trainer.train(epochs=epochs, log_callback=log)

    GENERATED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = GENERATED_MODELS_DIR / "modelo_ik_entrenado.pth"
    trainer.save_model(str(model_path))

    log("")
    log("=" * 60)
    log("Entrenamiento completado exitosamente")
    log(f"Modelo guardado como: {model_path}")
    log("=" * 60)
    return str(model_path)
