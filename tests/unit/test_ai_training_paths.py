from controller import controller_ia


def test_generic_training_paths_are_project_relative():
    assert controller_ia.DATASETS_DIR == (
        controller_ia.PROJECT_ROOT / "data" / "data_articular_cartesiano"
    )
    assert controller_ia.GENERATED_MODELS_DIR == (
        controller_ia.PROJECT_ROOT / "data" / "models" / "generated"
    )
    assert controller_ia.GENERATED_MODELS_DIR.parent != controller_ia.PROJECT_ROOT
