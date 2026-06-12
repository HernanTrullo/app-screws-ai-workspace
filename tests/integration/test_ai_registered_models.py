import numpy as np
import pytest
import torch

from controller.controller_ia_models import ModelRegistry
from core.toolbox.IA.src.predictor import create_predictor


def test_registered_model_weights_follow_declared_io_contracts():
    registry = ModelRegistry()

    for model_name in registry.list_available_models():
        contract = registry.get_io_contract(model_name)
        config = registry.get_model_config(model_name)
        mixtures = config["architecture"]["num_mixtures"]
        model = registry.load_model(model_name)
        dtype = next(model.parameters()).dtype

        with torch.no_grad():
            pi, mu, sigma = model(
                torch.zeros(1, contract.input_dim, dtype=dtype)
            )

        assert pi.shape == (1, mixtures)
        assert mu.shape == (1, mixtures, contract.output_dim)
        assert sigma.shape == (1, mixtures, contract.output_dim)


def test_ur5_predictor_uses_six_cartesian_inputs_and_four_trained_joints():
    predictor = create_predictor(
        "UR5",
        mgd_function=lambda _q: np.zeros(3),
        use_refinement=False,
    )

    with pytest.raises(ValueError, match="x, y, z, rz, ry, rx"):
        predictor.predict(np.zeros(3))

    result = predictor.predict(np.zeros(6), return_metrics=True)

    assert result["q_predicted"].shape == (4,)
    assert predictor.io_contract.expand_output(result["q_predicted"]).shape == (6,)
