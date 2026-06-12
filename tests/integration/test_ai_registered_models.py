import numpy as np
import pytest
import torch

from controller.controller_ia_models import ModelRegistry
from core.robotics import fk_poe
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


def test_predictor_defaults_to_checkpoint_specific_legacy_poe():
    registry = ModelRegistry()
    predictor = create_predictor("PUMA", use_refinement=False)
    legacy_robot = registry.get_legacy_robot_spec("PUMA")
    q = np.array([0.2, -0.4, 0.3])

    assert predictor.mgd_source == "legacy_identified_poe"
    assert predictor.kinematic_spec.id == "AI_LEGACY_PUMA"
    np.testing.assert_allclose(
        predictor.mgd_function(q),
        fk_poe(legacy_robot, q)[:3, 3],
    )

    result = predictor.predict(np.zeros(3), return_metrics=True)
    assert result["kinematics_source"] == "legacy_identified_poe"
    assert result["kinematic_spec_id"] == "AI_LEGACY_PUMA"


def test_default_refinement_targets_the_legacy_poe_geometry():
    legacy_robot = ModelRegistry().get_legacy_robot_spec("PUMA")
    target_q = np.array([0.25, -0.35, 0.4])
    target_position = fk_poe(legacy_robot, target_q)[:3, 3]
    predictor = create_predictor("PUMA", use_refinement=True)

    result = predictor.predict(target_position, return_metrics=True)

    assert result["refinement_used"]
    assert result["kinematics_source"] == "legacy_identified_poe"
    assert result["error_final_mm"] < result["error_initial_mm"]
    assert result["error_final_mm"] < 0.1
