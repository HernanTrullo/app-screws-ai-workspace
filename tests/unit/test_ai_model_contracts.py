import numpy as np

from controller.controller_ia_models import ModelRegistry


def test_registered_ai_contracts_match_architecture_dimensions():
    registry = ModelRegistry()

    for model_name in registry.list_available_models():
        config = registry.get_model_config(model_name)
        contract = registry.get_io_contract(model_name)
        architecture = config["architecture"]

        assert contract.input_dim == architecture["input_dim"]
        assert contract.output_dim == architecture["output_dim"]
        assert len(contract.output_joint_types) == contract.output_dim
        assert len(contract.output_units) == contract.output_dim
        assert contract.canonical_mapping_status == "diagnostic_only"


def test_partial_models_expand_to_canonical_joint_vectors():
    registry = ModelRegistry()

    expected = {
        "R700": (3, 5),
        "UR5": (4, 6),
        "PUMA": (3, 6),
    }
    for model_name, (output_dim, canonical_dof) in expected.items():
        contract = registry.get_io_contract(model_name)
        expanded = contract.expand_output(np.arange(output_dim, dtype=float))

        assert contract.is_partial
        assert expanded.shape == (canonical_dof,)
        np.testing.assert_allclose(
            expanded[list(contract.output_indices)],
            np.arange(output_dim, dtype=float),
        )


def test_full_models_preserve_joint_vector():
    registry = ModelRegistry()

    contract = registry.get_io_contract("ENDO")
    q = np.arange(contract.output_dim, dtype=float)

    assert not contract.is_partial
    np.testing.assert_allclose(contract.expand_output(q), q)


def test_scara_contract_maps_legacy_rrrp_order_to_canonical_rrpr_order():
    contract = ModelRegistry().get_io_contract("SCARA")
    legacy_q = np.array([0.1, 0.2, 0.3, 0.4])

    assert contract.output_joint_types == ("R", "R", "R", "P")
    assert contract.output_units == ("rad", "rad", "rad", "m")
    np.testing.assert_allclose(
        contract.expand_output(legacy_q),
        [0.1, 0.2, 0.4, 0.3],
    )


def test_registered_models_resolve_checkpoint_specific_robot_specs():
    registry = ModelRegistry()

    for model_name in registry.list_available_models():
        contract = registry.get_io_contract(model_name)
        robot = registry.get_legacy_robot_spec(model_name)

        assert robot.id == f"AI_LEGACY_{model_name}"
        assert robot.dof == contract.output_dim
        assert tuple(robot.joint_types) == contract.output_joint_types
        assert robot.metadata["equivalence_status"] == "geometry_mismatch"
