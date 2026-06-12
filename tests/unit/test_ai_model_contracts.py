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

    for model_name in ("ENDO", "SCARA"):
        contract = registry.get_io_contract(model_name)
        q = np.arange(contract.output_dim, dtype=float)

        assert not contract.is_partial
        np.testing.assert_allclose(contract.expand_output(q), q)
