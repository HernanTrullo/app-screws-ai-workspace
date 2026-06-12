import numpy as np

from controller.controller_ia_models import ModelRegistry
from core.robotics import (
    RobotRepository,
    audit_legacy_model,
    get_legacy_model_profile,
    list_legacy_model_profiles,
)
from core.robotics.equivalence import (
    apply_rigid_transform,
    fit_rigid_transform,
    iter_type_compatible_mappings,
)


def test_legacy_profiles_match_registered_checkpoint_dimensions():
    registry = ModelRegistry()

    assert set(list_legacy_model_profiles()) == set(registry.list_available_models())
    for model_id in registry.list_available_models():
        profile = get_legacy_model_profile(model_id)
        contract = registry.get_io_contract(model_id)

        assert profile.dof == contract.output_dim
        assert len(profile.lower_limits) == profile.dof
        assert len(profile.upper_limits) == profile.dof
        assert len(profile.canonical_candidate_indices) >= profile.dof


def test_rigid_alignment_recovers_known_frame_transform():
    source = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    target = (rotation @ source.T).T + np.array([0.4, -0.2, 0.7])

    transform = fit_rigid_transform(source, target)

    np.testing.assert_allclose(apply_rigid_transform(transform, source), target, atol=1e-12)


def test_scara_mapping_search_preserves_joint_types():
    profile = get_legacy_model_profile("SCARA")
    robot = RobotRepository().get("SCARA")
    mappings = list(iter_type_compatible_mappings(profile, robot))

    assert mappings
    for mapping in mappings:
        for source, target in enumerate(mapping.canonical_indices):
            assert profile.joint_types[source] == robot.joint_types[target]
    assert all(mapping.canonical_indices[3] == 2 for mapping in mappings)


def test_audit_is_deterministic_and_returns_finite_metrics():
    first = audit_legacy_model("PUMA", samples=6, seed=42, optimize_offsets=False)
    second = audit_legacy_model("PUMA", samples=6, seed=42, optimize_offsets=False)

    assert first.classification == second.classification
    assert first.mapping == second.mapping
    assert np.isfinite(first.direct_position_rms)
    assert np.isfinite(first.aligned_position_rms)
    np.testing.assert_allclose(first.alignment_transform, second.alignment_transform)
