import numpy as np
import pytest

from core.robotics import (
    build_legacy_robot_spec,
    fk_poe,
    get_legacy_model_profile,
    reverse_engineer_poe,
    validate_reverse_engineered_poe,
)


@pytest.mark.parametrize("model_id", ["PUMA", "R700", "UR5", "ENDO", "SCARA"])
def test_reverse_engineering_extracts_one_twist_per_legacy_joint(model_id):
    profile = get_legacy_model_profile(model_id)
    identified = reverse_engineer_poe(profile)

    assert identified.home_pose.shape == (4, 4)
    assert identified.twists.shape == (6, profile.dof)
    assert identified.generators.shape == (4, 4, profile.dof)
    assert identified.axes.shape == (3, profile.dof)
    assert identified.points.shape == (3, profile.dof)
    assert np.all(np.isfinite(identified.twists))
    assert max(identified.derivative_residuals) < 1e-7


@pytest.mark.parametrize("model_id", ["PUMA", "R700", "UR5", "ENDO", "SCARA"])
def test_identified_poe_reconstructs_legacy_fk(model_id):
    identified, validation = validate_reverse_engineered_poe(
        model_id,
        samples=12,
        seed=42,
    )
    profile = get_legacy_model_profile(model_id)
    for q in profile.sample(5, seed=7):
        expected = profile.pose_fk(q)
        np.testing.assert_allclose(
            identified.fk_with_project_toolbox(q),
            expected,
            atol=1e-7,
        )

    assert validation.position_rms < 1e-7
    assert validation.orientation_rms < 1e-7


@pytest.mark.parametrize("model_id", ["PUMA", "R700", "UR5", "ENDO", "SCARA"])
def test_materialized_legacy_robot_spec_preserves_training_fk(model_id):
    profile = get_legacy_model_profile(model_id)
    robot = build_legacy_robot_spec(profile)

    for q in profile.sample(5, seed=11):
        np.testing.assert_allclose(
            fk_poe(robot, q),
            profile.pose_fk(q),
            atol=1e-7,
        )
