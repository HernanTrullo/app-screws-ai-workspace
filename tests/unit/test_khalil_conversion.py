import numpy as np
import pytest

from core.robotics import (
    KhalilModel,
    RobotRepository,
    fk_khalil,
    fk_poe,
    khalil_to_robot_spec,
    poe_to_khalil,
)


def test_khalil_to_poe_preserves_forward_kinematics():
    model = KhalilModel(
        id="TEST_3R",
        name="Test 3R",
        sigma=np.array([0, 0, 0]),
        alpha=np.array([0.0, np.pi / 2, -np.pi / 2]),
        d=np.array([0.2, 0.15, 0.1]),
        theta=np.array([0.1, -0.2, 0.3]),
        r=np.array([0.25, 0.0, 0.18]),
        tool_transform=np.array(
            [
                [1.0, 0.0, 0.0, 0.05],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.1],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )

    result = khalil_to_robot_spec(model, samples=20, seed=42)

    assert result.validated
    assert result.robot_spec is not None
    for q in (
        np.zeros(3),
        np.array([0.4, -0.7, 0.2]),
        np.array([-1.0, 0.1, 0.8]),
    ):
        np.testing.assert_allclose(
            fk_khalil(model, q),
            fk_poe(result.robot_spec, q),
            atol=1e-10,
        )


def test_poe_to_khalil_preserves_robot_axis_signs():
    robot = RobotRepository().get("SCARA")

    result = poe_to_khalil(robot, samples=20, seed=42)

    assert result.khalil_model is not None
    assert result.khalil_model.joint_types == robot.joint_types
    assert result.validated
    assert result.max_position_error <= 1e-8
    assert result.max_orientation_error <= 1e-8


def test_parallel_axes_are_reported_as_ambiguous():
    robot = RobotRepository().get("SCARA")

    result = poe_to_khalil(robot, samples=5, seed=42)

    assert result.ambiguities
    assert any("parallel" in ambiguity or "coincident" in ambiguity for ambiguity in result.ambiguities)


@pytest.mark.parametrize("robot_id", ["PUMA", "UR", "SCARA", "ENDO", "R700"])
def test_poe_to_khalil_validates_all_canonical_robots(robot_id):
    robot = RobotRepository().get(robot_id)

    result = poe_to_khalil(robot, samples=100, seed=42, tolerance=1e-8)

    assert result.validated, (
        robot_id,
        result.max_position_error,
        result.max_orientation_error,
        result.warnings,
        result.ambiguities,
    )
