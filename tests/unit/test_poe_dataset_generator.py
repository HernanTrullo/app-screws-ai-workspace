import numpy as np

from core.datasets import generate_poe_dataset
from core.robotics import RobotRepository


def test_poe_dataset_is_reproducible_and_manifested():
    robot = RobotRepository().get("SCARA")

    first = generate_poe_dataset(robot, num_samples=5, seed=42)
    second = generate_poe_dataset(robot, num_samples=5, seed=42)

    assert first.poses.shape == (5, 6)
    assert first.joints.shape == (5, robot.dof)
    np.testing.assert_allclose(first.poses, second.poses)
    np.testing.assert_allclose(first.joints, second.joints)
    assert first.manifest.robot_id == robot.id
    assert first.manifest.generator == "generate_poe_dataset"
    assert first.manifest.seed == 42
