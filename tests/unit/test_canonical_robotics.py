import numpy as np

from core.robotics import RobotRepository, fk_poe, space_jacobian


def test_repository_loads_canonical_robots():
    repo = RobotRepository()
    expected = {"PUMA", "UR", "SCARA", "ENDO", "R700"}

    assert expected.issubset(set(repo.list_robot_ids()))
    assert repo.get("UR5").id == "UR"

    for robot_id in expected:
        spec = repo.get(robot_id)
        assert repo.validate(robot_id) == []
        assert spec.twist.shape == (6, spec.dof)
        assert spec.joint_limits["lower"].shape == (spec.dof,)
        assert spec.joint_limits["upper"].shape == (spec.dof,)


def test_fk_home_and_space_jacobian_shapes():
    repo = RobotRepository()

    for robot_id in ["PUMA", "UR", "SCARA", "ENDO", "R700"]:
        robot = repo.get(robot_id)
        q_home = np.zeros(robot.dof)

        assert np.allclose(fk_poe(robot, q_home), robot.hst0)
        assert space_jacobian(robot, q_home).shape == (6, robot.dof)
