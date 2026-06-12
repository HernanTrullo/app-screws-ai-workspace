import numpy as np

from core.robotics import RobotRepository, analyze_configuration, fk_poe, space_jacobian


def test_configuration_analysis_uses_canonical_screws_jacobian():
    robot = RobotRepository().get("PUMA")
    q = np.linspace(-0.2, 0.3, robot.dof)

    analysis = analyze_configuration(robot, q)

    np.testing.assert_allclose(analysis.pose, fk_poe(robot, q))
    np.testing.assert_allclose(analysis.jacobian, space_jacobian(robot, q))
    assert analysis.joint_positions.shape == (3, robot.dof + 1)
    assert analysis.joint_axes.shape == (3, robot.dof)
    assert analysis.manipulability.jacobian_frame == "space"
