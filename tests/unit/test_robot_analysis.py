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
    assert analysis.joint_axis_origins.shape == (3, robot.dof)
    assert analysis.prismatic_displacements.shape == (3, robot.dof)
    assert analysis.manipulability.jacobian_frame == "space"


def test_scara_prismatic_joint_moves_parallel_to_screw_axis():
    robot = RobotRepository().get("SCARA")
    q_home = np.zeros(robot.dof, dtype=float)
    q_displaced = q_home.copy()
    q_displaced[2] = 0.2

    home = analyze_configuration(robot, q_home)
    displaced = analyze_configuration(robot, q_displaced)

    axis = displaced.joint_axes[:, 2]
    carriage_delta = displaced.joint_positions[:, 2] - home.joint_positions[:, 2]
    tcp_delta = displaced.joint_positions[:, -1] - home.joint_positions[:, -1]

    np.testing.assert_allclose(
        displaced.joint_axis_origins[:, 2],
        home.joint_axis_origins[:, 2],
        atol=1e-12,
    )
    np.testing.assert_allclose(carriage_delta, axis * q_displaced[2], atol=1e-12)
    np.testing.assert_allclose(np.cross(carriage_delta, axis), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(tcp_delta, axis), 0.0, atol=1e-12)
