from core.robotics import RobotRepository
from core.toolbox.ScrewsTheory.scr.ik_solvers import filter_valid_solutions, ik_ur, solve_ik


def test_ur5_ik_uses_dedicated_solver_and_rich_filter_details():
    robot = RobotRepository().get("UR5")

    ur5_solutions = solve_ik("UR5", robot.hst0)
    direct_solutions = ik_ur(robot.hst0)

    assert ur5_solutions.shape == (8, 6)
    assert direct_solutions.shape == (8, 6)

    details = filter_valid_solutions(ur5_solutions, robot.hst0, "UR5", return_details=True)

    assert {
        "valid_solutions",
        "valid_mask",
        "position_errors",
        "orientation_errors",
        "status",
    }.issubset(details)
    assert details["position_errors"].shape == (8,)
    assert details["orientation_errors"].shape == (8,)
