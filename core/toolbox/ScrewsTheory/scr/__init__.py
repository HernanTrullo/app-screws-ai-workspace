"""
ScrewsTheory Toolbox
--------------------
Provides forward and inverse kinematics using screw theory.
Includes Paden-Kahan and Pardos-Gotor subproblems.
"""

# Forward Kinematics
try:
    from .forward_kinematic import (
        ForwardKinematicsPOE,
        ForwardKinematicDHParameter,
        extract_twist_parameters
    )
except ImportError:
    pass

# Inverse Kinematics - commented until implementation
# from .inverse_kinematic import (
#     ik_6dof_puma,
#     ik_6dof_ur,
#     ik_4dof_scara,
#     ik_4dof_endo,
#     ik_5dof_r700,
#     validate_ik_solution,
#     filter_valid_solutions
# )

# Paden-Kahan Subproblems - Phase 2
from .paden_kahan import (
    paden_kahan_one,
    paden_kahan_two,
    paden_kahan_three
)

# Pardos-Gotor Subproblems - Phase 3
from .pardos_gotor import (
    pardos_gotor_one,
    pardos_gotor_two,
    pardos_gotor_three,
    pardos_gotor_four,
    pardos_gotor_five,
    pardos_gotor_six,
    pardos_gotor_seven,
    pardos_gotor_eight
)

# Robot Configurations - Phase 4 (JSON-based)
from .robot_configs import (
    RobotConfig,
    get_robot_config,
    list_available_robots,
    load_robot_config_from_json,
    validate_robot_config,
    reload_configs
)

# Utilities - Phase 1
from .screws_utils import (
    joint2twist,
    expScrew,
    forward_kinematics_poe,
    intersect_lines_3d,
    axis2skew,
    expAxAng,
    tform2adjoint,
    geo_jacobian_s,
    tform2eul,
    validate_rotation_matrix,
    validate_homogeneous_matrix
)

try:
    from .utlis import joint2twist as joint2twist_legacy
except ImportError:
    pass

__all__ = [
    # Forward Kinematics
    'ForwardKinematicsPOE',
    'ForwardKinematicDHParameter',
    'extract_twist_parameters',
    # Inverse Kinematics
    'ik_6dof_puma',
    'ik_6dof_ur',
    'ik_4dof_scara',
    'ik_4dof_endo',
    'ik_5dof_r700',
    'validate_ik_solution',
    'filter_valid_solutions',
    # Paden-Kahan
    'paden_kahan_one',
    'paden_kahan_two',
    'paden_kahan_three',
    # Pardos-Gotor
    'pardos_gotor_one',
    'pardos_gotor_two',
    'pardos_gotor_three',
    'pardos_gotor_four',
    'pardos_gotor_five',
    'pardos_gotor_six',
    'pardos_gotor_seven',
    'pardos_gotor_eight',
    # Utils
    'joint2twist',
    'expScrew',
    'forward_kinematics_poe',
    'intersect_lines_3d',
    'axis2skew',
    'expAxAng',
    'tform2adjoint',
    'geo_jacobian_s',
    'tform2eul',
]
