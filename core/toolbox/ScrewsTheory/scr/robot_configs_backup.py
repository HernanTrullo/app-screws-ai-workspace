"""
Robot Configurations for Screw Theory IK

This module defines the kinematic parameters for different robot manipulators
using the Product of Exponentials (POE) formulation with screw theory.

Author: Hernan Trullo
License: GNU Lesser General Public License v3.0
Date: November 2025
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from .screws_utils import joint2twist


@dataclass
class RobotConfig:
    """
    Configuration parameters for a robot manipulator.
    
    Attributes
    ----------
    name : str
        Robot identifier (e.g., "PUMA", "UR5", "SCARA")
    n_joints : int
        Number of joints
    joint_types : List[str]
        Type of each joint: 'rot' for revolute, 'tra' for prismatic
    axes : np.ndarray, shape (3, n_joints)
        Axis direction for each joint
    points : np.ndarray, shape (3, n_joints)
        Point on each joint axis
    twist : np.ndarray, shape (6, n_joints)
        Twist matrix for all joints
    hst0 : np.ndarray, shape (4, 4)
        Home configuration transformation matrix
    joint_limits : List[Tuple[float, float]]
        Min/max limits for each joint (radians or meters)
    characteristic_points : dict
        Named characteristic points (e.g., 'po', 'pk', 'pr', 'pf', 'pp')
    description : str
        Brief description of the robot
    """
    name: str
    n_joints: int
    joint_types: List[str]
    axes: np.ndarray
    points: np.ndarray
    twist: np.ndarray
    hst0: np.ndarray
    joint_limits: List[Tuple[float, float]]
    characteristic_points: dict
    description: str = ""
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        assert self.n_joints == len(self.joint_types), \
            f"n_joints ({self.n_joints}) != len(joint_types) ({len(self.joint_types)})"
        assert self.axes.shape == (3, self.n_joints), \
            f"axes shape {self.axes.shape} != (3, {self.n_joints})"
        assert self.points.shape == (3, self.n_joints), \
            f"points shape {self.points.shape} != (3, {self.n_joints})"
        assert self.twist.shape == (6, self.n_joints), \
            f"twist shape {self.twist.shape} != (6, {self.n_joints})"
        assert self.hst0.shape == (4, 4), \
            f"hst0 shape {self.hst0.shape} != (4, 4)"
        assert len(self.joint_limits) == self.n_joints, \
            f"len(joint_limits) ({len(self.joint_limits)}) != n_joints ({self.n_joints})"


def create_puma_config() -> RobotConfig:
    """
    Create configuration for PUMA-like 6DOF robot (IRB120 style).
    
    Returns
    -------
    RobotConfig
        PUMA robot configuration
    
    Notes
    -----
    This robot has 6 revolute joints (6R configuration).
    Expected to have 8 IK solutions due to redundancy.
    """
    n = 6
    
    # Characteristic points
    po = np.array([0.0, 0.0, 0.0])
    pk = np.array([0.0, 0.0, 0.290])
    pr = np.array([0.0, 0.0, 0.630])
    pf = np.array([0.302, 0.0, 0.630])
    
    # Axes
    axis_x = np.array([1.0, 0.0, 0.0])
    axis_y = np.array([0.0, 1.0, 0.0])
    axis_z = np.array([0.0, 0.0, 1.0])
    
    points = np.column_stack((po, pk, pr, pf, pf, pf))
    joint_types = ['rot'] * n
    axes = np.column_stack((axis_z, axis_y, axis_y, axis_x, axis_y, -axis_z))
    
    # Build twist matrix
    twist = joint2twist(axes[:, 0], points[:, 0], joint_types[0])
    for i in range(1, n):
        twist_i = joint2twist(axes[:, i], points[:, i], joint_types[i])
        twist = np.column_stack((twist, twist_i))
    
    # Home transformation
    hst0 = np.array([[0, 0, -1, 0.302],
                     [0, 1,  0, 0.0],
                     [1, 0,  0, 0.63],
                     [0, 0,  0, 1.0]])
    
    # Joint limits
    joint_limits = [(-np.pi, np.pi)] * n
    
    characteristic_points = {
        'po': po,
        'pk': pk,
        'pr': pr,
        'pf': pf
    }
    
    return RobotConfig(
        name="PUMA",
        n_joints=n,
        joint_types=joint_types,
        axes=axes,
        points=points,
        twist=twist,
        hst0=hst0,
        joint_limits=joint_limits,
        characteristic_points=characteristic_points,
        description="PUMA-like 6DOF robot (IRB120 style), 6R configuration with 8 IK solutions"
    )


def create_ur_config() -> RobotConfig:
    """
    Create configuration for Universal Robots UR5-like 6DOF robot.
    
    Returns
    -------
    RobotConfig
        UR robot configuration
    
    Notes
    -----
    This robot has 6 revolute joints with characteristic UR geometry.
    Expected to have 8 IK solutions.
    """
    n = 6
    
    # Characteristic points
    po = np.array([0, 0, 0])
    pk = np.array([0, 0, 0.1625])
    pr = np.array([0.425, 0, 0.1625])
    pf = np.array([0.817, 0.1333, 0.1625])
    pg = np.array([0.817, 0.1333, 0.0628])
    pp = np.array([0.817, 0.2333, 0.0628])
    
    # Axes
    axis_x = np.array([1, 0, 0])
    axis_y = np.array([0, 1, 0])
    axis_z = np.array([0, 0, 1])
    
    points = np.column_stack([po, pk, pr, pf, pg, pp])
    joint_types = ['rot'] * n
    axes = np.column_stack([axis_z, axis_y, axis_y, axis_y, -axis_z, axis_y])
    
    # Build twist matrix
    twist = joint2twist(axes[:, 0], points[:, 0], joint_types[0])
    for i in range(1, n):
        twist_i = joint2twist(axes[:, i], points[:, i], joint_types[i])
        twist = np.column_stack((twist, twist_i))
    
    # Home transformation
    hst0 = np.array([[-1, 0, 0, 0.817],
                     [ 0, 0, 1, 0.2333],
                     [ 0, 1, 0, 0.0628],
                     [ 0, 0, 0, 1]])
    
    # Joint limits
    joint_limits = [(-np.pi, np.pi)] * n
    
    characteristic_points = {
        'po': po,
        'pk': pk,
        'pr': pr,
        'pf': pf,
        'pg': pg,
        'pp': pp
    }
    
    return RobotConfig(
        name="UR",
        n_joints=n,
        joint_types=joint_types,
        axes=axes,
        points=points,
        twist=twist,
        hst0=hst0,
        joint_limits=joint_limits,
        characteristic_points=characteristic_points,
        description="Universal Robots UR5-like 6DOF robot with 8 IK solutions"
    )


def create_scara_config() -> RobotConfig:
    """
    Create configuration for SCARA 4DOF robot (RRTΘ).
    
    Returns
    -------
    RobotConfig
        SCARA robot configuration
    
    Notes
    -----
    This robot has 2 revolute joints, 1 prismatic, and 1 revolute (RRTΘ).
    Expected to have 2-4 IK solutions depending on configuration.
    """
    n = 4
    
    # Characteristic points
    po = np.array([0.0, 0.0, 0.0])
    pr = np.array([0.4, 0.0, 0.0])
    pf = np.array([0.65, 0.0, 0.0])
    pp = np.array([0.65, 0.125, 0.0])
    
    # Axes
    axis_y = np.array([0.0, 1.0, 0.0])
    
    points = np.column_stack([po, pr, pf, pp])
    joint_types = ['rot', 'rot', 'tra', 'rot']
    axes = np.column_stack([axis_y, axis_y, axis_y, -axis_y])
    
    # Build twist matrix
    twist = joint2twist(axes[:, 0], points[:, 0], joint_types[0])
    for i in range(1, n):
        twist_i = joint2twist(axes[:, i], points[:, i], joint_types[i])
        twist = np.column_stack((twist, twist_i))
    
    # Home transformation
    hst0 = np.array([[-1, 0, 0, 0.65],
                     [ 0, 0,-1, 0.125],
                     [ 0,-1, 0, 0.0],
                     [ 0, 0, 0, 1.0]])
    
    # Joint limits
    joint_limits = [
        (-np.pi, np.pi),  # θ1
        (-np.pi, np.pi),  # θ2
        (0, 0),           # d3 (prismatic, set to 0 in original)
        (-np.pi, np.pi)   # θ4
    ]
    
    characteristic_points = {
        'po': po,
        'pr': pr,
        'pf': pf,
        'pp': pp
    }
    
    return RobotConfig(
        name="SCARA",
        n_joints=n,
        joint_types=joint_types,
        axes=axes,
        points=points,
        twist=twist,
        hst0=hst0,
        joint_limits=joint_limits,
        characteristic_points=characteristic_points,
        description="SCARA 4DOF robot (RRTΘ) with 2-4 IK solutions"
    )


def create_endo_config() -> RobotConfig:
    """
    Create configuration for Endoscopic 4DOF robot (RRRT).
    
    Returns
    -------
    RobotConfig
        ENDO robot configuration
    
    Notes
    -----
    This robot has 3 revolute joints and 1 prismatic (RRRT).
    Expected to have 4 IK solutions.
    """
    n = 4
    D3 = 0.45
    
    # Characteristic points
    po = np.array([0, 0, 0])
    pf = np.array([0, -D3, 0])
    pp = np.array([0, -D3, D3])
    
    # Axes
    axis_x = np.array([1, 0, 0])
    axis_y = np.array([0, 1, 0])
    axis_z = np.array([0, 0, 1])
    
    points = np.column_stack([po, po, pf, pf])
    joint_types = ['rot', 'rot', 'rot', 'tra']
    axes = np.column_stack([axis_z, axis_y, axis_y, axis_z])
    
    # Build twist matrix
    twist = joint2twist(axes[:, 0], points[:, 0], joint_types[0])
    for i in range(1, n):
        twist_i = joint2twist(axes[:, i], points[:, i], joint_types[i])
        twist = np.column_stack((twist, twist_i))
    
    # Home transformation
    hst0 = np.array([[1, 0, 0, 0],
                     [0, 1, 0, -D3],
                     [0, 0, 1, D3],
                     [0, 0, 0, 1]])
    
    # Joint limits
    joint_limits = [
        (-np.pi, np.pi),  # θ1
        (-np.pi, np.pi),  # θ2
        (-np.pi, np.pi),  # θ3
        (-0.5, 0.5)       # d4 (prismatic)
    ]
    
    characteristic_points = {
        'po': po,
        'pf': pf,
        'pp': pp
    }
    
    return RobotConfig(
        name="ENDO",
        n_joints=n,
        joint_types=joint_types,
        axes=axes,
        points=points,
        twist=twist,
        hst0=hst0,
        joint_limits=joint_limits,
        characteristic_points=characteristic_points,
        description="Endoscopic 4DOF robot (RRRT) with 4 IK solutions"
    )


def create_r700_config() -> RobotConfig:
    """
    Create configuration for R700 5DOF robot (RRRR + R).
    
    Returns
    -------
    RobotConfig
        R700 robot configuration
    
    Notes
    -----
    This robot has 5 revolute joints (5R configuration).
    Expected to have 8 IK solutions due to PG7 subproblem structure.
    """
    n = 5
    D3 = 0.45
    D4 = 0.45
    
    # Characteristic points
    po = np.array([0, 0, 0])
    pf = np.array([0, 0, D3])
    pp = np.array([0, 0, D3 + D4])
    
    # Axes
    axis_x = np.array([1, 0, 0])
    axis_y = np.array([0, 1, 0])
    axis_z = np.array([0, 0, 1])
    
    points = np.column_stack([po, po, pf, pp, pp])
    joint_types = ['rot'] * n
    axes = np.column_stack([axis_z, axis_y, axis_y, axis_y, axis_z])
    
    # Build twist matrix
    twist = joint2twist(axes[:, 0], points[:, 0], joint_types[0])
    for i in range(1, n):
        twist_i = joint2twist(axes[:, i], points[:, i], joint_types[i])
        twist = np.column_stack((twist, twist_i))
    
    # Home transformation
    hst0 = np.array([[1, 0, 0, 0],
                     [0, 1, 0, 0],
                     [0, 0, 1, D3 + D4],
                     [0, 0, 0, 1]])
    
    # Joint limits
    joint_limits = [(-np.pi, np.pi)] * n
    
    characteristic_points = {
        'po': po,
        'pf': pf,
        'pp': pp
    }
    
    return RobotConfig(
        name="R700",
        n_joints=n,
        joint_types=joint_types,
        axes=axes,
        points=points,
        twist=twist,
        hst0=hst0,
        joint_limits=joint_limits,
        characteristic_points=characteristic_points,
        description="R700 5DOF robot (5R) with 8 IK solutions using PG7"
    )


# Registry of available robots
ROBOT_CONFIGS = {
    'PUMA': create_puma_config,
    'UR': create_ur_config,
    'SCARA': create_scara_config,
    'ENDO': create_endo_config,
    'R700': create_r700_config
}


def get_robot_config(robot_name: str) -> RobotConfig:
    """
    Get robot configuration by name.
    
    Parameters
    ----------
    robot_name : str
        Name of the robot ('PUMA', 'UR', 'SCARA', 'ENDO', 'R700')
    
    Returns
    -------
    RobotConfig
        Robot configuration object
    
    Raises
    ------
    ValueError
        If robot_name is not in the registry
    
    Examples
    --------
    >>> config = get_robot_config('PUMA')
    >>> print(config.name, config.n_joints)
    PUMA 6
    """
    if robot_name not in ROBOT_CONFIGS:
        available = ', '.join(ROBOT_CONFIGS.keys())
        raise ValueError(f"Robot '{robot_name}' not found. Available: {available}")
    
    return ROBOT_CONFIGS[robot_name]()


def list_available_robots() -> List[str]:
    """
    Get list of available robot configurations.
    
    Returns
    -------
    List[str]
        Names of available robots
    """
    return list(ROBOT_CONFIGS.keys())


__all__ = [
    'RobotConfig',
    'get_robot_config',
    'list_available_robots',
    'create_puma_config',
    'create_ur_config',
    'create_scara_config',
    'create_endo_config',
    'create_r700_config',
    'ROBOT_CONFIGS'
]
