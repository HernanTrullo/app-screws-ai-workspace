"""Structured scientific analysis for robot configurations and IK solutions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from core.algorithms.manipulability import ManipulabilityResult, compute_manipulability_result
from core.toolbox.ScrewsTheory.scr.ik_solvers import filter_valid_solutions, solve_ik
from core.toolbox.ScrewsTheory.scr.screws_utils import expScrew

from .kinematics import fk_poe
from .robot_spec import RobotSpec


@dataclass(frozen=True)
class ConfigurationAnalysis:
    """Complete kinematic state for one joint configuration."""

    robot_id: str
    q: np.ndarray
    pose: np.ndarray
    joint_transforms: List[np.ndarray]
    joint_positions: np.ndarray
    joint_axes: np.ndarray
    joint_axis_origins: np.ndarray
    prismatic_displacements: np.ndarray
    jacobian: np.ndarray
    manipulability: ManipulabilityResult


@dataclass(frozen=True)
class IKAnalysis:
    """IK candidates enriched with validation and manipulability metadata."""

    robot_id: str
    target_pose: np.ndarray
    solutions: np.ndarray
    valid_mask: np.ndarray
    position_errors: np.ndarray
    orientation_errors: np.ndarray
    status: np.ndarray
    manipulability: np.ndarray
    effective_dimensions: np.ndarray

    @property
    def valid_solutions(self) -> np.ndarray:
        return self.solutions[self.valid_mask]


def analyze_configuration(robot: RobotSpec, q: np.ndarray) -> ConfigurationAnalysis:
    """Analyze FK, spatial Jacobian, geometry and manipulability."""
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    if q_arr.shape != (robot.dof,):
        raise ValueError(f"{robot.id}: q debe tener shape ({robot.dof},), recibido {q_arr.shape}")

    prefix = np.eye(4)
    transforms: List[np.ndarray] = []
    positions = []
    axes = []
    axis_origins = []

    for i in range(robot.dof):
        point_h = np.append(robot.points[:, i], 1.0)
        axis_origins.append((prefix @ point_h)[:3])
        axes.append(prefix[:3, :3] @ robot.axes[:, i])
        prefix = prefix @ expScrew(np.append(robot.twist[:, i], q_arr[i]))
        transforms.append(prefix.copy())
        # For a prismatic joint this point belongs to the moving carriage.
        # A point on a revolute axis remains fixed under its own rotation.
        positions.append((prefix @ point_h)[:3])

    pose = fk_poe(robot, q_arr)
    positions.append(pose[:3, 3])
    joint_positions = np.column_stack(positions)
    joint_axis_origins = np.column_stack(axis_origins)
    joint_axes = np.column_stack(axes)
    prismatic_displacements = np.zeros((3, robot.dof), dtype=float)
    for i, joint_type in enumerate(robot.joint_types):
        if joint_type.upper() == "P":
            prismatic_displacements[:, i] = (
                joint_positions[:, i] - joint_axis_origins[:, i]
            )

    manipulability = compute_manipulability_result(
        q_arr,
        robot.twist,
        method="yoshikawa_active",
    )

    return ConfigurationAnalysis(
        robot_id=robot.id,
        q=q_arr,
        pose=pose,
        joint_transforms=transforms,
        joint_positions=joint_positions,
        joint_axes=joint_axes,
        joint_axis_origins=joint_axis_origins,
        prismatic_displacements=prismatic_displacements,
        jacobian=manipulability.jacobian,
        manipulability=manipulability,
    )


def analyze_inverse_kinematics(
    robot: RobotSpec,
    target_pose: np.ndarray,
    max_position_error: float = 1e-3,
    max_orientation_error: float = np.inf,
) -> IKAnalysis:
    """Solve and enrich IK candidates using the canonical Screws model."""
    target = np.asarray(target_pose, dtype=float)
    if target.shape != (4, 4):
        raise ValueError(f"target_pose debe ser 4x4, recibido {target.shape}")

    solutions = np.asarray(solve_ik(robot.id, target), dtype=float)
    if solutions.size == 0:
        solutions = np.empty((0, robot.dof), dtype=float)
    elif solutions.ndim == 1:
        solutions = solutions.reshape(1, -1)
    if solutions.shape[1] != robot.dof:
        raise ValueError(
            f"{robot.id}: IK devolvio shape {solutions.shape}, se esperaba (*, {robot.dof})"
        )
    details = filter_valid_solutions(
        solutions,
        target,
        robot.id,
        max_error=max_position_error,
        max_orientation_error=max_orientation_error,
        return_details=True,
    )

    manipulability = np.full(len(solutions), np.nan, dtype=float)
    effective_dimensions = np.zeros(len(solutions), dtype=int)
    for i, solution in enumerate(solutions):
        if solution.shape != (robot.dof,) or not np.all(np.isfinite(solution)):
            continue
        result = compute_manipulability_result(solution, robot.twist)
        manipulability[i] = result.value
        effective_dimensions[i] = result.effective_dimension

    return IKAnalysis(
        robot_id=robot.id,
        target_pose=target,
        solutions=solutions,
        valid_mask=np.asarray(details["valid_mask"], dtype=bool),
        position_errors=np.asarray(details["position_errors"], dtype=float),
        orientation_errors=np.asarray(details["orientation_errors"], dtype=float),
        status=np.asarray(details["status"], dtype=object),
        manipulability=manipulability,
        effective_dimensions=effective_dimensions,
    )


__all__ = [
    "ConfigurationAnalysis",
    "IKAnalysis",
    "analyze_configuration",
    "analyze_inverse_kinematics",
]
