"""Canonical Screws/POE kinematics helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.toolbox.ScrewsTheory.scr.screws_utils import (
    forward_kinematics_poe,
    geo_jacobian_s,
)

from .robot_spec import RobotSpec


def _as_joint_vector(robot: RobotSpec, q: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    if q_arr.shape[0] != robot.dof:
        raise ValueError(f"{robot.id}: se esperaban {robot.dof} articulaciones, se recibieron {q_arr.shape[0]}")
    return q_arr


def fk_poe(robot: RobotSpec, q: np.ndarray) -> np.ndarray:
    """Forward kinematics using Product of Exponentials and the robot home pose."""
    q_arr = _as_joint_vector(robot, q)
    tw_mag = np.vstack([robot.twist, q_arr])
    return forward_kinematics_poe(tw_mag) @ robot.hst0


def space_jacobian(robot: RobotSpec, q: np.ndarray) -> np.ndarray:
    """Spatial geometric Jacobian computed with the canonical Screws implementation."""
    q_arr = _as_joint_vector(robot, q)
    tw_mag = np.vstack([robot.twist, q_arr])
    return geo_jacobian_s(tw_mag)


def pose_error(actual: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    """Return position and rotation-matrix errors between two homogeneous poses."""
    actual_pose = np.asarray(actual, dtype=float)
    target_pose = np.asarray(target, dtype=float)
    position_error = float(np.linalg.norm(actual_pose[:3, 3] - target_pose[:3, 3]))
    rotation_error = float(np.linalg.norm(actual_pose[:3, :3] - target_pose[:3, :3], ord="fro"))
    return position_error, rotation_error
