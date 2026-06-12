"""Reverse engineer a Product-of-Exponentials model from forward kinematics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

import numpy as np
from scipy.linalg import expm

from core.toolbox.ScrewsTheory.scr.screws_utils import forward_kinematics_poe

from .legacy_kinematics import LegacyModelProfile, get_legacy_model_profile
from .robot_spec import RobotRepository, RobotSpec


PoseFK = Callable[[np.ndarray], np.ndarray]


def _vee(se3_matrix: np.ndarray) -> np.ndarray:
    omega_hat = se3_matrix[:3, :3]
    omega = np.array(
        [omega_hat[2, 1], omega_hat[0, 2], omega_hat[1, 0]],
        dtype=float,
    )
    return np.concatenate((se3_matrix[:3, 3], omega))


def _project_to_se3(matrix: np.ndarray) -> np.ndarray:
    projected = np.zeros((4, 4), dtype=float)
    projected[:3, :3] = 0.5 * (matrix[:3, :3] - matrix[:3, :3].T)
    projected[:3, 3] = matrix[:3, 3]
    return projected


def _axis_point_from_twist(
    twist: np.ndarray,
    joint_type: str,
) -> Tuple[np.ndarray, np.ndarray]:
    linear = twist[:3]
    angular = twist[3:]
    if joint_type == "P":
        norm = np.linalg.norm(linear)
        return (linear / norm if norm > 1e-12 else linear), np.zeros(3)

    norm = np.linalg.norm(angular)
    axis = angular / norm if norm > 1e-12 else angular
    scaled_linear = linear / norm if norm > 1e-12 else linear
    return axis, np.cross(axis, scaled_linear)


@dataclass(frozen=True)
class ReverseEngineeredPOE:
    """POE representation identified from black-box homogeneous FK samples."""

    id: str
    joint_types: Tuple[str, ...]
    home_pose: np.ndarray
    twists: np.ndarray
    generators: np.ndarray
    axes: np.ndarray
    points: np.ndarray
    derivative_residuals: Tuple[float, ...]
    epsilon: float

    @property
    def dof(self) -> int:
        return len(self.joint_types)

    def fk(self, q: Sequence[float]) -> np.ndarray:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self.dof,):
            raise ValueError(f"{self.id}: se esperaban {self.dof} articulaciones")
        transform = np.eye(4)
        for index, value in enumerate(q_arr):
            transform = transform @ expm(self.generators[:, :, index] * value)
        return transform @ self.home_pose

    def fk_with_project_toolbox(self, q: Sequence[float]) -> np.ndarray:
        """Reconstruct FK through the project's canonical Screws function."""
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self.dof,):
            raise ValueError(f"{self.id}: se esperaban {self.dof} articulaciones")
        tw_mag = np.vstack([self.twists, q_arr])
        return forward_kinematics_poe(tw_mag) @ self.home_pose

    def as_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "joint_types": list(self.joint_types),
            "home_pose": self.home_pose.tolist(),
            "twists": self.twists.tolist(),
            "axes": self.axes.tolist(),
            "points": self.points.tolist(),
            "derivative_residuals": list(self.derivative_residuals),
            "epsilon": self.epsilon,
        }


@dataclass(frozen=True)
class ReverseEngineeringValidation:
    profile_id: str
    samples: int
    position_rms: float
    position_max: float
    orientation_rms: float
    orientation_max: float
    canonical_home_position_error: float
    canonical_home_orientation_error: float
    twist_difference_norm: float | None


class LegacyRobotRepository:
    """Build and cache RobotSpec instances tied to historical checkpoints."""

    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon
        self._cache: Dict[str, RobotSpec] = {}

    def get(self, model_id: str) -> RobotSpec:
        profile = get_legacy_model_profile(model_id)
        if profile.id not in self._cache:
            self._cache[profile.id] = build_legacy_robot_spec(
                profile,
                epsilon=self.epsilon,
            )
        return self._cache[profile.id]

    def reload(self) -> None:
        self._cache.clear()


def reverse_engineer_poe(
    profile_or_id: LegacyModelProfile | str,
    *,
    epsilon: float = 1e-6,
) -> ReverseEngineeredPOE:
    """Identify the home pose and spatial twists from a homogeneous FK."""
    profile = (
        get_legacy_model_profile(profile_or_id)
        if isinstance(profile_or_id, str)
        else profile_or_id
    )
    if profile.pose_fk is None:
        raise ValueError(f"{profile.id}: se requiere una FK homogenea completa")
    if epsilon <= 0:
        raise ValueError("epsilon debe ser positivo")

    q_zero = np.zeros(profile.dof)
    home = np.asarray(profile.pose_fk(q_zero), dtype=float)
    if home.shape != (4, 4):
        raise ValueError(f"{profile.id}: pose_fk debe devolver una matriz 4x4")
    home_inverse = np.linalg.inv(home)

    twists = np.zeros((6, profile.dof))
    generators = np.zeros((4, 4, profile.dof))
    axes = np.zeros((3, profile.dof))
    points = np.zeros((3, profile.dof))
    residuals = []

    for index, joint_type in enumerate(profile.joint_types):
        delta = np.zeros(profile.dof)
        delta[index] = epsilon
        pose_plus = np.asarray(profile.pose_fk(delta), dtype=float)
        pose_minus = np.asarray(profile.pose_fk(-delta), dtype=float)
        derivative = (pose_plus - pose_minus) / (2.0 * epsilon)
        raw_generator = derivative @ home_inverse
        generator = _project_to_se3(raw_generator)
        twist = _vee(generator)

        generators[:, :, index] = generator
        twists[:, index] = twist
        axes[:, index], points[:, index] = _axis_point_from_twist(twist, joint_type)
        residuals.append(float(np.linalg.norm(raw_generator - generator, ord="fro")))

    return ReverseEngineeredPOE(
        id=f"{profile.id}_LEGACY_IDENTIFIED",
        joint_types=profile.joint_types,
        home_pose=home,
        twists=twists,
        generators=generators,
        axes=axes,
        points=points,
        derivative_residuals=tuple(residuals),
        epsilon=epsilon,
    )


def build_legacy_robot_spec(
    profile_or_id: LegacyModelProfile | str,
    *,
    epsilon: float = 1e-6,
) -> RobotSpec:
    """Materialize the identified checkpoint kinematics as a RobotSpec."""
    profile = (
        get_legacy_model_profile(profile_or_id)
        if isinstance(profile_or_id, str)
        else profile_or_id
    )
    identified = reverse_engineer_poe(profile, epsilon=epsilon)
    return RobotSpec(
        id=f"AI_LEGACY_{profile.id}",
        name=f"{profile.id} IA heredado",
        description=(
            f"POE identificado desde la FK usada por el checkpoint {profile.id}"
        ),
        dof=profile.dof,
        joint_types=list(profile.joint_types),
        axes=identified.axes.copy(),
        points=identified.points.copy(),
        twist=identified.twists.copy(),
        hst0=identified.home_pose.copy(),
        convention="POE_SCREWS_SPATIAL_LEGACY_IDENTIFIED",
        joint_limits={
            "lower": np.asarray(profile.lower_limits, dtype=float),
            "upper": np.asarray(profile.upper_limits, dtype=float),
        },
        metadata={
            "model_id": profile.id,
            "canonical_robot_id": profile.canonical_robot_id,
            "task_space": profile.task_space,
            "pose_convention": profile.pose_convention,
            "source_files": list(profile.source_files),
            "notes": list(profile.notes),
            "identification_epsilon": epsilon,
            "derivative_residuals": list(identified.derivative_residuals),
            "equivalence_status": "geometry_mismatch",
        },
    )


def _rotation_error(actual: np.ndarray, expected: np.ndarray) -> float:
    relative = actual @ expected.T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def validate_reverse_engineered_poe(
    profile_or_id: LegacyModelProfile | str,
    *,
    samples: int = 100,
    seed: int = 42,
    epsilon: float = 1e-6,
    repository: RobotRepository | None = None,
) -> Tuple[ReverseEngineeredPOE, ReverseEngineeringValidation]:
    """Validate the identified POE and compare it with the current RobotSpec."""
    profile = (
        get_legacy_model_profile(profile_or_id)
        if isinstance(profile_or_id, str)
        else profile_or_id
    )
    identified = reverse_engineer_poe(profile, epsilon=epsilon)
    q_samples = profile.sample(samples, seed)

    position_errors = []
    orientation_errors = []
    for q in q_samples:
        expected = np.asarray(profile.pose_fk(q), dtype=float)
        actual = identified.fk(q)
        position_errors.append(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
        orientation_errors.append(_rotation_error(actual[:3, :3], expected[:3, :3]))

    robot = (repository or RobotRepository()).get(profile.canonical_robot_id)
    home_position_error = float(
        np.linalg.norm(identified.home_pose[:3, 3] - robot.hst0[:3, 3])
    )
    home_orientation_error = _rotation_error(
        identified.home_pose[:3, :3],
        robot.hst0[:3, :3],
    )

    twist_difference = None
    candidate_indices = profile.canonical_candidate_indices
    if len(candidate_indices) == profile.dof:
        canonical_twists = robot.twist[:, candidate_indices]
        twist_difference = float(np.linalg.norm(identified.twists - canonical_twists))

    position_errors_arr = np.asarray(position_errors)
    orientation_errors_arr = np.asarray(orientation_errors)
    validation = ReverseEngineeringValidation(
        profile_id=profile.id,
        samples=samples,
        position_rms=float(np.sqrt(np.mean(np.square(position_errors_arr)))),
        position_max=float(np.max(position_errors_arr)),
        orientation_rms=float(np.sqrt(np.mean(np.square(orientation_errors_arr)))),
        orientation_max=float(np.max(orientation_errors_arr)),
        canonical_home_position_error=home_position_error,
        canonical_home_orientation_error=home_orientation_error,
        twist_difference_norm=twist_difference,
    )
    return identified, validation


_LEGACY_REPOSITORY: LegacyRobotRepository | None = None


def get_legacy_robot_repository() -> LegacyRobotRepository:
    global _LEGACY_REPOSITORY
    if _LEGACY_REPOSITORY is None:
        _LEGACY_REPOSITORY = LegacyRobotRepository()
    return _LEGACY_REPOSITORY
