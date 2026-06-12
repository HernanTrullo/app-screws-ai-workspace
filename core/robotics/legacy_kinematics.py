"""Kinematic profiles used by the historical IK checkpoints.

These profiles preserve the model that each checkpoint was evaluated with.
They are intentionally separate from :class:`RobotSpec`: a legacy profile is
evidence about an experiment, not a replacement for the canonical POE robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from data.entrenamientos.ENDO.mgd_endo import MGD_ENDO, MGD_ENDO_full
from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA, MGD_PUMA_full
from data.entrenamientos.R700.mgd_r700 import MGD_R700, MGD_R700_full
from data.entrenamientos.SCARA.robot_scara import mgd_scara
from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5_4DOF


PositionFK = Callable[[np.ndarray], np.ndarray]
PoseFK = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LegacyModelProfile:
    """Reproducible kinematic contract for one historical checkpoint."""

    id: str
    canonical_robot_id: str
    joint_types: Tuple[str, ...]
    lower_limits: Tuple[float, ...]
    upper_limits: Tuple[float, ...]
    canonical_candidate_indices: Tuple[int, ...]
    task_space: str
    position_fk: PositionFK
    pose_fk: PoseFK | None
    pose_convention: str | None
    source_files: Tuple[str, ...]
    notes: Tuple[str, ...] = ()

    @property
    def dof(self) -> int:
        return len(self.joint_types)

    def sample(self, samples: int, seed: int = 42) -> np.ndarray:
        if samples < 1:
            raise ValueError("samples debe ser mayor que cero")
        rng = np.random.default_rng(seed)
        return rng.uniform(
            np.asarray(self.lower_limits, dtype=float),
            np.asarray(self.upper_limits, dtype=float),
            size=(samples, self.dof),
        )


def _pose_from_euler(values: np.ndarray, convention: str) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.shape != (6,):
        raise ValueError(f"Se esperaba una pose de 6 elementos, se recibio {values.shape}")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler(convention, values[3:]).as_matrix()
    transform[:3, 3] = values[:3]
    return transform


def _puma_pose(q: np.ndarray) -> np.ndarray:
    q_full = np.zeros(6)
    q_full[:3] = np.asarray(q, dtype=float)[:3]
    return _pose_from_euler(MGD_PUMA_full(q_full), "ZYX")


def _r700_pose(q: np.ndarray) -> np.ndarray:
    q_full = np.zeros(6)
    q_full[:3] = np.asarray(q, dtype=float)[:3]
    return _pose_from_euler(MGD_R700_full(q_full), "ZYX")


def _ur5_position(q: np.ndarray) -> np.ndarray:
    return np.asarray(MGD_UR5_4DOF(np.asarray(q, dtype=float)), dtype=float)[:3]


def _ur5_pose(q: np.ndarray) -> np.ndarray:
    return _pose_from_euler(MGD_UR5_4DOF(np.asarray(q, dtype=float)), "zyx")


def _endo_pose(q: np.ndarray) -> np.ndarray:
    return _pose_from_euler(MGD_ENDO_full(np.asarray(q, dtype=float)), "xyz")


def _scara_position(q: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=float)
    return mgd_scara(q_arr[0], q_arr[1], q_arr[2], q_arr[3])


def _scara_pose(q: np.ndarray) -> np.ndarray:
    q1, q2, q3, q4 = np.asarray(q, dtype=float)
    angle = q1 + q2 + q3
    transform = np.eye(4)
    transform[:3, :3] = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    transform[:3, 3] = _scara_position(np.array([q1, q2, q3, q4]))
    return transform


_PI = float(np.pi)

LEGACY_MODEL_PROFILES: Dict[str, LegacyModelProfile] = {
    "PUMA": LegacyModelProfile(
        id="PUMA",
        canonical_robot_id="PUMA",
        joint_types=("R", "R", "R"),
        lower_limits=(-_PI, -_PI, -_PI),
        upper_limits=(_PI, _PI, _PI),
        canonical_candidate_indices=(0, 1, 2),
        task_space="position",
        position_fk=lambda q: MGD_PUMA(np.asarray(q, dtype=float)),
        pose_fk=_puma_pose,
        pose_convention="ZYX",
        source_files=(
            "data/entrenamientos/PUMA/mgd_puma.py",
            "data/entrenamientos/PUMA/final_mdn_model_puma.py",
        ),
        notes=("El checkpoint predice solo las primeras tres articulaciones.",),
    ),
    "R700": LegacyModelProfile(
        id="R700",
        canonical_robot_id="R700",
        joint_types=("R", "R", "R"),
        lower_limits=(-_PI, -_PI, -_PI),
        upper_limits=(_PI, _PI, _PI),
        canonical_candidate_indices=(0, 1, 2),
        task_space="position",
        position_fk=lambda q: MGD_R700(np.asarray(q, dtype=float)),
        pose_fk=_r700_pose,
        pose_convention="ZYX",
        source_files=(
            "data/entrenamientos/R700/mgd_r700.py",
            "data/entrenamientos/R700/final_probe_mdn_r700.py",
        ),
        notes=("Las articulaciones cuatro y cinco no participan en la MGD de posicion.",),
    ),
    "UR5": LegacyModelProfile(
        id="UR5",
        canonical_robot_id="UR",
        joint_types=("R", "R", "R", "R"),
        lower_limits=(-_PI, -_PI, -_PI, -_PI),
        upper_limits=(_PI, _PI, _PI, _PI),
        canonical_candidate_indices=(0, 1, 2, 3),
        task_space="pose_input_position_refinement",
        position_fk=_ur5_position,
        pose_fk=_ur5_pose,
        pose_convention="zyx",
        source_files=(
            "data/entrenamientos/UR5/mgd_ur5.py",
            "data/entrenamientos/UR5/prueba_model.py",
        ),
        notes=(
            "El checkpoint recibe seis componentes cartesianas.",
            "El refinamiento historico minimiza solo error de posicion.",
            "Las articulaciones cinco y seis se fijan en cero.",
        ),
    ),
    "ENDO": LegacyModelProfile(
        id="ENDO",
        canonical_robot_id="ENDO",
        joint_types=("R", "R", "R", "P", "P"),
        lower_limits=(-_PI, -_PI, -_PI, 0.0, 0.0),
        upper_limits=(_PI, _PI, _PI, 0.5, 0.5),
        canonical_candidate_indices=(0, 1, 2, 3, 4),
        task_space="pose_input_position_refinement",
        position_fk=lambda q: MGD_ENDO(np.asarray(q, dtype=float)),
        pose_fk=_endo_pose,
        pose_convention="xyz",
        source_files=(
            "data/entrenamientos/ENDO/mgd_endo.py",
            "data/entrenamientos/ENDO/prueba_model.py",
        ),
        notes=("El refinamiento historico minimiza solo error de posicion.",),
    ),
    "SCARA": LegacyModelProfile(
        id="SCARA",
        canonical_robot_id="SCARA",
        joint_types=("R", "R", "R", "P"),
        lower_limits=(-_PI, -_PI, -_PI, 0.0),
        upper_limits=(_PI, _PI, _PI, 0.35),
        canonical_candidate_indices=(0, 1, 2, 3),
        task_space="position",
        position_fk=_scara_position,
        pose_fk=_scara_pose,
        pose_convention="planar_z",
        source_files=(
            "data/entrenamientos/SCARA/robot_scara.py",
            "data/entrenamientos/SCARA/probe_mdn_scara.py",
        ),
        notes=(
            "El orden heredado es R, R, R, P.",
            "El RobotSpec canonico declara R, R, P, R.",
        ),
    ),
}


def get_legacy_model_profile(model_id: str) -> LegacyModelProfile:
    normalized = model_id.upper()
    if normalized == "UR":
        normalized = "UR5"
    try:
        return LEGACY_MODEL_PROFILES[normalized]
    except KeyError as exc:
        available = ", ".join(sorted(LEGACY_MODEL_PROFILES))
        raise KeyError(f"Perfil heredado '{model_id}' no encontrado. Disponibles: {available}") from exc


def list_legacy_model_profiles() -> Tuple[str, ...]:
    return tuple(sorted(LEGACY_MODEL_PROFILES))
