"""Canonical robot specifications loaded from the project JSON registry."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np

from core.toolbox.ScrewsTheory.scr.screws_utils import joint2twist


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROBOT_CONFIG_PATH = PROJECT_ROOT / "data" / "robots" / "robot_configs.json"


DEFAULT_LIMITS: Dict[str, Dict[str, List[float]]] = {
    "PUMA": {
        "lower": [-np.pi, -np.pi, -np.pi, -np.pi, -np.pi, -np.pi],
        "upper": [np.pi, np.pi, np.pi, np.pi, np.pi, np.pi],
    },
    "UR": {
        "lower": [-np.pi, -np.pi, -np.pi, -np.pi, -np.pi, -np.pi],
        "upper": [np.pi, np.pi, np.pi, np.pi, np.pi, np.pi],
    },
    "SCARA": {
        "lower": [-np.pi, -np.pi, 0.0, -np.pi],
        "upper": [np.pi, np.pi, 0.5, np.pi],
    },
    "ENDO": {
        "lower": [-np.pi, -np.pi, -np.pi, 0.0, 0.0],
        "upper": [np.pi, np.pi, np.pi, 0.5, 0.5],
    },
    "R700": {
        "lower": [-np.pi, -np.pi, -np.pi, -np.pi, -np.pi],
        "upper": [np.pi, np.pi, np.pi, np.pi, np.pi],
    },
}


ALIASES = {
    "UR5": "UR",
    "UNIVERSAL_ROBOTS_UR5": "UR",
}


@dataclass(frozen=True)
class RobotSpec:
    """Single source of truth for robot geometry used by Screws/POE."""

    id: str
    name: str
    description: str
    dof: int
    joint_types: List[str]
    axes: np.ndarray
    points: np.ndarray
    twist: np.ndarray
    hst0: np.ndarray
    convention: str = "POE_SCREWS_SPATIAL"
    joint_limits: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_joints(self) -> int:
        """Compatibility alias used by existing Screws modules."""
        return self.dof

    @property
    def characteristic_points(self) -> Dict[str, np.ndarray]:
        """Named geometric points used by the analytical IK solvers."""
        robot_upper = self.id.upper()

        if "PUMA" in robot_upper:
            return {
                "po": self.points[:, 0],
                "pk": self.points[:, 1],
                "pr": self.points[:, 2],
                "pf": self.points[:, 3],
            }
        if "UR" in robot_upper:
            return {
                "po": self.points[:, 0],
                "pk": self.points[:, 1],
                "pr": self.points[:, 2],
                "pf": self.points[:, 3],
                "pg": self.points[:, 4],
                "pp": self.points[:, 5],
            }
        if "SCARA" in robot_upper:
            return {
                "po": self.points[:, 0],
                "pr": self.points[:, 1],
                "pf": self.points[:, 2],
                "pp": self.points[:, 3],
            }
        if "ENDO" in robot_upper:
            return {
                "po": self.points[:, 0],
                "pf": self.points[:, 2],
                "pp": self.points[:, 3],
            }
        if "R700" in robot_upper or "R-700" in robot_upper:
            return {
                "po": self.points[:, 0],
                "pf": self.points[:, 3],
                "pp": self.points[:, 4],
            }
        return {f"p{i}": self.points[:, i] for i in range(self.points.shape[1])}


class RobotRepository:
    """Loads and validates canonical robot specs from one JSON file."""

    def __init__(self, config_path: Optional[Path | str] = None):
        self.config_path = Path(config_path) if config_path else DEFAULT_ROBOT_CONFIG_PATH
        self._cache: Dict[str, RobotSpec] = {}

    def list_robot_ids(self) -> List[str]:
        return sorted(self._load_raw().keys())

    def get(self, robot_id: str) -> RobotSpec:
        canonical_id = self._canonical_id(robot_id)
        if canonical_id not in self._cache:
            raw = self._load_raw()
            if canonical_id not in raw:
                available = ", ".join(sorted(raw))
                raise KeyError(f"Robot '{robot_id}' no encontrado. Disponibles: {available}")
            self._cache[canonical_id] = self._build_spec(canonical_id, raw[canonical_id])
        return self._cache[canonical_id]

    def validate(self, robot_id: str) -> List[str]:
        return validate_robot_spec(self.get(robot_id))

    def reload(self) -> None:
        self._cache.clear()

    def _load_raw(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"No existe el registro de robots: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _canonical_id(robot_id: str) -> str:
        normalized = robot_id.upper()
        return ALIASES.get(normalized, normalized)

    def _build_spec(self, robot_id: str, data: Mapping[str, Any]) -> RobotSpec:
        required = ["name", "description", "n_joints", "joint_types", "points", "axes", "hst0"]
        missing = [field_name for field_name in required if field_name not in data]
        if missing:
            raise ValueError(f"Configuracion de {robot_id} incompleta. Faltan: {missing}")

        dof = int(data["n_joints"])
        joint_types = list(data["joint_types"])
        points = np.array(data["points"], dtype=float).T
        axes = np.array(data["axes"], dtype=float).T
        hst0 = np.array(data["hst0"], dtype=float)

        if points.shape != (3, dof):
            raise ValueError(f"{robot_id}: points shape {points.shape} != (3, {dof})")
        if axes.shape != (3, dof):
            raise ValueError(f"{robot_id}: axes shape {axes.shape} != (3, {dof})")
        if hst0.shape != (4, 4):
            raise ValueError(f"{robot_id}: hst0 debe ser 4x4, es {hst0.shape}")

        axes = axes.copy()
        for i in range(dof):
            norm = np.linalg.norm(axes[:, i])
            if norm > 1e-12:
                axes[:, i] /= norm

        twist = np.zeros((6, dof))
        for i, joint_type in enumerate(joint_types):
            twist_type = "rot" if joint_type == "R" else "tra"
            twist[:, i] = joint2twist(axes[:, i], points[:, i], twist_type).flatten()

        limits = data.get("joint_limits") or DEFAULT_LIMITS.get(robot_id, {})
        joint_limits = {
            "lower": np.array(limits.get("lower", [-np.inf] * dof), dtype=float),
            "upper": np.array(limits.get("upper", [np.inf] * dof), dtype=float),
        }

        return RobotSpec(
            id=robot_id,
            name=str(data["name"]),
            description=str(data["description"]),
            dof=dof,
            joint_types=joint_types,
            axes=axes,
            points=points,
            twist=twist,
            hst0=hst0,
            convention=str(data.get("convention", "POE_SCREWS_SPATIAL")),
            joint_limits=joint_limits,
            metadata=dict(data.get("metadata", {})),
        )


def validate_robot_spec(spec: RobotSpec) -> List[str]:
    """Return validation errors for a canonical robot spec."""
    errors: List[str] = []
    if spec.axes.shape != (3, spec.dof):
        errors.append(f"axes shape {spec.axes.shape} != (3, {spec.dof})")
    if spec.points.shape != (3, spec.dof):
        errors.append(f"points shape {spec.points.shape} != (3, {spec.dof})")
    if spec.twist.shape != (6, spec.dof):
        errors.append(f"twist shape {spec.twist.shape} != (6, {spec.dof})")
    if spec.hst0.shape != (4, 4):
        errors.append(f"hst0 shape {spec.hst0.shape} != (4, 4)")
    if len(spec.joint_types) != spec.dof:
        errors.append(f"joint_types length {len(spec.joint_types)} != {spec.dof}")

    for i, joint_type in enumerate(spec.joint_types):
        if joint_type not in {"R", "P"}:
            errors.append(f"joint_types[{i}] = '{joint_type}' invalido")

    for i in range(spec.dof):
        norm = np.linalg.norm(spec.axes[:, i])
        if norm > 1e-12 and abs(norm - 1.0) > 1e-6:
            errors.append(f"axis[{i}] no normalizado: norm = {norm}")

    if not np.allclose(spec.hst0[3, :], [0, 0, 0, 1]):
        errors.append(f"hst0 ultima fila invalida: {spec.hst0[3, :]}")

    rotation = spec.hst0[:3, :3]
    if abs(np.linalg.det(rotation) - 1.0) > 1e-6:
        errors.append(f"hst0 rotation determinant != 1: {np.linalg.det(rotation)}")

    lower = spec.joint_limits.get("lower")
    upper = spec.joint_limits.get("upper")
    if lower is not None and lower.shape != (spec.dof,):
        errors.append(f"joint_limits.lower shape {lower.shape} != ({spec.dof},)")
    if upper is not None and upper.shape != (spec.dof,):
        errors.append(f"joint_limits.upper shape {upper.shape} != ({spec.dof},)")
    if lower is not None and upper is not None and np.any(lower > upper):
        errors.append("joint_limits lower contiene valores mayores que upper")

    return errors


_REPOSITORY: Optional[RobotRepository] = None


def get_robot_repository() -> RobotRepository:
    global _REPOSITORY
    if _REPOSITORY is None:
        _REPOSITORY = RobotRepository()
    return _REPOSITORY
