"""Experimental conversion between Khalil-Kleinfinger and spatial POE.

The active convention is:

    T_i = RotX(alpha_i) TransX(d_i) RotZ(theta_i) TransZ(r_i)

Angles are stored in radians and distances in meters. Conversion from POE is
not unique for parallel/coincident axes; deterministic frame choices and
explicit ambiguity reports are therefore part of the public result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.toolbox.ScrewsTheory.scr.screws_utils import joint2twist

from .kinematics import fk_poe
from .robot_spec import RobotSpec


KHALIL_CONVENTION = "KHALIL_KLEINFINGER_MODIFIED"


def _homogeneous(rotation: np.ndarray, translation: Sequence[float]) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation, dtype=float)
    return transform


def _rotation_x(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cosine, -sine],
            [0.0, sine, cosine],
        ]
    )


def _rotation_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def khalil_transform(alpha: float, d: float, theta: float, r: float) -> np.ndarray:
    """Return one Khalil-Kleinfinger homogeneous transformation."""
    transform_x = _homogeneous(_rotation_x(alpha), [d, 0.0, 0.0])
    transform_z = _homogeneous(_rotation_z(theta), [0.0, 0.0, r])
    return transform_x @ transform_z


@dataclass(frozen=True)
class KhalilModel:
    """Numeric Khalil-Kleinfinger model for an open serial robot."""

    id: str
    name: str
    sigma: np.ndarray
    alpha: np.ndarray
    d: np.ndarray
    theta: np.ndarray
    r: np.ndarray
    base_transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    tool_transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    metadata: Dict[str, Any] = field(default_factory=dict)
    convention: str = KHALIL_CONVENTION

    def __post_init__(self) -> None:
        arrays = {
            "sigma": np.asarray(self.sigma, dtype=int).reshape(-1),
            "alpha": np.asarray(self.alpha, dtype=float).reshape(-1),
            "d": np.asarray(self.d, dtype=float).reshape(-1),
            "theta": np.asarray(self.theta, dtype=float).reshape(-1),
            "r": np.asarray(self.r, dtype=float).reshape(-1),
        }
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1:
            raise ValueError("sigma, alpha, d, theta y r deben tener la misma longitud")
        if not np.all(np.isin(arrays["sigma"], [0, 1])):
            raise ValueError("sigma solo admite 0 (R) o 1 (P)")

        base = np.asarray(self.base_transform, dtype=float)
        tool = np.asarray(self.tool_transform, dtype=float)
        if base.shape != (4, 4) or tool.shape != (4, 4):
            raise ValueError("base_transform y tool_transform deben ser 4x4")

        for name, value in arrays.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "base_transform", base)
        object.__setattr__(self, "tool_transform", tool)

    @property
    def dof(self) -> int:
        return len(self.sigma)

    @property
    def joint_types(self) -> List[str]:
        return ["R" if sigma == 0 else "P" for sigma in self.sigma]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "convention": self.convention,
            "sigma": self.sigma.tolist(),
            "alpha": self.alpha.tolist(),
            "d": self.d.tolist(),
            "theta": self.theta.tolist(),
            "r": self.r.tolist(),
            "base_transform": self.base_transform.tolist(),
            "tool_transform": self.tool_transform.tolist(),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ConversionResult:
    """Conversion product plus numerical validation and ambiguity metadata."""

    khalil_model: Optional[KhalilModel] = None
    robot_spec: Optional[RobotSpec] = None
    warnings: Tuple[str, ...] = ()
    ambiguities: Tuple[str, ...] = ()
    validated: bool = False
    max_position_error: float = np.inf
    max_orientation_error: float = np.inf
    samples: int = 0

    @property
    def status(self) -> str:
        if self.validated and self.ambiguities:
            return "validated_with_ambiguities"
        if self.validated:
            return "validated"
        return "validation_failed"


def fk_khalil(model: KhalilModel, q: np.ndarray) -> np.ndarray:
    """Forward kinematics for the project Khalil-Kleinfinger convention."""
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    if q_arr.shape != (model.dof,):
        raise ValueError(f"{model.id}: q debe tener shape ({model.dof},), recibido {q_arr.shape}")

    transform = model.base_transform.copy()
    for i in range(model.dof):
        theta = model.theta[i] + (q_arr[i] if model.sigma[i] == 0 else 0.0)
        r = model.r[i] + (q_arr[i] if model.sigma[i] == 1 else 0.0)
        transform = transform @ khalil_transform(model.alpha[i], model.d[i], theta, r)
    return transform @ model.tool_transform


def _sample_joint_values(robot: RobotSpec, samples: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    lower = np.asarray(robot.joint_limits.get("lower"), dtype=float).copy()
    upper = np.asarray(robot.joint_limits.get("upper"), dtype=float).copy()

    for i, joint_type in enumerate(robot.joint_types):
        if not np.isfinite(lower[i]):
            lower[i] = -np.pi if joint_type == "R" else -0.25
        if not np.isfinite(upper[i]):
            upper[i] = np.pi if joint_type == "R" else 0.25
    return generator.uniform(lower, upper, size=(samples, robot.dof))


def validate_khalil_poe(
    model: KhalilModel,
    robot: RobotSpec,
    samples: int = 100,
    seed: int = 42,
    tolerance: float = 1e-8,
) -> Tuple[bool, float, float]:
    """Validate equivalent FK over deterministic random configurations."""
    max_position_error = 0.0
    max_orientation_error = 0.0

    for q in _sample_joint_values(robot, samples, seed):
        khalil_pose = fk_khalil(model, q)
        poe_pose = fk_poe(robot, q)
        max_position_error = max(
            max_position_error,
            float(np.linalg.norm(khalil_pose[:3, 3] - poe_pose[:3, 3])),
        )
        max_orientation_error = max(
            max_orientation_error,
            float(np.linalg.norm(khalil_pose[:3, :3] - poe_pose[:3, :3], ord="fro")),
        )

    validated = max_position_error <= tolerance and max_orientation_error <= tolerance
    return validated, max_position_error, max_orientation_error


def khalil_to_robot_spec(
    model: KhalilModel,
    samples: int = 100,
    seed: int = 42,
    tolerance: float = 1e-8,
) -> ConversionResult:
    """Convert a numeric Khalil model into spatial axes, twists and home pose."""
    points = np.zeros((3, model.dof))
    axes = np.zeros((3, model.dof))
    transform = model.base_transform.copy()

    for i in range(model.dof):
        pre_joint = transform @ _homogeneous(_rotation_x(model.alpha[i]), [model.d[i], 0.0, 0.0])
        points[:, i] = pre_joint[:3, 3]
        axes[:, i] = pre_joint[:3, :3] @ np.array([0.0, 0.0, 1.0])
        transform = pre_joint @ _homogeneous(
            _rotation_z(model.theta[i]),
            [0.0, 0.0, model.r[i]],
        )

    twists = np.zeros((6, model.dof))
    for i, joint_type in enumerate(model.joint_types):
        twist_type = "rot" if joint_type == "R" else "tra"
        twists[:, i] = joint2twist(axes[:, i], points[:, i], twist_type).reshape(-1)

    limits = model.metadata.get("joint_limits", {})
    robot = RobotSpec(
        id=model.id,
        name=model.name,
        description=str(model.metadata.get("description", "Modelo convertido desde Khalil-Kleinfinger")),
        dof=model.dof,
        joint_types=model.joint_types,
        axes=axes,
        points=points,
        twist=twists,
        hst0=transform @ model.tool_transform,
        convention="POE_SCREWS_SPATIAL",
        joint_limits={
            "lower": np.asarray(limits.get("lower", [-np.inf] * model.dof), dtype=float),
            "upper": np.asarray(limits.get("upper", [np.inf] * model.dof), dtype=float),
        },
        metadata={
            **model.metadata,
            "source_convention": model.convention,
            "experimental_conversion": True,
        },
    )

    validated, position_error, orientation_error = validate_khalil_poe(
        model,
        robot,
        samples=samples,
        seed=seed,
        tolerance=tolerance,
    )
    return ConversionResult(
        khalil_model=model,
        robot_spec=robot,
        validated=validated,
        max_position_error=position_error,
        max_orientation_error=orientation_error,
        samples=samples,
    )


def _canonical_direction(vector: np.ndarray) -> np.ndarray:
    direction = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        raise ValueError("No se puede normalizar un vector nulo")
    direction = direction / norm
    dominant = int(np.argmax(np.abs(direction)))
    return -direction if direction[dominant] < 0 else direction


def _unit_direction(vector: np.ndarray) -> np.ndarray:
    direction = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        raise ValueError("No se puede normalizar un vector nulo")
    return direction / norm


def _stable_perpendicular(axis: np.ndarray, preferred: Optional[np.ndarray] = None) -> np.ndarray:
    axis = _unit_direction(axis)
    if preferred is not None:
        candidate = preferred - axis * np.dot(axis, preferred)
        if np.linalg.norm(candidate) > 1e-10:
            return _canonical_direction(candidate)

    basis = np.eye(3)[int(np.argmin(np.abs(axis)))]
    return _canonical_direction(basis - axis * np.dot(axis, basis))


def _closest_points(
    point_a: np.ndarray,
    axis_a: np.ndarray,
    point_b: np.ndarray,
    axis_b: np.ndarray,
    tolerance: float,
) -> Tuple[np.ndarray, np.ndarray, str]:
    axis_a = _canonical_direction(axis_a)
    axis_b = _canonical_direction(axis_b)
    cross = np.cross(axis_a, axis_b)

    if np.linalg.norm(cross) <= tolerance:
        closest_a = np.asarray(point_a, dtype=float)
        delta = closest_a - point_b
        closest_b = point_b + axis_b * np.dot(axis_b, delta)
        distance = np.linalg.norm(closest_b - closest_a)
        relation = "coincident" if distance <= tolerance else "parallel"
        return closest_a, closest_b, relation

    system = np.column_stack([axis_a, -axis_b])
    parameters = np.linalg.lstsq(system, point_b - point_a, rcond=None)[0]
    closest_a = point_a + axis_a * parameters[0]
    closest_b = point_b + axis_b * parameters[1]
    relation = "intersecting" if np.linalg.norm(closest_b - closest_a) <= tolerance else "skew"
    return closest_a, closest_b, relation


def _frame(origin: np.ndarray, axis_z: np.ndarray, axis_x: np.ndarray) -> np.ndarray:
    # The z direction carries the physical sign of q and must not be flipped.
    z_axis = _unit_direction(axis_z)
    x_axis = _stable_perpendicular(z_axis, axis_x)
    # Cross products must preserve their sign to keep a right-handed frame.
    y_axis = _unit_direction(np.cross(z_axis, x_axis))
    x_axis = _unit_direction(np.cross(y_axis, z_axis))
    return _homogeneous(np.column_stack([x_axis, y_axis, z_axis]), origin)


def poe_to_khalil(
    robot: RobotSpec,
    samples: int = 100,
    seed: int = 42,
    tolerance: float = 1e-8,
    geometry_tolerance: float = 1e-10,
) -> ConversionResult:
    """Convert a spatial POE model into a deterministic Khalil model."""
    axes = np.asarray(robot.axes, dtype=float)
    points = np.asarray(robot.points, dtype=float)
    origins = [points[:, i].copy() for i in range(robot.dof)]
    x_axes: List[np.ndarray] = [np.zeros(3) for _ in range(robot.dof)]
    ambiguities: List[str] = []
    warnings: List[str] = []
    previous_x: Optional[np.ndarray] = None
    last_second_point = points[:, -1].copy()

    for i, joint_type in enumerate(robot.joint_types):
        if joint_type == "P":
            ambiguities.append(
                f"junta {i + 1} prismatica: punto del eje fijado por la geometria disponible"
            )

    for i in range(robot.dof - 1):
        closest_a, closest_b, relation = _closest_points(
            points[:, i],
            axes[:, i],
            points[:, i + 1],
            axes[:, i + 1],
            geometry_tolerance,
        )
        origins[i] = closest_a
        last_second_point = closest_b

        normal = closest_b - closest_a
        if np.linalg.norm(normal) <= geometry_tolerance:
            cross = np.cross(axes[:, i], axes[:, i + 1])
            normal = cross if np.linalg.norm(cross) > geometry_tolerance else _stable_perpendicular(
                axes[:, i],
                previous_x,
            )
        x_axes[i] = _canonical_direction(normal)
        previous_x = x_axes[i]

        if relation in {"parallel", "coincident"}:
            ambiguities.append(f"ejes {i + 1}-{i + 2}: {relation}")

    if robot.dof == 1:
        origins[0] = points[:, 0].copy()
        x_axes[0] = _stable_perpendicular(axes[:, 0])
    else:
        origins[-1] = last_second_point
        x_axes[-1] = _stable_perpendicular(axes[:, -1], previous_x)

    frames = [_frame(origins[i], axes[:, i], x_axes[i]) for i in range(robot.dof)]
    sigma = np.array([0 if joint_type == "R" else 1 for joint_type in robot.joint_types], dtype=int)
    alpha = np.zeros(robot.dof)
    d = np.zeros(robot.dof)
    theta = np.zeros(robot.dof)
    r = np.zeros(robot.dof)
    structural_residual = 0.0

    for i in range(1, robot.dof):
        relative = np.linalg.inv(frames[i - 1]) @ frames[i]
        rotation = relative[:3, :3]
        translation = relative[:3, 3]
        alpha[i] = np.arctan2(-rotation[1, 2], rotation[2, 2])
        theta[i] = np.arctan2(-rotation[0, 1], rotation[0, 0])
        d[i] = translation[0]
        z_current_in_previous = rotation[:, 2]
        r[i] = float(np.dot(translation, z_current_in_previous))
        reconstructed_translation = np.array([d[i], 0.0, 0.0]) + r[i] * z_current_in_previous
        structural_residual = max(
            structural_residual,
            abs(float(rotation[0, 2])),
            float(np.linalg.norm(translation - reconstructed_translation)),
        )

    if structural_residual > 1e-8:
        warnings.append(f"residuo geometrico de marcos: {structural_residual:.3e}")

    model = KhalilModel(
        id=robot.id,
        name=robot.name,
        sigma=sigma,
        alpha=alpha,
        d=d,
        theta=theta,
        r=r,
        base_transform=frames[0],
        tool_transform=np.linalg.inv(frames[-1]) @ robot.hst0,
        metadata={
            "description": robot.description,
            "joint_limits": {
                "lower": robot.joint_limits["lower"].tolist(),
                "upper": robot.joint_limits["upper"].tolist(),
            },
            "source_convention": robot.convention,
            "experimental_conversion": True,
        },
    )
    validated, position_error, orientation_error = validate_khalil_poe(
        model,
        robot,
        samples=samples,
        seed=seed,
        tolerance=tolerance,
    )
    if not validated:
        warnings.append("la equivalencia FK no alcanzo la tolerancia requerida")

    return ConversionResult(
        khalil_model=model,
        robot_spec=robot,
        warnings=tuple(warnings),
        ambiguities=tuple(ambiguities),
        validated=validated,
        max_position_error=position_error,
        max_orientation_error=orientation_error,
        samples=samples,
    )


__all__ = [
    "ConversionResult",
    "KHALIL_CONVENTION",
    "KhalilModel",
    "fk_khalil",
    "khalil_to_robot_spec",
    "khalil_transform",
    "poe_to_khalil",
    "validate_khalil_poe",
]
