"""Audit historical checkpoint kinematics against canonical Screws/POE."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations, product
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .kinematics import fk_poe
from .legacy_kinematics import LegacyModelProfile, get_legacy_model_profile
from .robot_spec import RobotRepository, RobotSpec


@dataclass(frozen=True)
class JointMapping:
    """Map legacy checkpoint joints into a canonical RobotSpec vector."""

    canonical_indices: Tuple[int, ...]
    signs: Tuple[float, ...]
    offsets: Tuple[float, ...]

    def map(self, legacy_q: Sequence[float], canonical_dof: int) -> np.ndarray:
        values = np.asarray(legacy_q, dtype=float).reshape(-1)
        if values.shape != (len(self.canonical_indices),):
            raise ValueError(
                f"El mapeo esperaba {len(self.canonical_indices)} articulaciones "
                f"y recibio {values.shape[0]}"
            )
        canonical_q = np.zeros(canonical_dof, dtype=float)
        for source, target in enumerate(self.canonical_indices):
            canonical_q[target] = self.signs[source] * values[source] + self.offsets[source]
        return canonical_q

    def as_dict(self) -> Dict[str, object]:
        return {
            "canonical_indices": list(self.canonical_indices),
            "signs": list(self.signs),
            "offsets": list(self.offsets),
        }


@dataclass(frozen=True)
class MappingMetrics:
    mapping: JointMapping
    direct_position_rms: float
    direct_position_max: float
    aligned_position_rms: float
    aligned_position_max: float
    alignment_transform: np.ndarray


@dataclass(frozen=True)
class EquivalenceAuditResult:
    """Scientific result of comparing one legacy model with one POE robot."""

    profile_id: str
    canonical_robot_id: str
    classification: str
    samples: int
    mapping: JointMapping
    direct_position_rms: float
    direct_position_max: float
    aligned_position_rms: float
    aligned_position_max: float
    alignment_transform: np.ndarray
    direct_orientation_rms: float | None
    aligned_orientation_rms: float | None
    base_pose_position_rms: float | None
    base_pose_orientation_rms: float | None
    tool_pose_position_rms: float | None
    tool_pose_orientation_rms: float | None
    searched_mappings: int
    warnings: Tuple[str, ...]

    def as_dict(self) -> Dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "canonical_robot_id": self.canonical_robot_id,
            "classification": self.classification,
            "samples": self.samples,
            "mapping": self.mapping.as_dict(),
            "direct_position_rms": self.direct_position_rms,
            "direct_position_max": self.direct_position_max,
            "aligned_position_rms": self.aligned_position_rms,
            "aligned_position_max": self.aligned_position_max,
            "alignment_transform": self.alignment_transform.tolist(),
            "direct_orientation_rms": self.direct_orientation_rms,
            "aligned_orientation_rms": self.aligned_orientation_rms,
            "base_pose_position_rms": self.base_pose_position_rms,
            "base_pose_orientation_rms": self.base_pose_orientation_rms,
            "tool_pose_position_rms": self.tool_pose_position_rms,
            "tool_pose_orientation_rms": self.tool_pose_orientation_rms,
            "searched_mappings": self.searched_mappings,
            "warnings": list(self.warnings),
        }


def fit_rigid_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit target ~= R @ source + t using the Kabsch algorithm."""
    source_points = np.asarray(source, dtype=float)
    target_points = np.asarray(target, dtype=float)
    if source_points.shape != target_points.shape or source_points.ndim != 2:
        raise ValueError("source y target deben tener la misma forma (N, D)")
    if source_points.shape[1] != 3 or source_points.shape[0] < 3:
        raise ValueError("Se requieren al menos tres puntos tridimensionales")

    source_center = source_points.mean(axis=0)
    target_center = target_points.mean(axis=0)
    source_zero = source_points - source_center
    target_zero = target_points - target_center

    u, _, vt = np.linalg.svd(source_zero.T @ target_zero)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = target_center - rotation @ source_center

    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def apply_rigid_transform(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    points_arr = np.asarray(points, dtype=float)
    return (transform[:3, :3] @ points_arr.T).T + transform[:3, 3]


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _orientation_errors(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    errors = []
    for actual_rotation, expected_rotation in zip(actual, expected):
        relative = actual_rotation @ expected_rotation.T
        cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
        errors.append(np.arccos(cosine))
    return np.asarray(errors, dtype=float)


def _canonical_poses(
    robot: RobotSpec,
    legacy_q: np.ndarray,
    mapping: JointMapping,
) -> np.ndarray:
    return np.asarray([fk_poe(robot, mapping.map(q, robot.dof)) for q in legacy_q])


def _score_mapping(
    profile: LegacyModelProfile,
    robot: RobotSpec,
    legacy_q: np.ndarray,
    legacy_positions: np.ndarray,
    mapping: JointMapping,
) -> MappingMetrics:
    canonical_poses = _canonical_poses(robot, legacy_q, mapping)
    canonical_positions = canonical_poses[:, :3, 3]
    direct_errors = np.linalg.norm(canonical_positions - legacy_positions, axis=1)
    alignment = fit_rigid_transform(canonical_positions, legacy_positions)
    aligned_positions = apply_rigid_transform(alignment, canonical_positions)
    aligned_errors = np.linalg.norm(aligned_positions - legacy_positions, axis=1)
    return MappingMetrics(
        mapping=mapping,
        direct_position_rms=_rms(direct_errors),
        direct_position_max=float(np.max(direct_errors)),
        aligned_position_rms=_rms(aligned_errors),
        aligned_position_max=float(np.max(aligned_errors)),
        alignment_transform=alignment,
    )


def iter_type_compatible_mappings(
    profile: LegacyModelProfile,
    robot: RobotSpec,
) -> Iterable[JointMapping]:
    """Yield permutations and signs that preserve revolute/prismatic types."""
    if len(profile.canonical_candidate_indices) < profile.dof:
        raise ValueError(f"{profile.id}: no hay suficientes indices canonicos candidatos")

    for indices in permutations(profile.canonical_candidate_indices, profile.dof):
        if any(
            profile.joint_types[source] != robot.joint_types[target]
            for source, target in enumerate(indices)
        ):
            continue
        for signs in product((-1.0, 1.0), repeat=profile.dof):
            yield JointMapping(
                canonical_indices=tuple(indices),
                signs=tuple(signs),
                offsets=(0.0,) * profile.dof,
            )


def _optimize_mapping_offsets(
    profile: LegacyModelProfile,
    robot: RobotSpec,
    legacy_q: np.ndarray,
    legacy_positions: np.ndarray,
    metrics: MappingMetrics,
    rounds: int = 3,
) -> MappingMetrics:
    """Bounded coordinate search for common robot zero-offset conventions.

    The previous continuous least-squares search nested numerical
    differentiation around POE and rigid alignment. Its runtime was
    unpredictable. This search has a fixed budget of at most
    ``(5 + 3 * (rounds - 1)) * dof`` mapping evaluations.
    """
    if rounds < 1:
        return metrics

    best = metrics
    offsets = np.asarray(metrics.mapping.offsets, dtype=float)
    limits = np.array(
        [np.pi if joint_type == "R" else 1.0 for joint_type in profile.joint_types]
    )
    steps = np.array(
        [np.pi / 2 if joint_type == "R" else 0.25 for joint_type in profile.joint_types]
    )

    for round_index in range(rounds):
        multipliers = (-2.0, -1.0, 0.0, 1.0, 2.0) if round_index == 0 else (-1.0, 0.0, 1.0)
        for source in range(profile.dof):
            source_best = best
            source_offsets = offsets.copy()
            for multiplier in multipliers:
                candidate_offsets = offsets.copy()
                candidate_offsets[source] = np.clip(
                    offsets[source] + multiplier * steps[source],
                    -limits[source],
                    limits[source],
                )
                candidate_mapping = replace(
                    metrics.mapping,
                    offsets=tuple(float(value) for value in candidate_offsets),
                )
                candidate = _score_mapping(
                    profile,
                    robot,
                    legacy_q,
                    legacy_positions,
                    candidate_mapping,
                )
                if (
                    candidate.aligned_position_rms,
                    candidate.direct_position_rms,
                ) < (
                    source_best.aligned_position_rms,
                    source_best.direct_position_rms,
                ):
                    source_best = candidate
                    source_offsets = candidate_offsets
            best = source_best
            offsets = source_offsets
        steps /= 2.0
    return best


def _pose_metrics(
    profile: LegacyModelProfile,
    canonical_poses: np.ndarray,
    legacy_q: np.ndarray,
    alignment: np.ndarray,
) -> Dict[str, float | None]:
    if profile.pose_fk is None:
        return {
            "direct_orientation_rms": None,
            "aligned_orientation_rms": None,
            "base_pose_position_rms": None,
            "base_pose_orientation_rms": None,
            "tool_pose_position_rms": None,
            "tool_pose_orientation_rms": None,
        }

    legacy_poses = np.asarray([profile.pose_fk(q) for q in legacy_q])
    direct_orientation = _orientation_errors(
        canonical_poses[:, :3, :3],
        legacy_poses[:, :3, :3],
    )
    aligned_rotations = (
        alignment[:3, :3][None, :, :] @ canonical_poses[:, :3, :3]
    )
    aligned_orientation = _orientation_errors(
        aligned_rotations,
        legacy_poses[:, :3, :3],
    )

    base_transform = legacy_poses[0] @ np.linalg.inv(canonical_poses[0])
    base_poses = base_transform[None, :, :] @ canonical_poses
    base_position = np.linalg.norm(
        base_poses[:, :3, 3] - legacy_poses[:, :3, 3],
        axis=1,
    )
    base_orientation = _orientation_errors(
        base_poses[:, :3, :3],
        legacy_poses[:, :3, :3],
    )

    tool_transform = np.linalg.inv(canonical_poses[0]) @ legacy_poses[0]
    tool_poses = canonical_poses @ tool_transform[None, :, :]
    tool_position = np.linalg.norm(
        tool_poses[:, :3, 3] - legacy_poses[:, :3, 3],
        axis=1,
    )
    tool_orientation = _orientation_errors(
        tool_poses[:, :3, :3],
        legacy_poses[:, :3, :3],
    )

    return {
        "direct_orientation_rms": _rms(direct_orientation),
        "aligned_orientation_rms": _rms(aligned_orientation),
        "base_pose_position_rms": _rms(base_position),
        "base_pose_orientation_rms": _rms(base_orientation),
        "tool_pose_position_rms": _rms(tool_position),
        "tool_pose_orientation_rms": _rms(tool_orientation),
    }


def _classify(
    profile: LegacyModelProfile,
    metrics: MappingMetrics,
    pose_metrics: Dict[str, float | None],
    position_tolerance: float,
    orientation_tolerance: float,
) -> str:
    direct_orientation = pose_metrics["direct_orientation_rms"]
    base_position = pose_metrics["base_pose_position_rms"]
    base_orientation = pose_metrics["base_pose_orientation_rms"]
    tool_position = pose_metrics["tool_pose_position_rms"]
    tool_orientation = pose_metrics["tool_pose_orientation_rms"]

    if metrics.direct_position_rms <= position_tolerance:
        if direct_orientation is None or direct_orientation <= orientation_tolerance:
            return "direct_equivalent"
        if profile.task_space == "position":
            return "direct_position_equivalent"

    if (
        base_position is not None
        and base_orientation is not None
        and base_position <= position_tolerance
        and base_orientation <= orientation_tolerance
    ):
        return "base_frame_equivalent"

    if (
        tool_position is not None
        and tool_orientation is not None
        and tool_position <= position_tolerance
        and tool_orientation <= orientation_tolerance
    ):
        return "tool_frame_equivalent"

    if metrics.aligned_position_rms <= position_tolerance:
        return "position_equivalent_after_frame_alignment"
    if metrics.aligned_position_rms <= 1e-3:
        return "approximate_position_compatibility"
    return "geometry_mismatch"


def audit_legacy_model(
    model_id: str,
    *,
    samples: int = 20,
    seed: int = 42,
    optimize_offsets: bool = True,
    offset_candidates: int = 1,
    offset_rounds: int = 3,
    position_tolerance: float = 1e-8,
    orientation_tolerance: float = 1e-8,
    repository: RobotRepository | None = None,
) -> EquivalenceAuditResult:
    """Compare a checkpoint's historical FK with the canonical POE model."""
    if samples < 3:
        raise ValueError("La auditoria requiere al menos tres muestras")
    profile = get_legacy_model_profile(model_id)
    robot = (repository or RobotRepository()).get(profile.canonical_robot_id)
    legacy_q = profile.sample(samples, seed)
    legacy_positions = np.asarray([profile.position_fk(q) for q in legacy_q])

    scored = [
        _score_mapping(profile, robot, legacy_q, legacy_positions, mapping)
        for mapping in iter_type_compatible_mappings(profile, robot)
    ]
    if not scored:
        raise ValueError(f"{profile.id}: no existen mapeos compatibles por tipo articular")
    scored.sort(key=lambda item: (item.aligned_position_rms, item.direct_position_rms))
    searched_mappings = len(scored)

    base_candidates = tuple(scored[: max(1, offset_candidates)])
    candidates = list(base_candidates)
    if optimize_offsets:
        candidates.extend(
            _optimize_mapping_offsets(
                profile,
                robot,
                legacy_q,
                legacy_positions,
                metrics,
                rounds=offset_rounds,
            )
            for metrics in base_candidates
        )
    best = min(
        candidates,
        key=lambda item: (item.aligned_position_rms, item.direct_position_rms),
    )

    canonical_poses = _canonical_poses(robot, legacy_q, best.mapping)
    pose_metrics = _pose_metrics(
        profile,
        canonical_poses,
        legacy_q,
        best.alignment_transform,
    )
    classification = _classify(
        profile,
        best,
        pose_metrics,
        position_tolerance,
        orientation_tolerance,
    )

    warnings: List[str] = list(profile.notes)
    if classification == "geometry_mismatch":
        warnings.append(
            "No se encontro equivalencia mediante permutacion, signo, offset "
            "ni alineacion rigida de base."
        )
    if profile.task_space != "position":
        warnings.append(
            "La entrada del checkpoint contiene orientacion, pero el refinamiento "
            "historico esta documentado como posicional."
        )

    return EquivalenceAuditResult(
        profile_id=profile.id,
        canonical_robot_id=robot.id,
        classification=classification,
        samples=samples,
        mapping=best.mapping,
        direct_position_rms=best.direct_position_rms,
        direct_position_max=best.direct_position_max,
        aligned_position_rms=best.aligned_position_rms,
        aligned_position_max=best.aligned_position_max,
        alignment_transform=best.alignment_transform,
        direct_orientation_rms=pose_metrics["direct_orientation_rms"],
        aligned_orientation_rms=pose_metrics["aligned_orientation_rms"],
        base_pose_position_rms=pose_metrics["base_pose_position_rms"],
        base_pose_orientation_rms=pose_metrics["base_pose_orientation_rms"],
        tool_pose_position_rms=pose_metrics["tool_pose_position_rms"],
        tool_pose_orientation_rms=pose_metrics["tool_pose_orientation_rms"],
        searched_mappings=searched_mappings,
        warnings=tuple(warnings),
    )


def audit_all_legacy_models(**kwargs) -> Dict[str, EquivalenceAuditResult]:
    return {
        model_id: audit_legacy_model(model_id, **kwargs)
        for model_id in ("PUMA", "R700", "UR5", "ENDO", "SCARA")
    }
