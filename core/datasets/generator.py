"""Pure dataset generation from the canonical POE robot model."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import scipy.io as sio
from scipy.spatial.transform import Rotation

from core.robotics import RobotSpec, fk_poe

from .manifest import DatasetManifest, create_dataset_manifest


ProgressCallback = Callable[[float, int, int], None]


@dataclass(frozen=True)
class GeneratedDataset:
    """Pose/joint arrays and the metadata needed to reproduce them."""

    poses: np.ndarray
    joints: np.ndarray
    manifest: DatasetManifest


def _finite_limits(robot: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(robot.joint_limits["lower"], dtype=float).copy()
    upper = np.asarray(robot.joint_limits["upper"], dtype=float).copy()
    for i, joint_type in enumerate(robot.joint_types):
        if not np.isfinite(lower[i]):
            lower[i] = -np.pi if joint_type == "R" else -0.25
        if not np.isfinite(upper[i]):
            upper[i] = np.pi if joint_type == "R" else 0.25
    if np.any(lower > upper):
        raise ValueError(f"{robot.id}: limites articulares invalidos")
    return lower, upper


def generate_poe_dataset(
    robot: RobotSpec,
    num_samples: int,
    seed: int = 42,
    progress_callback: Optional[ProgressCallback] = None,
) -> GeneratedDataset:
    """Generate joint samples and XYZ/RPY poses using canonical Screws FK."""
    if num_samples <= 0:
        raise ValueError("num_samples debe ser mayor que cero")

    lower, upper = _finite_limits(robot)
    generator = np.random.default_rng(seed)
    joints = generator.uniform(lower, upper, size=(num_samples, robot.dof))
    poses = np.empty((num_samples, 6), dtype=float)
    report_step = max(1, num_samples // 100)

    for index, q in enumerate(joints):
        transform = fk_poe(robot, q)
        poses[index, :3] = transform[:3, 3]
        poses[index, 3:] = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")
        if progress_callback and ((index + 1) % report_step == 0 or index + 1 == num_samples):
            progress_callback((index + 1) * 100.0 / num_samples, index + 1, num_samples)

    manifest = create_dataset_manifest(
        robot_id=robot.id,
        generator="generate_poe_dataset",
        convention=robot.convention,
        num_samples=num_samples,
        joint_columns=[f"q{i + 1}" for i in range(robot.dof)],
        joint_limits={
            f"q{i + 1}": [float(lower[i]), float(upper[i])]
            for i in range(robot.dof)
        },
        seed=seed,
        metadata={
            "joint_types": list(robot.joint_types),
            "jacobian_source": "Screws/POE spatial",
        },
    )
    return GeneratedDataset(poses=poses, joints=joints, manifest=manifest)


def save_dataset_mat(path: str | Path, dataset: GeneratedDataset) -> Path:
    """Persist a generated dataset without coupling generation to the GUI."""
    target = Path(path)
    if target.suffix.lower() != ".mat":
        target = target.with_suffix(".mat")
    target.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        target,
        {
            "x": dataset.poses,
            "y": dataset.joints,
            "manifest_json": json.dumps(dataset.manifest.to_dict(), ensure_ascii=False),
        },
    )
    return target


__all__ = ["GeneratedDataset", "generate_poe_dataset", "save_dataset_mat"]
