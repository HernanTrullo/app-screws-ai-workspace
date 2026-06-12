"""Reproducible dataset manifests for generated robot data."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence


POSE_COLUMNS = ["x", "y", "z", "roll", "pitch", "yaw"]


def _to_json_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _serializable_ranges(ranges: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not ranges:
        return {}

    serializable: Dict[str, Any] = {}
    for key, value in ranges.items():
        if isinstance(value, tuple):
            serializable[key] = [_to_json_scalar(item) for item in value]
        elif isinstance(value, list):
            serializable[key] = [_to_json_scalar(item) for item in value]
        else:
            serializable[key] = _to_json_scalar(value)
    return serializable


@dataclass(frozen=True)
class DatasetManifest:
    """Metadata required to reproduce a generated dataset."""

    robot_id: str
    generator: str
    convention: str
    num_samples: int
    joint_limits: Dict[str, Any]
    seed: Optional[int]
    pose_columns: Sequence[str]
    joint_columns: Sequence[str]
    created_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "generator": self.generator,
            "convention": self.convention,
            "num_samples": self.num_samples,
            "joint_limits": self.joint_limits,
            "seed": self.seed,
            "pose_columns": list(self.pose_columns),
            "joint_columns": list(self.joint_columns),
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


def create_dataset_manifest(
    robot_id: str,
    generator: str,
    convention: str,
    num_samples: int,
    joint_columns: Sequence[str],
    joint_limits: Optional[Mapping[str, Any]] = None,
    seed: Optional[int] = None,
    pose_columns: Sequence[str] = POSE_COLUMNS,
    metadata: Optional[Mapping[str, Any]] = None,
) -> DatasetManifest:
    """Build a manifest with normalized serializable fields."""
    return DatasetManifest(
        robot_id=robot_id,
        generator=generator,
        convention=convention,
        num_samples=int(num_samples),
        joint_limits=_serializable_ranges(joint_limits),
        seed=None if seed is None else int(seed),
        pose_columns=list(pose_columns),
        joint_columns=list(joint_columns),
        created_at=datetime.now(timezone.utc).isoformat(),
        metadata=dict(metadata or {}),
    )


__all__ = ["DatasetManifest", "POSE_COLUMNS", "create_dataset_manifest"]
