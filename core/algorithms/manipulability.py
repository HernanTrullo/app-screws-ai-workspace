"""Manipulability metrics computed from the canonical Screws Jacobian.

The project uses the spatial geometric Jacobian from Screws/POE as the
methodological source for manipulability:

    TwMag = vstack([twist_matrix, q])
    J_s = geo_jacobian_s(TwMag)

For robots with fewer than 6 effective task dimensions, the default
``yoshikawa_active`` measure is the product of the non-zero singular values of
the active-row Jacobian. Raw values should only be compared when the task space
is explicitly declared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np

from core.toolbox.ScrewsTheory.scr.screws_utils import geo_jacobian_s


SVD_TOLERANCE = 1e-10
VALID_METHODS = {"yoshikawa", "yoshikawa_active", "condition_number", "min_singular_value"}


@dataclass(frozen=True)
class ManipulabilityResult:
    """Traceable manipulability result for thesis analysis and datasets."""

    value: float
    method: str
    jacobian: np.ndarray
    active_rows: np.ndarray
    active_indices: np.ndarray
    singular_values: np.ndarray
    nonzero_singular_values: np.ndarray
    effective_dimension: int
    jacobian_frame: str
    tolerance: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON/MAT friendly representation."""
        return {
            "value": self.value,
            "method": self.method,
            "active_rows": self.active_rows.astype(bool).tolist(),
            "active_indices": self.active_indices.astype(int).tolist(),
            "singular_values": self.singular_values.tolist(),
            "nonzero_singular_values": self.nonzero_singular_values.tolist(),
            "effective_dimension": self.effective_dimension,
            "jacobian_frame": self.jacobian_frame,
            "tolerance": self.tolerance,
        }


def _as_vector(theta: np.ndarray) -> np.ndarray:
    theta_arr = np.asarray(theta, dtype=float).reshape(-1)
    return theta_arr


def _as_twist_matrix(twist_matrix: np.ndarray) -> np.ndarray:
    twist_arr = np.asarray(twist_matrix, dtype=float)
    if twist_arr.ndim != 2 or twist_arr.shape[0] != 6:
        raise ValueError(f"twist_matrix debe tener shape (6, n), recibido {twist_arr.shape}")
    return twist_arr


def _spatial_jacobian(theta: np.ndarray, twist_matrix: np.ndarray) -> np.ndarray:
    tw_mag = np.vstack([twist_matrix, theta])
    try:
        return geo_jacobian_s(tw_mag)
    except Exception as exc:  # pragma: no cover - preserves legacy error surface
        raise RuntimeError(f"Error al calcular el jacobiano Screws: {exc}") from exc


def compute_manipulability_result(
    theta: np.ndarray,
    twist_matrix: np.ndarray,
    method: str = "yoshikawa_active",
    tolerance: float = SVD_TOLERANCE,
) -> ManipulabilityResult:
    """Compute a rich manipulability result from the Screws spatial Jacobian."""
    theta_arr = _as_vector(theta)
    twist_arr = _as_twist_matrix(twist_matrix)

    if theta_arr.shape[0] != twist_arr.shape[1]:
        raise ValueError(
            f"Inconsistencia dimensional: theta tiene {theta_arr.shape[0]} elementos "
            f"pero twist_matrix tiene {twist_arr.shape[1]} columnas."
        )
    if method not in VALID_METHODS:
        valid = "', '".join(sorted(VALID_METHODS))
        raise ValueError(f"Metodo '{method}' no reconocido. Opciones validas: '{valid}'")

    jacobian = _spatial_jacobian(theta_arr, twist_arr)
    row_norms = np.linalg.norm(jacobian, axis=1)
    active_rows = row_norms > tolerance
    active_indices = np.where(active_rows)[0]

    jacobian_reduced = jacobian[active_indices, :] if len(active_indices) else jacobian[:0, :]
    singular_values = np.linalg.svd(jacobian_reduced, compute_uv=False) if jacobian_reduced.size else np.array([])
    nonzero_sv = singular_values[singular_values > tolerance]

    if method in {"yoshikawa", "yoshikawa_active"}:
        value = float(np.prod(nonzero_sv)) if len(nonzero_sv) else 0.0
    elif method == "condition_number":
        if len(singular_values) == 0 or singular_values[0] <= tolerance:
            value = 0.0
        else:
            value = float(singular_values[-1] / singular_values[0])
    else:  # min_singular_value
        value = float(np.min(singular_values)) if len(singular_values) else 0.0

    return ManipulabilityResult(
        value=value,
        method=method,
        jacobian=jacobian,
        active_rows=active_rows,
        active_indices=active_indices,
        singular_values=singular_values,
        nonzero_singular_values=nonzero_sv,
        effective_dimension=int(len(nonzero_sv)),
        jacobian_frame="space",
        tolerance=float(tolerance),
    )


def compute_manipulability(
    theta: np.ndarray,
    twist_matrix: np.ndarray,
    method: str = "yoshikawa",
    return_jacobian: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Backward-compatible scalar manipulability API."""
    result = compute_manipulability_result(theta, twist_matrix, method=method)
    if return_jacobian:
        return result.value, result.jacobian
    return result.value


def compute_manipulability_batch(
    theta_batch: np.ndarray,
    twist_matrix: np.ndarray,
    method: str = "yoshikawa",
) -> np.ndarray:
    """Compute scalar manipulability for a batch of joint configurations."""
    theta_arr = np.asarray(theta_batch, dtype=float)
    if theta_arr.ndim != 2:
        raise ValueError(f"theta_batch debe tener shape (N, n), recibido {theta_arr.shape}")

    values = np.zeros(theta_arr.shape[0], dtype=float)
    for i, theta in enumerate(theta_arr):
        try:
            values[i] = compute_manipulability(theta, twist_matrix, method=method)
        except Exception:
            values[i] = np.nan
    return values


def is_near_singularity(
    theta: np.ndarray,
    twist_matrix: np.ndarray,
    threshold: float = 0.01,
) -> tuple[bool, float]:
    """Return whether a configuration is below a manipulability threshold."""
    value = compute_manipulability(theta, twist_matrix, method="yoshikawa_active")
    return bool(value < threshold), value


def get_manipulability_statistics(theta_batch: np.ndarray, twist_matrix: np.ndarray) -> Dict[str, float]:
    """Compute summary statistics for a batch of configurations."""
    values = compute_manipulability_batch(theta_batch, twist_matrix)
    valid = values[~np.isnan(values)]

    if len(valid) == 0:
        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "min_idx": -1,
            "max_idx": -1,
            "num_singular": 0,
            "num_valid": 0,
            "num_invalid": int(np.sum(np.isnan(values))),
        }

    return {
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "min_idx": int(np.nanargmin(values)),
        "max_idx": int(np.nanargmax(values)),
        "num_singular": int(np.sum(valid < 0.01)),
        "num_valid": int(len(valid)),
        "num_invalid": int(np.sum(np.isnan(values))),
    }


__all__ = [
    "ManipulabilityResult",
    "compute_manipulability",
    "compute_manipulability_batch",
    "compute_manipulability_result",
    "get_manipulability_statistics",
    "is_near_singularity",
]
