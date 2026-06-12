import numpy as np

from core.algorithms.manipulability import (
    ManipulabilityResult,
    compute_manipulability,
    compute_manipulability_result,
)


def test_manipulability_result_records_active_subspace_metadata():
    twist_matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    q = np.zeros(3)

    result = compute_manipulability_result(q, twist_matrix)

    assert isinstance(result, ManipulabilityResult)
    assert result.method == "yoshikawa_active"
    assert result.jacobian_frame == "space"
    assert result.active_indices.tolist() == [0, 1, 5]
    assert result.effective_dimension == 3
    assert np.isclose(result.value, 1.0)


def test_legacy_manipulability_api_still_returns_scalar_or_jacobian():
    twist_matrix = np.eye(6)
    q = np.zeros(6)

    value = compute_manipulability(q, twist_matrix)
    value_with_jacobian, jacobian = compute_manipulability(q, twist_matrix, return_jacobian=True)

    assert np.isclose(value, value_with_jacobian)
    assert jacobian.shape == (6, 6)
