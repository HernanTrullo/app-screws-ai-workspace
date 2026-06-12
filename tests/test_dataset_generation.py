"""Legacy dataset generation checks kept import-safe for pytest."""

import numpy as np
import pytest

from controller.controller_dataset_dh import generate_dataset_dh_standard, generate_recommended_filename


def _dh_params_3r():
    return {
        "sigma": {0: 0, 1: 0, 2: 0},
        "alpha": {0: 0, 1: 0, 2: 0},
        "d": {0: 0.3, 1: 0.25, 2: 0.2},
        "theta": {0: "th1", 1: "th2", 2: "th3"},
        "r": {0: 0, 1: 0, 2: 0},
    }


def _dh_params_scara():
    return {
        "sigma": {0: 0, 1: 0, 2: 0, 3: 1},
        "alpha": {0: 0, 1: 0, 2: 0, 3: 0},
        "d": {0: 0.3, 1: 0.25, 2: 0, 3: "D4"},
        "theta": {0: "th1", 1: "th2", 2: "th3", 3: 0},
        "r": {0: 0, 1: 0, 2: 0, 3: 0},
    }


def test_symbolic_dataset_requires_custom_ranges():
    with pytest.raises(ValueError, match="custom_ranges"):
        generate_dataset_dh_standard(_dh_params_3r(), num_samples=5)


def test_small_3r_dataset_generation_with_manifest():
    ranges = {
        "th1": (-np.pi, np.pi),
        "th2": (-np.pi, np.pi),
        "th3": (-np.pi, np.pi),
    }

    x, y, manifest = generate_dataset_dh_standard(
        _dh_params_3r(),
        num_samples=10,
        custom_ranges=ranges,
        seed=42,
        return_manifest=True,
        robot_id="PLANAR_3R",
    )

    assert x.shape == (10, 6)
    assert y.shape == (10, 3)
    assert manifest.robot_id == "PLANAR_3R"


def test_small_scara_dataset_generation_with_ranges():
    ranges = {
        "th1": (-np.pi, np.pi),
        "th2": (-np.pi, np.pi),
        "th3": (-np.pi, np.pi),
        "D4": (0.0, 0.5),
    }

    x, y = generate_dataset_dh_standard(_dh_params_scara(), num_samples=10, custom_ranges=ranges, seed=43)

    assert x.shape == (10, 6)
    assert y.shape == (10, 4)
    assert np.all((y[:, 3] >= 0.0) & (y[:, 3] <= 0.5))


def test_recommended_filename_is_still_generated():
    assert generate_recommended_filename(_dh_params_scara()).startswith("dataset_DH_4DOF_3R1P_")
