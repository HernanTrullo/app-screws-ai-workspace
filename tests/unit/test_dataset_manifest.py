import numpy as np

from controller.controller_dataset_dh import generate_dataset_dh_standard


def _planar_3r_dh():
    return {
        "sigma": [0, 0, 0],
        "alpha": [0, 0, 0],
        "d": [0.3, 0.25, 0.2],
        "theta": ["th1", "th2", "th3"],
        "r": [0, 0, 0],
    }


def test_dataset_generation_requires_explicit_symbolic_ranges():
    ranges = {
        "th1": (-np.pi, np.pi),
        "th2": (-np.pi / 2, np.pi / 2),
        "th3": (-np.pi / 4, np.pi / 4),
    }

    x1, y1, manifest = generate_dataset_dh_standard(
        _planar_3r_dh(),
        num_samples=5,
        custom_ranges=ranges,
        seed=123,
        return_manifest=True,
        robot_id="PLANAR_3R",
    )
    x2, y2, _manifest2 = generate_dataset_dh_standard(
        _planar_3r_dh(),
        num_samples=5,
        custom_ranges=ranges,
        seed=123,
        return_manifest=True,
        robot_id="PLANAR_3R",
    )

    assert x1.shape == (5, 6)
    assert y1.shape == (5, 3)
    assert np.allclose(x1, x2)
    assert np.allclose(y1, y2)

    manifest_dict = manifest.to_dict()
    assert manifest_dict["robot_id"] == "PLANAR_3R"
    assert manifest_dict["seed"] == 123
    assert manifest_dict["pose_columns"] == ["x", "y", "z", "roll", "pitch", "yaw"]
    assert manifest_dict["joint_columns"] == ["q1", "q2", "q3"]
    assert manifest_dict["joint_limits"]["th1"] == [-np.pi, np.pi]
