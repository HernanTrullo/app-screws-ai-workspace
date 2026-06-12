import pytest

from core.robotics import validate_reverse_engineered_poe


@pytest.mark.regression
@pytest.mark.parametrize("model_id", ["PUMA", "R700", "UR5", "ENDO", "SCARA"])
def test_reverse_engineered_legacy_poe_report(model_id):
    identified, validation = validate_reverse_engineered_poe(
        model_id,
        samples=25,
        seed=42,
    )

    print(
        f"{model_id}: reconstructed_position_rms={validation.position_rms:.6e} m; "
        f"reconstructed_orientation_rms={validation.orientation_rms:.6e} rad; "
        f"home_position_vs_canonical={validation.canonical_home_position_error:.6e} m; "
        f"home_orientation_vs_canonical={validation.canonical_home_orientation_error:.6e} rad; "
        f"twist_difference={validation.twist_difference_norm}; "
        f"twists={identified.twists.tolist()}"
    )

    assert validation.position_rms < 1e-7
    assert validation.orientation_rms < 1e-7
