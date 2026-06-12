import pytest

from core.robotics import audit_legacy_model


@pytest.mark.regression
@pytest.mark.parametrize("model_id", ["PUMA", "R700", "UR5", "ENDO", "SCARA"])
def test_legacy_poe_audit_produces_a_classification(model_id):
    result = audit_legacy_model(
        model_id,
        samples=8,
        seed=42,
        optimize_offsets=True,
    )

    assert result.profile_id == model_id
    assert result.samples == 8
    assert result.searched_mappings > 0
    assert result.classification in {
        "direct_equivalent",
        "direct_position_equivalent",
        "base_frame_equivalent",
        "tool_frame_equivalent",
        "position_equivalent_after_frame_alignment",
        "approximate_position_compatibility",
        "geometry_mismatch",
    }
    print(
        f"{model_id}: {result.classification}; "
        f"direct_rms={result.direct_position_rms:.6e} m; "
        f"aligned_rms={result.aligned_position_rms:.6e} m; "
        f"indices={result.mapping.canonical_indices}; "
        f"signs={result.mapping.signs}; "
        f"offsets={tuple(round(value, 6) for value in result.mapping.offsets)}"
    )
