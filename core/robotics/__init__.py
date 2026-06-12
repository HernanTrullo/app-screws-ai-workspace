"""Canonical robotics interfaces for robot specs and screw kinematics."""

from .analysis import (
    ConfigurationAnalysis,
    IKAnalysis,
    analyze_configuration,
    analyze_inverse_kinematics,
)
from .khalil import (
    ConversionResult,
    KhalilModel,
    fk_khalil,
    khalil_to_robot_spec,
    poe_to_khalil,
    validate_khalil_poe,
)
from .kinematics import fk_poe, pose_error, space_jacobian
from .equivalence import (
    EquivalenceAuditResult,
    JointMapping,
    audit_all_legacy_models,
    audit_legacy_model,
)
from .legacy_kinematics import (
    LegacyModelProfile,
    get_legacy_model_profile,
    list_legacy_model_profiles,
)
from .reverse_engineering import (
    LegacyRobotRepository,
    ReverseEngineeredPOE,
    ReverseEngineeringValidation,
    build_legacy_robot_spec,
    get_legacy_robot_repository,
    reverse_engineer_poe,
    validate_reverse_engineered_poe,
)
from .robot_spec import RobotRepository, RobotSpec, get_robot_repository

__all__ = [
    "ConfigurationAnalysis",
    "ConversionResult",
    "EquivalenceAuditResult",
    "IKAnalysis",
    "JointMapping",
    "KhalilModel",
    "LegacyModelProfile",
    "LegacyRobotRepository",
    "ReverseEngineeredPOE",
    "ReverseEngineeringValidation",
    "RobotSpec",
    "RobotRepository",
    "analyze_configuration",
    "analyze_inverse_kinematics",
    "audit_all_legacy_models",
    "audit_legacy_model",
    "build_legacy_robot_spec",
    "fk_khalil",
    "get_robot_repository",
    "get_legacy_model_profile",
    "get_legacy_robot_repository",
    "fk_poe",
    "khalil_to_robot_spec",
    "list_legacy_model_profiles",
    "poe_to_khalil",
    "space_jacobian",
    "pose_error",
    "reverse_engineer_poe",
    "validate_khalil_poe",
    "validate_reverse_engineered_poe",
]
