"""Two-tier calibrated explainability benchmark (XAI v2) for FCG GNNs."""

from .calibration import PlattCalibrator, expected_calibration_error, fit_platt_calibrator
from .metrics import (
    chance_jaccard,
    characterisation_score,
    cross_seed_stability,
    effective_concepts_and_entropy,
    predicted_class_prob,
    stratified_paired_bootstrap_ci,
)
from .tier1_concepts import (
    ACTIVE_SECURITY_CONCEPTS,
    CONCEPT_BUDGETS,
    CONCEPT_RANDOM_TRIALS,
    evaluate_tier1_concepts,
)
from .tier2_native import (
    NATIVE_RANDOM_TRIALS,
    NATIVE_SPARSITY_RATIOS,
    evaluate_tier2_gnn,
)

__all__ = [
    "ACTIVE_SECURITY_CONCEPTS",
    "CONCEPT_BUDGETS",
    "CONCEPT_RANDOM_TRIALS",
    "NATIVE_RANDOM_TRIALS",
    "NATIVE_SPARSITY_RATIOS",
    "PlattCalibrator",
    "chance_jaccard",
    "characterisation_score",
    "cross_seed_stability",
    "effective_concepts_and_entropy",
    "evaluate_tier1_concepts",
    "evaluate_tier2_gnn",
    "expected_calibration_error",
    "fit_platt_calibrator",
    "predicted_class_prob",
    "stratified_paired_bootstrap_ci",
]
